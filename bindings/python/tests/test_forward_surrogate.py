"""Small end-to-end forward-surrogate checks; never uses SIMNRA or production data."""
from pathlib import Path
import sys
import tempfile
import subprocess
import unittest
from unittest.mock import patch
from copy import deepcopy
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
NATIVE = False
if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
    sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve()))
    if len(sys.argv) > 1 and sys.argv[1] in ("ON", "OFF"):
        NATIVE = sys.argv.pop(1) == "ON"

import torch
import ibeamlab as ibl
from examples.ibeamnet.configuration import load_config
from examples.ibeamnet.validation import validate_schedule, validate_config, validate_model_options
from examples.ibeamnet.data import prepare
from examples.ibeamnet.model import RecurrentSurrogate, SpectrumLoss
from examples.ibeamnet.training import train, load_checkpoint, scheduled_epochs, atomic_checkpoint, resolve_resume
from examples.ibeamnet.deployment import export, output_preparation, output_transforms

torch.set_num_threads(1)


class SurrogateTests(unittest.TestCase):
    def test_fixed_evaluation_membership_and_large_batches(self):
        from examples.ibeamnet.training import evaluation_subsets, make_loader, evaluate
        from examples.ibeamnet.validation import validate_training
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / "train_indices.npy", np.arange(30000, dtype=np.int64))
            np.save(root / "validation_indices.npy", np.arange(30000, 55000, dtype=np.int64))
            np.save(root / "features.npy", np.ones((55000, 1, 1), np.float32))
            np.save(root / "targets.npy", np.ones((55000, 1), np.float32))
            manifest = {"split_sizes": {"train": 30000, "validation": 25000}}
            before = torch.get_rng_state().clone()
            subsets = evaluation_subsets(root, manifest, {"seed": 42})
            torch.testing.assert_close(torch.get_rng_state(), before, rtol=0, atol=0)
            again = evaluation_subsets(root, manifest, {"seed": 42}, subsets)
            for split in ("train", "validation"):
                positions = subsets[split + "_positions"]
                self.assertEqual(len(positions), 20000)
                self.assertEqual(len(torch.unique(positions)), 20000)
                self.assertIs(again[split + "_positions"], positions)
            independent = evaluation_subsets(root, manifest, {"seed": 42})
            torch.testing.assert_close(independent["train_positions"], subsets["train_positions"])
            self.assertEqual(subsets["settings"]["batch_size"], 2048)
            class Probe(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.batch_sizes = []
                def forward(self, x):
                    self.batch_sizes.append(len(x))
                    self.assert_no_grad = not torch.is_grad_enabled()
                    return x.reshape(-1, 1)
            model = Probe()
            loader = make_loader(root, "train", 2048, 0, torch.device("cpu"),
                positions=subsets["train_positions"][:4100].numpy(), shuffle=False)
            metric = evaluate(model, loader, SpectrumLoss([{"channels": 1, "loss_weight": 1}], kind="mse"),
                              [{"measurement": "RBS", "channels": 1}], torch.device("cpu"))
            self.assertEqual(model.batch_sizes, [2048, 2048, 4])
            self.assertTrue(model.assert_no_grad)
            self.assertEqual(metric["samples"], 4100)
            self.assertEqual(metric["loss"], 0)
            del loader
            config = load_config(ROOT / "examples/ibeamnet/surrogate.toml")
            config["training"]["validation_samples"] = 20001
            with self.assertRaisesRegex(ValueError, "must not exceed 20000"):
                validate_training(config["training"])

    def test_resume_preflight_before_cache_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            self.assertFalse(resolve_resume(output, "auto"))
            with patch("examples.ibeamnet.training.load_cache") as cache:
                with self.assertRaisesRegex(ValueError, "Cannot resume:.*last.pt"):
                    train({"training": {"output": output}}, resume=True)
                cache.assert_not_called()
            output.mkdir()
            with self.assertRaisesRegex(FileExistsError, "choose a new directory"):
                resolve_resume(output, "auto")
            (output / "last.pt").write_bytes(b"test")
            self.assertTrue(resolve_resume(output, "auto"))
            self.assertTrue(resolve_resume(output, True))
            with self.assertRaises(FileExistsError):
                resolve_resume(output, False)
            with patch("examples.ibeamnet.training.load_cache") as cache:
                with self.assertRaisesRegex(ValueError, "best.pt.*missing"):
                    train({"training": {"output": output}}, resume=True)
                cache.assert_not_called()
            for invalid in (None, 1, "yes"):
                with self.assertRaisesRegex(ValueError, "resume must"):
                    resolve_resume(output, invalid)

    def test_notebook_training_controls_do_not_reload_data(self):
        import ast
        import json
        import re
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        import io
        from examples.ibeamnet.validation import validate_training
        notebook = json.loads((ROOT / "examples/ibeamnet/train/train.ipynb").read_text(encoding="utf-8"))
        code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for source in code:
            ast.parse(source)
            self.assertNotIn("load_config(", source)
        training = next(source for source in code if "training_result = train(" in source)
        for name in ("RESUME_TRAINING", "TRAINING_SCHEDULE", "BATCH_SIZE", "DEVICE", "WORKERS",
                     "WEIGHT_DECAY", "GRADIENT_CLIP", "TRAINING_SEED", "LOSS_OPTIONS", "INITIAL_WEIGHTS"):
            self.assertIn(name + " =", training)
        self.assertNotIn("load_cache(", training)
        self.assertNotIn("np.load(", training)
        # Notebook controls are user-editable. Exercise this test's new-run and
        # resume scenarios independently of the saved personal run settings.
        tree = ast.parse(training)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "RESUME_TRAINING"
                    for target in node.targets):
                node.value = ast.Constant("auto")
            elif isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "INITIAL_WEIGHTS"
                    for target in node.targets):
                node.value = ast.parse(
                    'globals().get("SCHEMA_CHECKPOINT", globals().get("INITIAL_WEIGHTS"))',
                    mode="eval").body
        training = ast.unparse(tree)
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(ROOT / "examples/ibeamnet/surrogate.toml")
            config["training"]["output"] = Path(tmp) / "run"
            calls = []
            def fake_train(config, **options):
                calls.append((deepcopy(config), options))
                return {"checkpoint": "best.pt", "test": {}}
            features, targets = object(), object()
            scope = dict(Path=Path, config=config, ROOT=Path(tmp), CACHE=Path(tmp) / "cache",
                         SCHEMA_CHECKPOINT=Path(tmp) / "weights.pt", validate_training=validate_training,
                         resolve_resume=resolve_resume, train=fake_train, features=features, targets=targets)
            helpers = SimpleNamespace(train=fake_train, resolve_resume=resolve_resume,
                                      make_model=lambda *args: None)
            with patch("importlib.reload", return_value=helpers), redirect_stdout(io.StringIO()):
                exec(training, scope)
                total = scope["TOTAL_EPOCHS"]
                scope["RUN"].mkdir(parents=True)
                (scope["RUN"] / "last.pt").write_bytes(b"test")
                changed = re.sub(r"(['\"]epochs['\"]:\s*)(\d+)",
                                 lambda m: m[1] + str(int(m[2]) + 1), training, count=1)
                exec(changed, scope)
            self.assertFalse(calls[0][1]["resume"])
            self.assertEqual(calls[0][1]["initial_weights"], scope["SCHEMA_CHECKPOINT"])
            self.assertTrue(calls[1][1]["resume"])
            self.assertIsNone(calls[1][1]["initial_weights"])
            self.assertEqual(scope["TOTAL_EPOCHS"], total + 1)
            self.assertIs(scope["features"], features)
            self.assertIs(scope["targets"], targets)
            # A kernel opened before this notebook update need not rerun data/import cells.
            old_scope = dict(scope)
            old_scope.pop("resolve_resume")
            old_scope.pop("SCHEMA_CHECKPOINT")
            old_scope["config"] = deepcopy(config)
            old_scope["config"]["training"]["output"] = Path(tmp) / "existing-kernel-run"
            old_scope["ROOT"] = Path(tmp) / "old-kernel"
            old_scope["INITIAL_WEIGHTS"] = Path(tmp) / "weights.pt"
            helpers = SimpleNamespace(train=fake_train, resolve_resume=resolve_resume,
                                      make_model=lambda *args: None)
            with patch("importlib.reload", return_value=helpers), redirect_stdout(io.StringIO()):
                exec(training, old_scope)
            self.assertFalse(calls[-1][1]["resume"])
            self.assertEqual(calls[-1][1]["initial_weights"], Path(tmp) / "weights.pt")
            self.assertIs(old_scope["features"], features)

    def test_export_pileup_controls_and_reference_validation(self):
        import json
        from examples.ibeamnet.data import digest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = [dict(measurement=label, channels=8, count_scale=100., loss_weight=1.,
                          rebin=True, exposure_scale=True) for label in ("RBS", "NRA")]
            manifest = dict(spectra=specs, sources=[dict(path=str(root / "layers_01"))])
            settings = dict(pileup={"RBS": dict(enabled=True, targets_pileup_free=True, tau_seconds=4e-7)})
            pipelines = output_preparation(manifest, settings)
            self.assertEqual([type(step).__name__ for step in pipelines[0].steps],
                             ["Rebin", "ExposureScale", "Pileup"])
            self.assertEqual([type(step).__name__ for step in pipelines[1].steps],
                             ["Rebin", "ExposureScale"])
            self.assertEqual(pipelines[0].steps[-1].tau_seconds, 4e-7)
            self.assertEqual(pipelines[0].steps[-1].acquisition, ibl.ibeamai.AcquisitionSource.REQUESTED)
            explicit = output_preparation(manifest, {"output_preparation": {
                "RBS": dict(rebin=False, exposure_scale=False,
                            pileup=dict(enabled=True, targets_pileup_free=True, tau_seconds=4e-7))}})
            self.assertEqual([type(step).__name__ for step in explicit[0].steps], ["Pileup"])
            self.assertEqual([type(step).__name__ for step in explicit[1].steps],
                             ["Rebin", "ExposureScale"])
            with self.assertRaisesRegex(ValueError, "known detector"):
                output_preparation(manifest, {"output_preparation": {"unknown": {}}})
            bad = deepcopy(settings)
            bad["pileup"]["RBS"]["targets_pileup_free"] = False
            with self.assertRaisesRegex(ValueError, "pileup-free"):
                output_preparation(manifest, bad)
            bad = deepcopy(settings)
            bad["pileup"]["RBS"]["tau_seconds"] = -1
            with self.assertRaisesRegex(ValueError, "tau_seconds"):
                output_preparation(manifest, bad)
            reference = root / "reference.xnra"
            provenance = root / "generation.resolved.json"
            def record_reference(flag):
                reference.write_text(f"<Project><Pileup>{flag}</Pileup></Project>")
                provenance.write_text(json.dumps(dict(backend="simnra", methods=[dict(
                    measurement="RBS", reference=str(reference), sha256=digest(reference))])))
            record_reference("false")
            output_preparation(manifest, settings)
            reference.write_text("<Project><Pileup>true</Pileup></Project>")
            with self.assertRaisesRegex(ValueError, "changed since generation"):
                output_preparation(manifest, settings)
            record_reference("true")
            with self.assertRaisesRegex(ValueError, "disabled SIMNRA pileup"):
                output_preparation(manifest, settings)

    def test_shared_validation_reports_override_fields(self):
        config = load_config(ROOT / "examples/ibeamnet/surrogate.toml")
        for section, key, invalid, message in (
            ("training", "gradient_clip", "bad", r"training.gradient_clip"),
            ("model", "hidden_size", True, r"model.hidden_size"),
            ("loss", "noise_floor", float("nan"), r"loss.noise_floor"),
            ("data", "layer_counts", [[1]], r"data.layer_counts\[0\]"),
        ):
            changed = deepcopy(config)
            changed[section][key] = invalid
            with self.assertRaisesRegex(ValueError, message):
                validate_config(changed)
        del config["training"]["batch_size"]
        with self.assertRaisesRegex(ValueError, r"training.batch_size is required"):
            validate_config(config)
        with self.assertRaisesRegex(ValueError, r"model.decoder_hidden_sizes\[0\]"):
            validate_model_options({"decoder_hidden_sizes": [0]})
        with self.assertRaisesRegex(ValueError, r"model.decoder_hidden_sizes\[0\]"):
            RecurrentSurrogate(["Si"], [8], decoder_hidden_sizes=[0])

    def test_staged_schedule_boundaries_and_validation(self):
        schedule = load_config(ROOT / "examples/ibeamnet/surrogate.toml")["training"]["schedule"]
        self.assertEqual(validate_schedule(schedule), 165)
        epochs = list(scheduled_epochs(schedule))
        for index, stage, rate in ((0, 1, 5e-4), (24, 1, 5e-4), (25, 2, 1e-4),
                                   (114, 2, 1e-4), (115, 3, 1e-5), (164, 3, 1e-5)):
            self.assertEqual(epochs[index], (index, stage, rate))
        self.assertEqual(list(scheduled_epochs(schedule, 65)), epochs[65:])
        self.assertEqual(list(scheduled_epochs(schedule, 165)), [])
        for invalid in ([], [{"epochs": 0, "learning_rate": .01}],
                        [{"epochs": True, "learning_rate": .01}],
                        [{"epochs": 1, "learning_rate": float("nan")}],
                        [{"epochs": 1, "learning_rate": -1}],
                        [{"epochs": 1, "learning_rate": True}]):
            with self.assertRaises(ValueError):
                validate_schedule(invalid)

    def test_default_architecture_matches_configuration(self):
        config = load_config(ROOT / "examples/ibeamnet/surrogate.toml")
        default = RecurrentSurrogate(["Si", "O"], [8])
        self.assertEqual(default.gru.input_size, 64)
        self.assertEqual(default.gru.hidden_size, 256)
        self.assertEqual(default.ad_embedding[0].in_features, 2)
        self.assertEqual(default.ad_embedding[0].out_features, 64)
        self.assertFalse(hasattr(default, "fusion"))
        self.assertEqual(default.contribution[0].in_features, 2 + default.hidden_size)
        self.assertFalse(any("setup" in name or "film" in name
                             for name in default.state_dict()))
        configured = RecurrentSurrogate(["Si", "O"], [8], **config["model"])
        self.assertEqual({k: tuple(v.shape) for k, v in default.state_dict().items()},
                         {k: tuple(v.shape) for k, v in configured.state_dict().items()})
        decoder = [m for m in default.heads[0].decoder if isinstance(m, torch.nn.Linear)]
        self.assertEqual([m.out_features for m in decoder], [512, 512, 8])
        self.assertEqual(default.heads[0].refiner.in_conv.kernel_size, (9,))
        # Both an empty decoder tower and different hidden widths are supported.
        direct = RecurrentSurrogate(["Si", "O"], [8], decoder_hidden_sizes=[], refiner_channels=0)
        self.assertEqual(len(direct.heads[0].decoder), 1)

    def test_export_native_check_fails_before_loading_data(self):
        with patch.object(ibl.ibeamai, "available_execution_providers", return_value=[]), \
             patch("examples.ibeamnet.deployment.load_cache") as cache:
            with self.assertRaisesRegex(ibl.ibeamcore.InferenceError, "verify_native=False"):
                export({"export": {"verify_native": True}})
            cache.assert_not_called()

    def test_notebook_inspection_restores_run_manifest(self):
        import json
        notebook = json.loads((ROOT / "examples/ibeamnet/train/train.ipynb").read_bytes())
        cell = next("".join(c.get("source", [])) for c in notebook["cells"]
                    if 'state = load_checkpoint(RUN / "best.pt")' in "".join(c.get("source", [])))
        setup = cell[:cell.index('history = json.loads')]
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            cache = run / "actual-cache"
            (run / "run.json").write_text(json.dumps({"cache": str(cache)}), encoding="utf-8")
            namespace = dict(RUN=run, Path=Path, json=json,
                             config={"data": {"cache": "other-cache"}})
            sentinel = {"records": 42}
            with patch("examples.ibeamnet.data.load_manifest", return_value=sentinel) as load:
                exec(setup, namespace)
            load.assert_called_once_with(cache)
            self.assertIs(namespace["manifest"], sentinel)
            self.assertEqual(namespace["CACHE"], cache)

    def test_notebook_export_restores_run_manifest(self):
        import json
        notebook = json.loads((ROOT / "examples/ibeamnet/train/train.ipynb").read_bytes())
        cell = next("".join(c.get("source", [])) for c in notebook["cells"]
                    if "export_metadata = deployment_workflow" in "".join(c.get("source", [])))
        setup = cell[cell.index("# Restore the selected run's cache"):cell.index("# Inspect the same four-stage")]
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            cache = run / "actual-cache"
            (run / "run.json").write_text(json.dumps({"cache": str(cache)}), encoding="utf-8")
            namespace = dict(RUN=run, Path=Path, json=json,
                             config={"data": {"cache": "other-cache"}})
            manifest = {"records": 42}
            with patch("examples.ibeamnet.data.load_manifest", return_value=manifest) as load:
                exec(setup, namespace)
            load.assert_called_once_with(cache)
            self.assertIs(namespace["manifest"], manifest)
            self.assertEqual(namespace["config"]["data"]["cache"], cache)

    def test_notebook_export_refreshes_cached_fitting(self):
        import json
        import ibeamlab.ibeamfit.fitting as fitting
        import ibeamlab.ibeamcore.sample as sample
        notebook = json.loads((ROOT / "examples/ibeamnet/train/train.ipynb").read_bytes())
        cell = next("".join(c.get("source", [])) for c in notebook["cells"]
                    if "ibl = reload(ibl)" in "".join(c.get("source", [])))
        refresh = cell[cell.index("# Refresh only deployment wrappers"):cell.index("RUN_EXPORT =")]
        # Reproduce an older module already resident in a notebook kernel.
        del fitting.LinkedParameter
        namespace = {"ibl": ibl}
        exec("from importlib import import_module, reload\n" + refresh, namespace)
        self.assertIs(ibl.ibeamfit.LinkedParameter, fitting.LinkedParameter)
        self.assertIs(ibl.ibeamcore.Sample, sample.Sample)

    def test_dynamic_export_callback_and_schema_validation(self):
        import onnx
        import onnxruntime as ort
        from examples.ibeamnet.onnx_export import export_graph
        from ibeamlab.ibeamai.export import validate_onnx_contract
        network = RecurrentSurrogate(["Si", "O"], [8], hidden_size=8, ad_embedding_size=4,
            contribution_size=8, decoder_hidden_sizes=[8, 8], refiner_channels=0).eval()
        setup = ibl.ibeamcore.ExperimentalSetup([ibl.ibeamcore.Measurement("RBS", ibl.ibeamcore.Beam("H", 2000))])
        metadata = ibl.ibeamai.ModelMetadata(ibl.ibeamai.ForwardModelMetadata(setup, ibl.ibeamai.LayerInputSchema(['Si', 'O']), ibl.ibeamai.SpectraSchema([ibl.ibeamai.SpectrumSpec('RBS', 8)]), input_transform=ibl.ibeamai.TransformPipeline([ibl.ibeamai.MultiplyScale([1e-05])])))
        for opset in (17, 18):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                def callback(model, example, destination, options):
                    export_graph(model, example, destination, options)
                    graph = onnx.load(destination)
                    self.assertTrue(any(n.op_type == "Loop" for n in graph.graph.node))
                    self.assertEqual(graph.graph.input[0].type.tensor_type.shape.dim[1].dim_param, "layers")
                    onnx.save(graph, path / "graph.onnx")
                package = ibl.ibeamai.export_package(network, torch.ones(2, 1, 2), metadata, path / "forward.ibm",
                    opset=opset, verify=NATIVE, graph_exporter=callback)
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                session = ort.InferenceSession(str(path / "graph.onnx"), options, providers=["CPUExecutionProvider"])
                for layers in (1, 9, 32):
                    values = torch.rand(3, layers, 2)
                    values[:, 0] = 0
                    if layers > 1:
                        values[0, 4:] = 0
                        values[1, 2:] = 0
                        values[2] = 0
                    with torch.no_grad():
                        expected = network(values).numpy()
                    np.testing.assert_allclose(session.run(None, {"inputs": values.numpy()})[0],
                                               expected, rtol=1e-4, atol=1e-5)
                graph = onnx.load(path / "graph.onnx")
                graph.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 1
                with self.assertRaisesRegex(ValueError, "dynamic batch and layer"):
                    validate_onnx_contract(graph, metadata)
                if NATIVE:
                    onnx.save(graph, path / "fixed.onnx")
                    invalid = ibl.ibeamai.Package.from_onnx(path / "fixed.onnx", metadata)
                    with self.assertRaisesRegex(ibl.ibeamcore.InferenceError, "dynamic batch and layer"):
                        ibl.ibeamai.ForwardModel(invalid)

    def test_cpu_tiled_export_multiple_detectors(self):
        import onnx
        import onnxruntime as ort
        from examples.ibeamnet.onnx_export import export_graph, cpu_tiled_graph
        for refinement in (0, 4):
            network = RecurrentSurrogate(["Si", "O"], [8, 11], hidden_size=8,
                ad_embedding_size=4, contribution_size=8, decoder_hidden_sizes=[8],
                refiner_channels=refinement, refiner_kernel=3).eval()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "default.onnx"
                export_graph(network, None, path, dict(input_names=["inputs"],
                    output_names=["outputs"], opset_version=17))
                original = onnx.load(path)
                candidate = cpu_tiled_graph(original, network.spectra_channels)
                self.assertEqual(sum(n.op_type == "Scan" for n in candidate.graph.node),
                                 2 if refinement else 0)
                self.assertEqual([x.SerializeToString() for x in original.graph.initializer],
                                 [x.SerializeToString() for x in candidate.graph.initializer])
                opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
                first = ort.InferenceSession(original.SerializeToString(), opts)
                second = ort.InferenceSession(candidate.SerializeToString(), opts)
                for batch, layers in ((1, 1), (3, 8), (7, 13)):
                    values = torch.rand(batch, layers, 2).numpy()
                    values[-1] = 0
                    np.testing.assert_allclose(first.run(None, {"inputs": values})[0],
                        second.run(None, {"inputs": values})[0], rtol=1e-5, atol=1e-6)

    def test_batched_gru_preserves_weights_predictions_and_gradients(self):
        from examples.ibeamnet.benchmark_forward import reference_forward
        optimized = RecurrentSurrogate(["Si", "O"], [8], hidden_size=8,
            ad_embedding_size=4, contribution_size=8, decoder_hidden_sizes=[8],
            refiner_channels=0).double()
        original = deepcopy(optimized)
        original.gru = torch.nn.GRUCell(4, 8).double()
        original.load_state_dict(optimized.state_dict(), strict=True)
        values = torch.rand(3, 5, 2, dtype=torch.float64)
        values[:, 1] = 0
        values[0, 3:] = 0
        values[2] = 0
        x = values.clone().requires_grad_()
        y = values.clone().requires_grad_()
        actual, expected = optimized(x), reference_forward(original, y)
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(x.grad, y.grad, rtol=1e-8, atol=1e-11)
        for (name, parameter), (old_name, old_parameter) in zip(
                optimized.named_parameters(), original.named_parameters()):
            self.assertEqual(name, old_name)
            torch.testing.assert_close(parameter.grad, old_parameter.grad, rtol=1e-8, atol=1e-11)

    def test_padding_and_gradients(self):
        model = RecurrentSurrogate(["Si", "O"], [8, 11], hidden_size=8, ad_embedding_size=4,
            contribution_size=8, decoder_hidden_sizes=[16, 16], refiner_channels=2, refiner_kernel=3)
        x = torch.tensor([[[.15, .35], [.12, .08]]], requires_grad=True)
        y = model(x)
        self.assertEqual(tuple(y.shape), (1, 19))
        self.assertTrue((y >= 0).all())
        torch.testing.assert_close(model(torch.cat((x, torch.zeros(1, 3, 2)), 1)), y)
        torch.testing.assert_close(model(torch.cat((x[:, :1], torch.zeros(1, 1, 2), x[:, 1:]), 1)), y)
        torch.testing.assert_close(model(torch.zeros(1, 1, 2)), model(torch.zeros(1, 4, 2)))
        loss = SpectrumLoss([{"channels": 8, "loss_weight": 1}, {"channels": 11, "loss_weight": 2}])
        loss(y, torch.ones_like(y)).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0)

    def archived_fixture(self, root):
        import struct
        folder = root / "layers_01"
        folder.mkdir(parents=True)
        reference = root / "reference.xnra"
        reference.write_text("<xnra><sample><spectra><spectrum><geometry><incidenceangle>0</incidenceangle>"
            "<exitangle>30</exitangle><scatteringangle>150</scatteringangle>"
            "</geometry></spectrum></spectra></sample></xnra>", encoding="utf-8")
        metadata = f"""format = 'ibeamlab.dataset'
format_version = 1
complete = true
requested = 3
accepted = 3
failed = 0
invalid = 0
parameter_names = ['thickness', 'Si']
spectrum_labels = ['RBS']
spectrum_lengths = [3]
shards = ['part-000000.ibd']
[[generation.sample.layers]]
thickness = 100.0
[[generation.sample.layers.species]]
element = 'Si'
concentration = 1.0
isotopes = []
[[generation.setup.detectors]]
label = 'RBS'
particle = 'H'
beam_energy = 2000.0
beam_spread = 0.0
calibration_linear = 1.0
calibration_offset = 0.0
calibration_quadratic = 0.0
resolution = 0.0
particles_sr = 1000.0
real_time = 10.0
live_time = 8.0
[[generation.methods]]
label = 'RBS'
reference_file = '{reference.as_posix()}'
[[generation.parameters]]
name = 'thickness'
unit = '1e15 atoms/cm2'
open = true
[generation.parameters.target]
type = 'layer_thickness'
layer = 0
[[generation.parameters]]
name = 'Si'
unit = 'fraction'
open = true
[generation.parameters.target]
type = 'species_concentration'
layer = 0
element = 'Si'
"""
        (folder / "dataset.toml").write_text(metadata, encoding="utf-8")
        def string(value):
            data = value.encode()
            return struct.pack("<I", len(data)) + data
        with (folder / "part-000000.ibd").open("wb") as stream:
            stream.write(b"IBEAMDS1")
            for row in range(3):
                stream.write(struct.pack("<Q", row) + string(str(row)))
                stream.write(struct.pack("<I2dI", 2, 100. + row, 1., 1))
                stream.write(string("RBS") + struct.pack("<Q", row+1))
                stream.write(np.arange(1, row+2, dtype="<f4").tobytes())
        return folder

    def test_archived_source_streaming_and_truncation(self):
        from examples.ibeamnet.archived_dataset import ArchivedDataset
        with tempfile.TemporaryDirectory() as temporary:
            folder = self.archived_fixture(Path(temporary))
            dataset = ArchivedDataset(folder)
            records = list(dataset)
            self.assertEqual(len(records), 3)
            np.testing.assert_array_equal(records[2].result["RBS"].counts, [1, 2, 3])
            self.assertEqual(records[0].result["RBS"].counts.dtype, np.float32)
            self.assertFalse(records[0].parameters.flags.writeable)
            self.assertEqual(dataset.metadata.reference.setup.measurements[0].detector.geometry.scattering_angle, 150)
            shard = folder / "part-000000.ibd"
            # Release mapped arrays before replacing the fixture on Windows.
            del records
            data = shard.read_bytes()
            shard.write_bytes(data[:-1])
            with self.assertRaisesRegex(ValueError, "Truncated"):
                list(dataset)

    def test_configuration_resolves_multiple_source_paths(self):
        text = (ROOT / "examples/ibeamnet/surrogate.toml").read_text(encoding="utf-8-sig")
        text = text.replace('source = "../DataGeneration/datasets/iba_multilayer_13el"',
                            'source = ["first", "second"]')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.toml"
            path.write_text(text, encoding="utf-8")
            config = load_config(path)
            self.assertEqual(config["data"]["source"], [(path.parent / "first").resolve(), (path.parent / "second").resolve()])

    def test_combined_dataset_roots_and_cache_validation(self):
        from examples.ibeamnet.workflow import load_cache
        from examples.ibeamnet.validation import dataset_roots
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = [root / "first", root / "second"]
            for source in sources:
                self.archived_fixture(source)
            config = load_config(ROOT / "examples/ibeamnet/surrogate.toml")
            config["data"].update(source=sources, cache=root / "cache", layer_counts=[1])
            config["spectra"] = [dict(measurement="RBS", count_scale=100., loss_weight=1., exposure_scale=True, rebin=True)]
            manifest = prepare(config)
            self.assertEqual(manifest["records"], 6)
            self.assertEqual([s["start"] for s in manifest["sources"]], [0, 3])
            self.assertEqual(manifest["spectra"][0]["channels"], 3)
            self.assertEqual(load_cache(config)["records"], 6)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                dataset_roots([sources[0], sources[0]])
            config["data"]["source"][1] = root / "different"
            with self.assertRaisesRegex(ValueError, "dataset roots"):
                load_cache(config)

    def test_full_workflow(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "datasets").mkdir()
            config = load_config(ROOT / "examples/ibeamnet/surrogate.toml")
            config["data"].update(source=root / "datasets", cache=root / "cache", layer_counts=[1, 2])
            config["training"].update(output=root / "run", device="cpu", batch_size=8,
                                     schedule=[{"epochs": 2, "learning_rate": .001}])
            config["export"].update(output=root / "packages", verify_native=NATIVE, pileup={})
            config["model"] = dict(hidden_size=8, ad_embedding_size=4, contribution_size=8,
                decoder_hidden_sizes=[16, 16], refiner_channels=2, refiner_kernel=3)
            config["spectra"] = [dict(measurement=label, channels=channels, count_scale=scale,
                loss_weight=1., exposure_scale=True, rebin=True)
                for label, channels, scale in (("RBS", 8, 100.), ("NRA", 11, 25.))]
            for layers in (1, 2):
                reference = ibl.ibeamcore.Experiment(ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(100, {"Si": .5, "O": .5}) for _ in range(layers)]),
                    ibl.ibeamcore.ExperimentalSetup([ibl.ibeamcore.Measurement(label, ibl.ibeamcore.Beam("H", energy),
                        acquisition=ibl.ibeamcore.Acquisition(1000, 10, 8)) for label, energy in (("RBS", 2000), ("NRA", 3000))]))
                parameters, rows = [], []
                for layer in range(layers):
                    parameters.extend([ibl.ibeamcore.ParameterSpec(f"t{layer}", ibl.ibeamcore.LayerThickness(layer)),
                        ibl.ibeamcore.ParameterSpec(f"si{layer}", ibl.ibeamcore.SpeciesConcentration(layer, "Si")),
                        ibl.ibeamcore.ParameterSpec(f"o{layer}", ibl.ibeamcore.SpeciesConcentration(layer, "O"))])
                for i in range(24):
                    fraction = .2 + i * .02
                    rows.append([v for _ in range(layers) for v in (100 + i, fraction, 1 - fraction)])
                rows = np.array(rows)
                if layers == 2:
                    parameters, rows = parameters[::-1], rows[:, ::-1].copy()
                ibl.ibeamai.GenerationPlan(reference, parameters).generate(rows, ibl.ibeamcore.DummySimulator(5 if layers == 1 else 7),
                    config["data"]["source"] / f"layers_{layers:02d}", records_per_shard=9)
            config["data"]["layer_counts"] = [1, 2, 3]
            with self.assertRaisesRegex(ValueError, "missing or incomplete"):
                prepare(config)
            self.assertFalse((root / "cache").exists())
            config["data"]["layer_counts"] = [1, 2]
            manifest = prepare(config)
            self.assertEqual(manifest["records"], 48)
            features = np.load(root / "cache/features.npy", mmap_mode="r")
            self.assertEqual(features.shape, (48, 2, 2))
            np.testing.assert_array_equal(features[:24, 1], 0)
            np.testing.assert_allclose(features[24, 0], np.array([20., 80.]) * config["preprocessing"]["ad_input_factor"])
            targets = np.load(root / "cache/targets.npy", mmap_mode="r")
            np.testing.assert_array_equal(targets[:, 7], 0)
            np.testing.assert_array_equal(targets[:, 15:], 0)
            splits = [np.load(root / f"cache/{name}_indices.npy") for name in ("train", "validation", "test")]
            np.testing.assert_array_equal(np.sort(np.concatenate(splits)), np.arange(48))
            del features, targets
            result = train(config)
            self.assertTrue(np.isfinite(result["test"]["loss"]))
            first_state = load_checkpoint(root / "run/last.pt")
            self.assertEqual(result["history"][-1]["train_loss_kind"], "fixed_subset")
            self.assertEqual(result["history"][-1]["train_samples"], 40)
            self.assertEqual(result["history"][-1]["optimization_samples"], 40)
            self.assertEqual(result["history"][-1]["evaluation_batch_size"], 2048)
            self.assertEqual(len(first_state["evaluation"]["validation_positions"]), 4)
            # A metric policy change must remeasure best weights, not reuse its old score.
            import shutil
            from examples.ibeamnet.training import make_model, make_loader, evaluate
            frozen_model = make_model(manifest, config["model"])
            frozen_model.load_state_dict(first_state["model_state"])
            monitor = make_loader(root / "cache", "train", 2048, 0, torch.device("cpu"),
                positions=first_state["evaluation"]["train_positions"].numpy(), shuffle=False)
            measured_train = evaluate(frozen_model, monitor, SpectrumLoss(manifest["spectra"], **config["loss"]),
                                      manifest["spectra"], torch.device("cpu"))
            self.assertAlmostEqual(result["history"][-1]["train_loss"], measured_train["loss"])
            del monitor
            shutil.copytree(root / "run", root / "new-evaluation")
            changed_evaluation = deepcopy(config)
            changed_evaluation["training"].update(output=root / "new-evaluation", validation_samples=2,
                                                   train_evaluation_samples=3)
            train(changed_evaluation, resume=True)
            policy_state = load_checkpoint(root / "new-evaluation/last.pt")
            best_state = load_checkpoint(root / "new-evaluation/best.pt")
            self.assertEqual(len(policy_state["evaluation"]["validation_positions"]), 2)
            self.assertEqual(len(best_state["evaluation"]["train_positions"]), 3)
            checked_model = make_model(manifest, config["model"])
            checked_model.load_state_dict(best_state["model_state"])
            loader = make_loader(root / "cache", "validation", 2048, 0, torch.device("cpu"),
                positions=best_state["evaluation"]["validation_positions"].numpy(), shuffle=False,
                split_directory=root / "new-evaluation/splits")
            metric = evaluate(checked_model, loader, SpectrumLoss(manifest["spectra"], **config["loss"]),
                              manifest["spectra"], torch.device("cpu"))
            self.assertAlmostEqual(best_state["best_validation_loss"], metric["loss"])
            del loader
            import json
            startup = json.loads((root / "run/startup.json").read_text())
            self.assertTrue(np.isfinite(startup["loaded_weights_validation_loss"]))
            self.assertEqual(startup["validation_samples"], manifest["split_sizes"]["validation"])
            # Even interruption of initial validation has a resumable initial model.
            pending = deepcopy(config)
            pending["training"]["output"] = root / "pending-validation"
            with patch("examples.ibeamnet.training.evaluate", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    train(pending)
            pending_state = load_checkpoint(root / "pending-validation/last.pt")
            self.assertTrue(pending_state["resumable"])
            self.assertEqual(pending_state["completed_epochs"], 0)
            train(pending, resume=True)
            pending_done = load_checkpoint(root / "pending-validation/last.pt")
            self.assertTrue(np.isfinite(pending_done["initial_validation_loss"]))
            # Prefetch settings are wired without creating workers when workers=0.
            from examples.ibeamnet.training import make_loader
            synchronous = make_loader(root / "cache", "validation", 8, 0, torch.device("cpu"))
            self.assertIsNone(synchronous.prefetch_factor)
            self.assertFalse(synchronous.persistent_workers)
            prefetched = make_loader(root / "cache", "validation", 8, 1, torch.device("cpu"),
                                     prefetch_factor=4, persistent_workers=True)
            self.assertEqual(prefetched.prefetch_factor, 4)
            self.assertTrue(prefetched.persistent_workers)
            # A normal Ctrl+C request saves a consistent in-epoch optimizer state.
            import signal
            interrupted_config = deepcopy(config)
            interrupted_config["training"]["output"] = root / "partial"
            original_step = torch.optim.AdamW.step
            updates = 0
            def request_interrupt(optimizer, *args, **kwargs):
                nonlocal updates
                value = original_step(optimizer, *args, **kwargs)
                updates += 1
                if updates == 2:
                    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                return value
            previous_handler = signal.getsignal(signal.SIGINT)
            with patch.object(torch.optim.AdamW, "step", request_interrupt):
                interrupted = train(interrupted_config)
            self.assertIs(signal.getsignal(signal.SIGINT), previous_handler)
            self.assertTrue(interrupted["interrupted"])
            partial_state = load_checkpoint(root / "partial/last.pt")
            self.assertEqual(partial_state["completed_epochs"], 0)
            self.assertEqual(partial_state["partial_epoch"]["seen_samples"], 16)
            self.assertTrue((root / "partial/interrupted.pt").is_file())
            self.assertTrue(np.isfinite(partial_state["initial_validation_loss"]))
            for value in partial_state["optimizer_state"]["state"].values():
                self.assertEqual(int(value["step"]), 2)
            train(interrupted_config, resume=True)
            resumed_partial = load_checkpoint(root / "partial/last.pt")
            complete = load_checkpoint(root / "run/last.pt")
            self.assertIsNone(resumed_partial["partial_epoch"])
            for key in complete["model_state"]:
                torch.testing.assert_close(resumed_partial["model_state"][key], complete["model_state"][key], rtol=0, atol=0)
            for key, values in complete["optimizer_state"]["state"].items():
                for name, value in values.items():
                    torch.testing.assert_close(resumed_partial["optimizer_state"]["state"][key][name], value, rtol=0, atol=0)
            torch.testing.assert_close(resumed_partial["loader_rng"], complete["loader_rng"], rtol=0, atol=0)
            # Extend the first stage: resume in its middle, then cross into stage 2.
            config["training"]["schedule"] = [{"epochs": 3, "learning_rate": .001},
                                               {"epochs": 2, "learning_rate": .0001}]
            train(config, resume=True)
            resumed = load_checkpoint(root / "run/last.pt")
            self.assertEqual(resumed["completed_epochs"], 5)
            self.assertEqual([h["learning_rate"] for h in resumed["history"]], [.001] * 3 + [.0001] * 2)
            self.assertEqual([h["stage"] for h in resumed["history"]], [1, 1, 1, 2, 2])
            control = deepcopy(config)
            control["training"]["output"] = root / "uninterrupted"
            train(control)
            uninterrupted = load_checkpoint(root / "uninterrupted/last.pt")
            for key in resumed["model_state"]:
                torch.testing.assert_close(resumed["model_state"][key], uninterrupted["model_state"][key], rtol=0, atol=0)
            # Append stage 3. An update followed by interruption must not publish a partial epoch.
            config["training"]["schedule"].append({"epochs": 1, "learning_rate": .00005})
            step = torch.optim.AdamW.step
            def interrupt(optimizer, *args, **kwargs):
                step(optimizer, *args, **kwargs)
                raise KeyboardInterrupt()
            with patch.object(torch.optim.AdamW, "step", interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    train(config, resume=True)
            self.assertEqual(load_checkpoint(root / "run/last.pt")["completed_epochs"], 5)
            train(config, resume=True)
            control["training"]["schedule"] = deepcopy(config["training"]["schedule"])
            train(control, resume=True)
            resumed = load_checkpoint(root / "run/last.pt")
            uninterrupted = load_checkpoint(root / "uninterrupted/last.pt")
            self.assertEqual(resumed["history"][-1]["learning_rate"], .00005)
            for key in resumed["model_state"]:
                torch.testing.assert_close(resumed["model_state"][key], uninterrupted["model_state"][key], rtol=0, atol=0)
            for state in resumed["optimizer_state"]["state"].values():
                self.assertEqual(int(state["step"]), 30)  # 6 epochs * 5 batches; AdamW was never reset.
            invalid_config = deepcopy(config)
            invalid_config["training"]["schedule"] = [{"epochs": 1, "learning_rate": .001}]
            with self.assertRaisesRegex(ValueError, "shorter"):
                train(invalid_config, resume=True)
            invalid_config = deepcopy(config)
            invalid_config["training"]["batch_size"] = 4
            invalid_config["training"]["weight_decay"] = .002
            before_settings_change = load_checkpoint(root / "run/last.pt")
            train(invalid_config, resume=True)
            after_settings_change = load_checkpoint(root / "run/last.pt")
            self.assertEqual(after_settings_change["training_settings"]["batch_size"], 4)
            self.assertEqual(after_settings_change["optimizer_state"]["param_groups"][0]["weight_decay"], .002)
            for key in before_settings_change["model_state"]:
                torch.testing.assert_close(after_settings_change["model_state"][key],
                                           before_settings_change["model_state"][key], rtol=0, atol=0)
            # Plateaued validation must not skip the final low-rate stage or
            # replace the protected best with equally good/latest weights.
            plateau = deepcopy(config)
            plateau["training"].update(output=root / "plateau",
                schedule=[{"epochs": 2, "learning_rate": .001}, {"epochs": 1, "learning_rate": .0001}])
            with patch("examples.ibeamnet.training.evaluate", return_value={"loss": 1., "samples": 4, "relative_l1": {}}):
                train(plateau)
            self.assertEqual(load_checkpoint(root / "plateau/last.pt")["completed_epochs"], 3)
            self.assertEqual(load_checkpoint(root / "plateau/best.pt")["epoch"], -1)
            # Weights-only initialization is distinct from exact training resume.
            weights = load_checkpoint(root / "run/best.pt")
            weights["format"] = "ibeamlab.forward-weights"
            atomic_checkpoint(root / "initial.pt", weights)
            warm = deepcopy(config)
            warm["training"].update(output=root / "warm", schedule=[{"epochs": 1, "learning_rate": .0001}])
            with patch.object(torch.optim.AdamW, "step", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    train(warm, initial_weights=root / "initial.pt")
            initial = load_checkpoint(root / "warm/last.pt")
            self.assertEqual(initial["completed_epochs"], 0)
            self.assertEqual(initial["optimizer_state"]["state"], {})
            for key, value in weights["model_state"].items():
                torch.testing.assert_close(initial["model_state"][key], value, rtol=0, atol=0)
            train(warm, resume=True)
            for value in load_checkpoint(root / "warm/last.pt")["optimizer_state"]["state"].values():
                self.assertEqual(int(value["step"]), 5)
            with self.assertRaisesRegex(ValueError, "either"):
                train(warm, resume=True, initial_weights=root / "initial.pt")
            reports = export(config)
            self.assertTrue(any(r["layers"] > 2 for r in reports))
            self.assertEqual(len(list((root / "packages").glob("*.ibm"))), 1)
            package = ibl.ibeamai.Package.open(root / "packages/forward.ibm")
            with_pileup = deepcopy(config)
            with_pileup["export"].update(output=root / "pileup-package", pileup={
                "RBS": dict(enabled=True, targets_pileup_free=True, tau_seconds=4e-7)})
            export(with_pileup)
            corrected_package = ibl.ibeamai.Package.open(root / "pileup-package/forward.ibm")
            self.assertIsInstance(corrected_package.metadata.model.output_preparation[0].steps[-1], ibl.ibeamai.Pileup)
            self.assertNotIsInstance(corrected_package.metadata.model.output_preparation[1].steps[-1], ibl.ibeamai.Pileup)
            self.assertEqual(package.metadata.input_width(), 2)
            self.assertEqual(package.metadata.input_rank(), 3)
            self.assertEqual(package.metadata.output_width(), 19)
            self.assertEqual(len(package.metadata.model.output_preparation), 2)
            self.assertEqual(package.metadata.model.input_preparation.elements, ["Si", "O"])
            self.assertEqual(package.metadata.model.input_transform.steps[0].factors, [config["preprocessing"]["ad_input_factor"]])
            self.assertIn("RecurrentSurrogate", package.metadata.provenance)
            if NATIVE:
                from dataclasses import replace
                from examples.ibeamnet.training import make_model
                from ibeamlab._engine import engine
                state = load_checkpoint(root / "run/best.pt")
                network = make_model(manifest, state["model_options"]).eval()
                network.load_state_dict(state["model_state"])
                model = ibl.ibeamai.ForwardModel(package)
                for layers in (1, 2, 8, 32):
                    reference = ibl.ibeamcore.Experiment(ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(50000, {"O": .75, "Si": .25})
                        for _ in range(layers)]), package.metadata.model.reference_setup)
                    physical = np.tile(np.array([[12500., 37500.]], dtype=np.float32), (layers, 1))
                    saved = physical.copy()
                    original = model.predict(reference)
                    direct = model.predict_areal_density(physical)
                    np.testing.assert_array_equal(physical, saved)
                    with torch.no_grad():
                        expected = network(torch.from_numpy((physical * config["preprocessing"]["ad_input_factor"])[None])).numpy()[0]
                    np.testing.assert_allclose(original["RBS"].counts, expected[:8] * 100, rtol=2e-4)
                    np.testing.assert_allclose(direct["NRA"].counts, original["NRA"].counts, rtol=2e-4)
                    measurements = reference.setup.measurements
                    changed = replace(reference, setup=ibl.ibeamcore.ExperimentalSetup([
                        replace(m, acquisition=replace(m.acquisition, particles_sr=2000 if m.label == "RBS" else 500))
                        for m in measurements[::-1]]))
                    predicted = model.predict(changed)
                    np.testing.assert_allclose(predicted["RBS"].counts, original["RBS"].counts * 2)
                    np.testing.assert_allclose(predicted["NRA"].counts, original["NRA"].counts * .5)
                for invalid in (np.zeros((0, 2), np.float32), np.ones((2, 3), np.float32),
                                np.full((2, 2), -1, np.float32), np.full((2, 2), np.nan, np.float32)):
                    with self.assertRaises(ibl.ibeamcore.InferenceError):
                        model.predict_areal_density(invalid)
                missing = ibl.ibeamcore.Experiment(ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(100, {"Si": 1})]), reference.setup)
                np.testing.assert_allclose(model.predict(missing)["RBS"].counts,
                    model.predict_areal_density(np.array([[100, 0]], np.float32))["RBS"].counts)
                unsupported = replace(missing, sample=ibl.ibeamcore.Sample([ibl.ibeamcore.Layer(100, {"Fe": 1})]))
                with self.assertRaises(ibl.ibeamcore.InferenceError):
                    model.predict(unsupported)
            if NATIVE:
                import _ibeamlab
                subprocess.run([sys.executable, str(ROOT / "examples/ibeamnet/predict.py"),
                    str(root / "packages/forward.ibm"), str(root / "datasets/layers_02"),
                    "--extension-dir", str(Path(_ibeamlab.__file__).parent),
                    "--output", str(root / "prediction.npz")], check=True)
                with np.load(root / "prediction.npz") as arrays:
                    self.assertEqual(arrays["prediction_NRA"].shape, (11,))
            config["data"]["cache"] = root / "cropped-cache"
            config["spectra"][0]["channels"] = 1
            with self.assertRaisesRegex(ValueError, "nonzero spectrum tail"):
                prepare(config)
            self.assertFalse((root / "cropped-cache/manifest.json").exists())
            self.assertTrue((root / "cropped-cache/incomplete").exists())
            config["data"]["cache"] = root / "automatic-cache"
            for spec in config["spectra"]:
                spec.pop("channels")
            automatic = prepare(config)
            self.assertEqual([s["channels"] for s in automatic["spectra"]], [7, 7])
            self.assertTrue(all("channels" not in spec for spec in config["spectra"]))
            targets = np.load(root / "automatic-cache/targets.npy", mmap_mode="r")
            self.assertEqual(targets.shape, (48, 14))
            np.testing.assert_array_equal(targets[:24, 5:7], 0)
            np.testing.assert_array_equal(targets[:24, 12:14], 0)
            del targets
            from examples.ibeamnet.workflow import load_cache
            self.assertEqual(load_cache(config)["spectra"], automatic["spectra"])
            data_only = {key: config[key] for key in ("format", "format_version", "data", "preprocessing", "spectra")}
            self.assertEqual(load_cache(data_only)["spectra"], automatic["spectra"])
            # Explicit checkpoint widths still require an exact cache contract.
            config["spectra"][0]["channels"] = 8
            with self.assertRaisesRegex(ValueError, "cache.spectra"):
                load_cache(config)


if __name__ == "__main__":
    unittest.main()
