"""Fast dependency cache and runtime packaging checks; no network or training."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"tools"))
import prepare_local_dependencies as dependencies
import build_local
from package_gpu_runtime import package


class BuildToolsTests(unittest.TestCase):
    def test_local_build_opts_in_to_extended_checks(self):
        windows = SimpleNamespace(name="nt", cpu_count=lambda: 8, environ={})
        with tempfile.TemporaryDirectory() as temporary, patch.object(build_local, "os", windows), \
             patch.object(build_local, "ROOT", Path(temporary)), \
             patch.object(build_local, "prepare_sdk", return_value=Path(temporary)/"sdk"), \
             patch.object(build_local, "prepare_minion"), patch.object(build_local.importlib, "import_module"):
            for arguments, enabled in (([], "OFF"), (["--simnra-tests", "--benchmark-tests"], "ON")):
                with self.subTest(arguments=arguments), patch.object(sys, "argv", ["build_local.py", *arguments]), \
                     patch.object(build_local, "run") as run:
                    build_local.main()
                commands = [call.args[0] for call in run.call_args_list]
                self.assertIn(f"-DIBEAMLAB_BUILD_SIMNRA_TESTS={enabled}", commands[0])
                self.assertIn(f"-DIBEAMLAB_REQUIRE_SIMNRA_TEST_RUNTIME={enabled}", commands[0])
                self.assertIn(f"-DIBEAMLAB_TEST_BENCHMARKS={enabled}", commands[0])
                self.assertEqual(commands[2][0], "ctest")
                self.assertEqual(commands[3][1], "--install")

    def sdk(self, directory, gpu=False):
        directory = Path(directory)
        (directory/"include").mkdir(parents=True)
        (directory/"include/onnxruntime_cxx_api.h").touch()
        (directory/"lib").mkdir()
        for name in ("onnxruntime.lib", "onnxruntime.dll"):
            (directory/"lib"/name).touch()
        if gpu:
            for name in ("onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll"):
                (directory/"lib"/name).touch()
        return directory

    def test_explicit_sdk_never_downloads(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(dependencies.urllib.request, "urlretrieve") as fetch:
            sdk = self.sdk(Path(temporary)/"existing")
            self.assertEqual(dependencies.prepare_sdk("CPU", sdk), sdk.resolve())
            fetch.assert_not_called()

    def test_invalid_override_fails_without_download(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(dependencies.urllib.request, "urlretrieve") as fetch:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                dependencies.prepare_sdk("CPU", Path(temporary)/"missing")
            fetch.assert_not_called()

    def test_cpu_sdk_rejected_for_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            sdk = self.sdk(Path(temporary)/"cpu")
            with self.assertRaisesRegex(ValueError, "GPU ONNX Runtime"):
                dependencies.validate_sdk(sdk, "CUDA")

    def test_cuda_sdk_supports_both_providers(self):
        with tempfile.TemporaryDirectory() as temporary:
            sdk = self.sdk(Path(temporary)/"cuda", gpu=True)
            for provider in ("CPU", "CUDA"):
                self.assertEqual(dependencies.validate_sdk(sdk, provider), sdk.resolve())

    def test_cached_sdk_never_downloads(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(dependencies, "CACHE", Path(temporary)), \
             patch.object(dependencies.urllib.request, "urlretrieve") as fetch:
            sdk = self.sdk(Path(temporary)/"onnxruntime"/dependencies.ORT_VERSION/"cpu")
            self.assertEqual(dependencies.prepare_sdk("CPU"), sdk.resolve())
            fetch.assert_not_called()

    def test_gpu_bundle_rejects_cpu_installation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root/"share/ibeamlab/runtime-manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"provider": "CPU"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CUDA build"):
                package(root, root/"gpu.zip", [])
            self.assertFalse((root/"gpu.zip").exists())


    def installation(self, root):
        native = root/"bin"
        native.mkdir()
        for name in ("ibeamlab.dll", "onnxruntime.dll", "onnxruntime_providers_cuda.dll",
                     "onnxruntime_providers_shared.dll", "cudnn64_9.dll", "ibeamlab_runtime_probe.exe"):
            (native/name).write_bytes(b"fixture")
        share = root/"share/ibeamlab"
        share.mkdir(parents=True)
        (share/"probe.onnx").write_bytes(b"probe")
        (share/"runtime-manifest.json").write_text(json.dumps({"provider": "CUDA"}), encoding="utf-8")

    def test_failed_probe_never_publishes_bundle(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.installation(root)
            failure = SimpleNamespace(returncode=1, stdout="", stderr="missing CUDA DLL")
            with patch("package_gpu_runtime.subprocess.run", return_value=failure):
                with self.assertRaisesRegex(RuntimeError, "Isolated CPU probe failed"):
                    package(root, root/"bundle.zip", [])
            self.assertFalse((root/"bundle.zip").exists())

    def test_bundle_contains_verified_file_hashes(self):
        from types import SimpleNamespace
        import zipfile
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.installation(root)
            for name in ("ibeamlab/__init__.py", "ibeamlab/py.typed",
                         "ibeamlab/ibeamcore/__init__.py", "ibeamlab/ibeamsim/__init__.py",
                         "ibeamlab/ibeamai/__init__.py", "ibeamlab/ibeamfit/__init__.py"):
                source = root/name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text("# Fixture\n", encoding="utf-8")
            success = SimpleNamespace(returncode=0, stdout=json.dumps({
                "onnxruntime_version": "test", "output_count": 1, "output_sum": 2}), stderr="")
            with patch("package_gpu_runtime.subprocess.run", return_value=success):
                output = package(root, root/"bundle.zip", [])
            with zipfile.ZipFile(output) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                entry = manifest["files"]["ibeamlab.dll"]
                self.assertEqual(entry["sha256"], dependencies.checksum(root/"bin/ibeamlab.dll"))
                self.assertEqual(archive.read("runtime/ibeamlab.dll"), b"fixture")
                for domain in ("ibeamcore", "ibeamsim", "ibeamai", "ibeamfit"):
                    name = f"ibeamlab/{domain}/__init__.py"
                    self.assertEqual(archive.read(f"runtime/{name}"), (root/name).read_bytes())
                    self.assertEqual(manifest["files"][name]["sha256"], dependencies.checksum(root/name))
                self.assertEqual(len(manifest["checks"]), 2)


if __name__ == "__main__":
    unittest.main()
