"""SIMNRA simulation backend and XNRA reference geometry."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from .._engine import engine, to_core
from ..ibeamcore.exceptions import SimnraUnavailableError, ValidationError
from ..ibeamcore.sample import Geometry
from ..ibeamcore.simulation import Simulator


@dataclass(frozen=True, slots=True)
class SimnraMethod:
    """Associate one measurement with a SIMNRA reference project.

    Parameters
    ----------
    measurement : str
        Measurement label to simulate.
    reference : str or pathlib.Path
        Reference project supplying geometry defaults and backend physics choices.
    particle : str
        Expected particle identifier for this method; must match the request.

    Notes
    -----
    A measurement may explicitly override reference geometry through its Detector.
    For XNRA files, reference_geometry() reads the actual saved angles without
    starting SIMNRA. Other project formats require explicit geometry.
    """
    measurement: str
    reference: Path
    particle: str

    def reference_geometry(self):
        """Read the detector geometry from a single-spectrum XNRA reference.

        Returns
        -------
        Geometry
            Saved incidence, exit and scattering angles in degrees.

        Raises
        ------
        ValidationError
            The file is unreadable, is not supported XML, has missing or ambiguous
            spectrum geometry, or contains invalid angles.

        Notes
        -----
        No COM worker is started. References containing multiple spectrum geometries
        require an explicit caller-selected Geometry instead of an inferred choice.
        """
        try:
            root = ET.parse(self.reference).getroot()
            for node in root.iter():
                node.tag = node.tag.rsplit("}", 1)[-1]
            geometries = root.findall("./sample/spectra/spectrum/geometry")
            if len(geometries) != 1:
                raise ValueError("expected one spectrum geometry; specify geometry explicitly for ambiguous references")
            geometry = geometries[0]
            return Geometry(float(geometry.findtext("incidenceangle")),
                            float(geometry.findtext("exitangle")),
                            float(geometry.findtext("scatteringangle")))
        except (OSError, ET.ParseError, TypeError, ValueError) as error:
            raise ValidationError(f"Cannot read detector geometry from {self.reference}: {error}") from error

    def to_core(self):
        """Convert this description to an owning native value.

        Returns
        -------
        ibeamlab.native.SimnraMethod
            Native value for lower-level workflows.

        Notes
        -----
        Copies the measurement, path and particle mapping; it does not start SIMNRA.
        """
        value = engine().SimnraMethod()
        value.measurement, value.reference, value.particle = self.measurement, Path(self.reference), self.particle
        return value


class SimnraSimulator(Simulator):
    """Simulate spectra with persistent Windows SIMNRA COM workers.

    Parameters
    ----------
    methods : sequence of SimnraMethod
        Exactly one reference mapping per requested measurement.
    workers : int, default=1
        Number of native COM workers.
    multithreaded_apartment : bool, default=True
        Initialize each worker using the multithreaded COM apartment model.
    reuse_target_topology : bool, default=True
        Reuse compatible layers and isotope identities between calls. Replacements
        append new layers before removing old layers to retain cross-section choices.
    fast_calculation : bool, default=False
        Use SIMNRA CalculateSpectrumFast. This is a distinct approximation and can
        differ numerically from the standard calculation.

    Raises
    ------
    SimnraUnavailableError
        The native backend cannot be created with the supplied build or configuration.

    Notes
    -----
    Requires a SIMNRA-enabled Windows build and an installed SIMNRA runtime.
    COM activation may occur when simulation starts. Inspect returned failure
    diagnostics as well as constructor errors.

    Use as a context manager to release workers promptly. Workers claim unowned
    applications using OLEUser; interactive and already-owned applications are skipped.
    Calls on one wrapper must be serialized. A completed batch is ordered by input,
    regardless of worker completion order. Geometry maps directly to Alpha/Beta/Theta.
    """
    def __init__(self, methods, *, workers=1, multithreaded_apartment=True,
                 reuse_target_topology=True, fast_calculation=False, capture_elemental=False):
        """Configure persistent COM workers; see SimnraSimulator for all options.
        """
        config = engine().SimnraConfig()
        config.methods = [to_core(m) for m in methods]
        config.workers = workers
        config.multithreaded_apartment = multithreaded_apartment
        config.fast_calculation = fast_calculation
        config.reuse_target_topology = reuse_target_topology
        config.capture_elemental = capture_elemental
        try:
            self._core = engine().SimnraSimulator(config)
        except (ValueError, RuntimeError) as error:
            raise SimnraUnavailableError(str(error)) from error

    @property
    def capabilities(self):
        """Return elemental-spectrum and project-export support for this build."""
        return self._core.capabilities()

    def export_project(self, experiment, path, *, measured=()):
        """Evaluate and save one measurement as a new SIMNRA project.

        Uses a dedicated COM thread. Optional measured counts occupy spectrum 1;
        the calculated spectrum is preserved as spectrum 2. Refuses overwrite.
        """
        self._core.export_project(to_core(experiment), Path(path), measured)

    def close(self):
        """Request cancellation and release the native worker sessions.

        Notes
        -----
        Safe to call repeatedly. Prefer constructing a new backend after closing;
        reset_stop() alone does not guarantee that closed resources can be reused.
        """
        self._core.close()

    def __enter__(self):
        """Return this simulator for context-managed execution.

        Returns
        -------
        SimnraSimulator
            This instance.
        """
        return self

    def __exit__(self, *args):
        """Release worker sessions when leaving the context.

        Parameters
        ----------
        args : tuple
            Exception context supplied by the context-manager protocol.

        Notes
        -----
        Exceptions from the context body are not suppressed.
        """
        self.close()
