"""Ion-beam analysis through the core, simulation, model, and fitting subpackages."""
from importlib.metadata import PackageNotFoundError, version

from . import ibeamai, ibeamcore, ibeamfit, ibeamsim

try:
    __version__ = version("ibeamlab")
except PackageNotFoundError:
    __version__ = "0.1.0.dev0"

__all__ = ["ibeamcore", "ibeamsim", "ibeamai", "ibeamfit"]
