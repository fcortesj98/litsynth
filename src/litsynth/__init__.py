"""litsynth: a multi-agent system for automated literature research."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("litsynth")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0"

__all__ = ["__version__"]
