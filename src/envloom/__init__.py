"""envloom: create and select RL environments for software-engineering agents on demand.

The project is pre-alpha. The specification lives in ``docs/`` (start with ``docs/README.md``).
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("envloom")
except PackageNotFoundError:  # pragma: no cover
    # Only reached when running from a source tree without an install.
    __version__ = "0.0.0"

__all__ = ["__version__"]
