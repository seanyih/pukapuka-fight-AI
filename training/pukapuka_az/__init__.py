"""AlphaZero-style training suite for the pukapuka animal-shogi mini game."""
from . import _core as core  # noqa: F401

__all__ = ["core", "licenses"]


def licenses() -> str:
    """License texts: MIT (this project) and BSD-2-Clause (bundled clausecker/dobutsu)."""
    return core.licenses()
__version__ = "0.1.0"
