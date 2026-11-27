"""Domain vocabulary: the closed sets and the aliases.

Enumerations and type aliases only. Values that happen to be literals
live in ``constants.py``; anything with behaviour lives with its
concern.
"""

from enum import IntEnum, unique
from typing import NamedTuple, final

from numpy import uint8
from numpy.typing import NDArray

from app.domain.constants import ImageMode, ImageFormat, AgeBand

type MaskArray = NDArray[uint8]
"""Grayscale (H, W) uint8, in ``{MaskValues.background, .foreground}``."""


@unique
class Gender(IntEnum):
    """Gender codes returned under ``response.person.genders``."""

    MALE = 0
    FEMALE = 1


@final
class AgeRange(NamedTuple):
    """The ages a band can contain, both ends included."""

    youngest: int
    oldest: int


__all__: list[str] = [
    "AgeBand",
    "AgeRange",
    "Gender",
    "ImageFormat",
    "ImageMode",
    "MaskArray",
]
