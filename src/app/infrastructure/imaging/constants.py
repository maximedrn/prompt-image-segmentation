"""Literals of the pixel plumbing."""

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import ClassVar, final


@final
@dataclass(frozen=True, slots=True)
class Dilation:
    """How the mask dilation kernel is built."""

    iterations: ClassVar[int] = 1
    #: A kernel needs at least one pixel, hence the offset on each axis.
    minimum_kernel_size: ClassVar[int] = 1


@unique
class TextEncoding(StrEnum):
    """Character encodings used when serialising to the wire."""

    UTF8 = "utf-8"


__all__: list[str] = ["Dilation", "TextEncoding"]
