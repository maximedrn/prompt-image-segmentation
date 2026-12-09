"""Domain literals.

Grouped into ``final`` dataclasses whose fields are ``ClassVar``: they
are namespaces, never instantiated, so a caller reads
``MaskValues.foreground`` rather than a module-level singleton.

``ClassVar`` is not decoration. On a slotted dataclass, an ordinary
field read from the class returns the slot descriptor rather than its
default, which would compare an ``int`` against a ``member_descriptor``
and fail at runtime.
"""

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import ClassVar, final


@final
@dataclass(frozen=True, slots=True)
class MaskValues:
    """Pixel values of a binary mask, and the split between them."""

    background: ClassVar[int] = 0
    foreground: ClassVar[int] = 255
    #: Anything strictly above this counts as foreground when decoding a
    #: mask that has been through PNG encoding.
    threshold: ClassVar[int] = 127


@final
@dataclass(frozen=True, slots=True)
class ScoreBounds:
    """Range every model score is clamped into before leaving the domain."""

    minimum: ClassVar[float] = 0.0
    maximum: ClassVar[float] = 1.0


@final
@dataclass(frozen=True, slots=True)
class PercentageBounds:
    """Range accepted by the padding and dilation ratios."""

    minimum: ClassVar[float] = 0.0
    maximum: ClassVar[float] = 100.0
    #: Divisor turning a percentage into a ratio.
    whole: ClassVar[float] = 100.0


@final
@dataclass(frozen=True, slots=True)
class DomainText:
    """Prompt syntax and messages for domain failures.

    Here rather than inline for the same reason as everywhere else:
    a message a caller can read is part of the contract, and the
    contract is not written in the middle of a function.
    """

    #: A caller error: the prompt arrived empty.
    empty_prompt: ClassVar[str] = "Prompt must not be empty."
    category_separator: ClassVar[str] = "."
    #: A defect: the use case filters before it merges, so an empty set
    #: means the caller of this rule skipped that step.
    empty_union: ClassVar[str] = "Cannot union an empty set of masks."


@unique
class ImageMode(StrEnum):
    """Pillow image modes this application produces or consumes."""

    RGB = "RGB"
    GRAYSCALE = "L"


@unique
class ImageFormat(StrEnum):
    """Encodings used on the wire."""

    PNG = "PNG"


@unique
class AgeBand(StrEnum):
    """Age ranges an estimator can report.

    Bands, not years: the estimators available under a permissive
    licence classify into ranges. That costs precision exactly where it
    matters, because the adult threshold falls *inside* ``TEEN``.
    """

    INFANT = "infant"
    CHILD = "child"
    TEEN = "teen"
    TWENTIES = "twenties"
    THIRTIES = "thirties"
    FORTIES = "forties"
    FIFTIES = "fifties"
    SIXTIES = "sixties"
    SEVENTIES_PLUS = "seventies-plus"


__all__: list[str] = [
    "DomainText",
    "MaskValues",
    "PercentageBounds",
    "ScoreBounds",
    "ImageMode",
    "ImageFormat",
    "AgeBand",
]
