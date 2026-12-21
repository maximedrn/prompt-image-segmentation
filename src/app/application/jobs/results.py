"""Pydantic projection of one segmentation result.

In the application layer rather than beside the transport, because it
is what a *job* produces: :class:`~app.application.jobs.JobResult`
names this type, and a queue that answered with an untyped mapping
would be handing its caller something nothing had checked.

The HTTP layer re-exports these, so they remain the response models the
OpenAPI document is generated from.
"""

from collections.abc import Callable
from typing import Literal, Self, final

from pydantic import BaseModel, ConfigDict, Field

from app.application.jobs.constants import ResultDescription
from app.domain import (
    AgeScreenStatus,
    BBox,
    Detection,
    MaskArray,
    PersonPayload,
    SegmentedImage,
    SegmentRegion,
    age_range,
)


@final
class BBoxSchema(BaseModel):
    """A bounding box in original-image pixel coordinates."""

    model_config = ConfigDict(frozen=True)

    x: int
    y: int
    width: int
    height: int

    @classmethod
    def of(cls, bbox: BBox) -> Self:
        """Project a domain box onto the wire.

        :param bbox: Domain bounding box.
        :type bbox: app.domain.BBox
        :returns: The wire representation.
        :rtype: BBoxSchema
        """
        return cls(x=bbox.x, y=bbox.y, width=bbox.width, height=bbox.height)


@final
class DetectionSchema(BaseModel):
    """One detection and the two scores behind its confidence."""

    model_config = ConfigDict(frozen=True)

    detection_score: float = Field(
        ..., description=ResultDescription.detection_score
    )
    mask_score: float = Field(..., description=ResultDescription.mask_score)
    confidence: float = Field(
        ..., description=ResultDescription.combined_confidence
    )

    @classmethod
    def of(cls, detection: Detection) -> Self:
        """Project a domain detection onto the wire.

        :param detection: Domain detection.
        :type detection: app.domain.Detection
        :returns: The wire representation.
        :rtype: DetectionSchema
        """
        return cls(
            detection_score=detection.detection_score,
            mask_score=detection.mask_score,
            confidence=detection.confidence,
        )


@final
class PersonSchema(BaseModel):
    """Face-analysis summary, present only when it was requested."""

    model_config = ConfigDict(frozen=True)

    genders: list[int] = Field(..., description=ResultDescription.genders)
    age_bands: list[str] = Field(
        ...,
        description=ResultDescription.age_bands,
    )
    age_bands_digits: list[tuple[int, int]] = Field(
        ...,
        description=ResultDescription.age_bands_digits,
    )
    is_adult: bool = Field(
        ...,
        description=ResultDescription.is_adult,
    )

    @classmethod
    def of(cls, person: PersonPayload) -> Self:
        """Project a domain payload onto the wire.

        :param person: Domain face summary.
        :type person: app.domain.PersonPayload
        :returns: The wire representation.
        :rtype: PersonSchema
        """
        return cls(
            genders=[int(gender) for gender in person.genders],
            age_bands=[band.value for band in person.age_bands],
            age_bands_digits=[age_range(band) for band in person.age_bands],
            is_adult=person.is_adult,
        )


@final
class RegionSchema(BaseModel):
    """One returned mask, its box, and the detection behind it."""

    model_config = ConfigDict(frozen=True)

    bbox: BBoxSchema
    mask: str = Field(..., description=ResultDescription.mask)
    image: str | None = Field(
        default=None,
        description=ResultDescription.image,
    )
    detection: DetectionSchema

    @classmethod
    def of_all(
        cls,
        regions: tuple[SegmentRegion, ...],
        encode: Callable[[MaskArray], str],
    ) -> list[Self]:
        """Project every region, encoding the pixels on the way out.

        The encoder is injected rather than imported: this module knows
        the wire, not the codec, and both callers already hold one.

        :param regions: What the use case produced.
        :type regions: tuple[app.domain.SegmentRegion, ...]
        :param encode: Turns a pixel array into its wire text.
        :type encode: collections.abc.Callable[[MaskArray], str]
        :returns: One wire region per domain region, in order.
        :rtype: list[RegionSchema]
        """
        return [
            cls.of(
                region,
                mask=encode(region.mask),
                image=(None if region.image is None else encode(region.image)),
            )
            for region in regions
        ]

    @classmethod
    def of(cls, region: SegmentRegion, mask: str, image: str | None) -> Self:
        """Project a domain region onto the wire.

        :param region: What the use case produced for one mask.
        :type region: app.domain.SegmentRegion
        :param mask: Base64 PNG of the region's mask.
        :type mask: str
        :param image: Base64 PNG of the cropped source, if cropped.
        :type image: str | None
        :returns: The wire representation.
        :rtype: RegionSchema
        """
        return cls(
            bbox=BBoxSchema.of(region.bbox),
            mask=mask,
            image=image,
            detection=DetectionSchema.of(region.detection),
        )


@final
class SegmentSchema(BaseModel):
    """Complete response of a successful segmentation."""

    model_config = ConfigDict(frozen=True)

    prompt: str
    regions: list[RegionSchema] = Field(
        ...,
        description=ResultDescription.regions,
    )
    detections: list[DetectionSchema] = Field(
        ..., description=ResultDescription.detections
    )
    confidence: float = Field(..., description=ResultDescription.confidence)
    reliable: bool = Field(..., description=ResultDescription.reliable)
    segmenter: str
    person: PersonSchema | None = None
    age_screen_status: AgeScreenStatus | None = Field(
        default=None,
        description=ResultDescription.age_screen_status,
        exclude_if=lambda status: status is None,
    )
    adult_screen_passed: Literal[True] | None = Field(
        default=None, exclude_if=lambda result: result is None
    )
    exclusion_mask: str | None = Field(
        default=None,
        description=ResultDescription.exclusion_mask,
        exclude_if=lambda mask: mask is None,
    )

    @classmethod
    def of(
        cls,
        result: SegmentedImage,
        prompt: str,
        segmenter: str,
        regions: list[RegionSchema],
        exclusion_mask: str | None = None,
        *,
        adult_screen_passed: Literal[True] | None = None,
        age_screen_status: AgeScreenStatus | None = None,
    ) -> Self:
        """Assemble the response from a domain result.

        :param result: What the use case produced.
        :type result: app.domain.SegmentedImage
        :param prompt: Prompt the caller supplied.
        :type prompt: str
        :param segmenter: Backend that served the request.
        :type segmenter: str
        :param regions: Encoded regions, in the order produced.
        :type regions: list[RegionSchema]
        :param exclusion_mask: Encoded full-frame exclusion, if one exists.
        :type exclusion_mask: str | None
        :param adult_screen_passed: Attestation of a required adult check.
        :type adult_screen_passed: Literal[True] | None
        :param age_screen_status: Classification of the face estimate.
        :type age_screen_status: AgeScreenStatus | None
        :returns: The wire representation.
        :rtype: SegmentSchema
        """
        return cls(
            prompt=prompt,
            regions=regions,
            detections=[
                DetectionSchema.of(detection)
                for detection in result.detections
            ],
            confidence=result.confidence,
            reliable=result.reliable,
            segmenter=segmenter,
            exclusion_mask=exclusion_mask,
            adult_screen_passed=adult_screen_passed,
            age_screen_status=age_screen_status,
            person=(
                None
                if result.person is None
                else PersonSchema.of(result.person)
            ),
        )


__all__: list[str] = [
    "BBoxSchema",
    "DetectionSchema",
    "PersonSchema",
    "RegionSchema",
    "SegmentSchema",
]
