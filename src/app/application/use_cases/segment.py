"""Segment an image from a text prompt."""

from typing import Final, Never

from stateless.effect import Effect, throw, throws

from app.application.capabilities import MaskDilator
from app.application.effects import (
    Detect,
    Refine,
    SegmentEffect,
    SegmentFailure,
    need_mask_dilator,
    need_mask_refiner,
    need_object_detector,
    need_segmentation_policy,
)
from app.application.jobs import ProgressReporter
from app.application.policies import (
    ResolvedOptions,
    SegmentationPolicy,
    SegmentOptions,
    resolve_options,
)
from app.domain import (
    BBox,
    Detection,
    DeviceExhausted,
    JobStage,
    MaskArray,
    NoDetection,
    PersonPayload,
    PixelBox,
    Prompt,
    SegmentedImage,
    SegmentRegion,
    SourceImage,
    above_confidence,
    bbox_from_mask,
    clamp_score,
    crop_to_bbox,
    is_reliable,
    subtract_mask,
    union_masks,
)


def _score_detections(
    boxes: tuple[PixelBox, ...],
    detection_scores: tuple[float, ...],
    mask_scores: tuple[float, ...],
) -> tuple[Detection, ...]:
    """Zip boxes with their two scores into domain detections.

    Pure: no requirement, no recoverable failure, so it stays an ordinary
    function rather than an effect.

    :param boxes: Boxes the detector returned.
    :type boxes: tuple[app.domain.PixelBox, ...]
    :param detection_scores: Detector confidence per box.
    :type detection_scores: tuple[float, ...]
    :param mask_scores: Refiner self-assessed IoU per box.
    :type mask_scores: tuple[float, ...]
    :returns: One scored detection per box, truncated to the shortest
        input so a length mismatch degrades instead of raising.
    :rtype: tuple[app.domain.Detection, ...]
    """
    return tuple(
        Detection(
            box=box,
            detection_score=clamp_score(detection_score),
            mask_score=clamp_score(mask_score),
        )
        for box, detection_score, mask_score in zip(
            boxes, detection_scores, mask_scores
        )
    )


#: What a caller gets when it asks for nothing in particular.
_DEFAULT_OPTIONS: Final[SegmentOptions] = SegmentOptions()


def _region(
    mask: MaskArray,
    image: SourceImage,
    detection: Detection,
    dilator: MaskDilator,
    options: ResolvedOptions,
    *,
    exclusion: MaskArray | None,
) -> SegmentRegion:
    """Shape one mask the way the caller asked for it.

    :param mask: Full-size mask for this region.
    :type mask: app.domain.MaskArray
    :param image: Source image the mask belongs to.
    :type image: app.domain.SourceImage
    :param detection: Detection this region answers for.
    :type detection: app.domain.Detection
    :param dilator: The dilation capability.
    :type dilator: app.application.capabilities.MaskDilator
    :param options: Resolved per-request options.
    :type options: app.application.policies.ResolvedOptions
    :param exclusion: Accepted exclusions on the full source grid.
    :type exclusion: app.domain.MaskArray | None
    :returns: The region, cropped and dilated as requested.
    :rtype: app.domain.SegmentRegion
    """
    bbox: BBox = bbox_from_mask(mask, options.padding_percentage)
    shaped: MaskArray = crop_to_bbox(mask, bbox) if options.crop else mask
    dilated: MaskArray = dilator.dilate(shaped, options.dilation_percentage)
    if exclusion is not None:
        excluded: MaskArray = (
            crop_to_bbox(exclusion, bbox) if options.crop else exclusion
        )
        dilated = subtract_mask(dilated, excluded)
        if not options.crop:
            bbox = bbox_from_mask(dilated, options.padding_percentage)
    return SegmentRegion(
        bbox=bbox,
        mask=dilated,
        image=crop_to_bbox(image.pixels, bbox) if options.crop else None,
        detection=detection,
    )


def _regions(
    retained: tuple[tuple[MaskArray, Detection], ...],
    image: SourceImage,
    dilator: MaskDilator,
    options: ResolvedOptions,
    exclusion: MaskArray | None,
) -> tuple[SegmentRegion, ...]:
    """Shape the retained masks into the regions the caller asked for.

    :param retained: Surviving masks paired with their detection.
    :type retained: tuple[tuple[app.domain.MaskArray,
        app.domain.Detection], ...]
    :param image: Source image the masks belong to.
    :type image: app.domain.SourceImage
    :param dilator: The dilation capability.
    :type dilator: app.application.capabilities.MaskDilator
    :param options: Resolved per-request options.
    :type options: app.application.policies.ResolvedOptions
    :param exclusion: Accepted exclusions on the full source grid.
    :type exclusion: app.domain.MaskArray | None
    :returns: One region per detection when split, otherwise a single
        region for their union.
    :rtype: tuple[app.domain.SegmentRegion, ...]
    """
    if options.split_masks:
        return tuple(
            _region(
                mask, image, detection, dilator, options, exclusion=exclusion
            )
            for mask, detection in retained
        )
    # The union answers for its weakest member: one poor mask in the
    # merge contaminates all of it.
    weakest: Detection = min(
        (detection for _, detection in retained),
        key=lambda detection: detection.confidence,
    )
    return (
        _region(
            union_masks(tuple(mask for mask, _ in retained)),
            image,
            weakest,
            dilator,
            options,
            exclusion=exclusion,
        ),
    )


type RetainedMasks = tuple[tuple[MaskArray, Detection], ...]


def _retained_masks(
    boxes: tuple[PixelBox, ...],
    detection_scores: tuple[float, ...],
    masks: tuple[MaskArray, ...],
    mask_scores: tuple[float, ...],
    minimum_confidence: float,
) -> RetainedMasks:
    """Pair masks with their detections after applying the confidence floor.

    :param boxes: Detector boxes for one prompt.
    :type boxes: tuple[app.domain.PixelBox, ...]
    :param detection_scores: Detector score for each box.
    :type detection_scores: tuple[float, ...]
    :param masks: Refined masks in detector order.
    :type masks: tuple[app.domain.MaskArray, ...]
    :param mask_scores: Refiner score for each mask.
    :type mask_scores: tuple[float, ...]
    :param minimum_confidence: Minimum combined score to retain.
    :type minimum_confidence: float
    :returns: Retained masks and detections for that prompt.
    :rtype: tuple[tuple[app.domain.MaskArray, app.domain.Detection], ...]
    """
    scored: tuple[Detection, ...] = _score_detections(
        boxes, detection_scores, mask_scores
    )
    kept: frozenset[Detection] = frozenset(
        above_confidence(scored, minimum_confidence)
    )
    return tuple(
        (mask, detection)
        for mask, detection in zip(masks, scored)
        if detection in kept
    )


def _refine_categories(
    image: SourceImage,
    prompt: Prompt,
    negative_prompt: Prompt | None,
    minimum_confidence: float,
    *,
    detect: Detect,
    refine: Refine,
    report: ProgressReporter | None,
) -> Effect[Never, SegmentFailure, tuple[RetainedMasks, RetainedMasks]]:
    """Detect the captions separately and refine both groups in one batch.

    :param image: Decoded source image.
    :type image: app.domain.SourceImage
    :param prompt: Positive detection caption.
    :type prompt: app.domain.Prompt
    :param negative_prompt: Optional exclusion caption.
    :type negative_prompt: app.domain.Prompt | None
    :param minimum_confidence: Combined confidence required for either group.
    :type minimum_confidence: float
    :param detect: Operation detecting one caption.
    :type detect: app.application.effects.Detect
    :param refine: Operation refining selected boxes on the source grid.
    :type refine: app.application.effects.Refine
    :param report: Optional observer of the running stages.
    :type report: app.application.jobs.ProgressReporter | None
    :returns: An effect yielding retained positive and negative masks.
    :rtype: stateless.effect.Effect
    """
    if report is not None:
        report(JobStage.DETECTING)
    boxes, detection_scores = yield from detect(image, prompt)
    if not boxes:
        yield from throw(NoDetection(prompt=prompt.text))
    negative_boxes: tuple[PixelBox, ...] = ()
    negative_scores: tuple[float, ...] = ()
    if negative_prompt is not None:
        negative_boxes, negative_scores = yield from detect(
            image, negative_prompt
        )

    if report is not None:
        report(JobStage.REFINING)
    # One refinement pass shares the image encoding across both groups.
    masks, mask_scores = yield from refine(image, boxes + negative_boxes)
    positive_count: int = len(boxes)
    return (
        _retained_masks(
            boxes,
            detection_scores,
            masks[:positive_count],
            mask_scores[:positive_count],
            minimum_confidence,
        ),
        _retained_masks(
            negative_boxes,
            negative_scores,
            masks[positive_count:],
            mask_scores[positive_count:],
            minimum_confidence,
        ),
    )


def segment(
    image: SourceImage,
    prompt: Prompt,
    person: PersonPayload | None = None,
    options: SegmentOptions = _DEFAULT_OPTIONS,
    report: ProgressReporter | None = None,
    *,
    negative_prompt: Prompt | None = None,
) -> SegmentEffect:
    """Detect, refine, filter, shape and score one image.

    :param image: Decoded source image.
    :type image: app.domain.SourceImage
    :param prompt: Validated prompt.
    :type prompt: app.domain.Prompt
    :param person: Face summary to attach, when one was requested.
    :type person: app.domain.PersonPayload | None
    :param options: What this caller asked of this segmentation.
    :type options: app.application.policies.SegmentOptions
    :param report: Optional observer of the running stages.
    :type report: app.application.jobs.ProgressReporter | None
    :param negative_prompt: Categories to exclude from positive masks.
    :type negative_prompt: app.domain.Prompt | None
    :returns: The effect producing the shaped, scored result.
    :rtype: app.application.effects.SegmentEffect
    """
    detect: Detect = throws(DeviceExhausted)(
        (yield from need_object_detector()).detect
    )
    refine: Refine = throws(DeviceExhausted)(
        (yield from need_mask_refiner()).refine
    )
    dilator: MaskDilator = yield from need_mask_dilator()
    policy: SegmentationPolicy = yield from need_segmentation_policy()
    resolved: ResolvedOptions = resolve_options(options, policy)

    retained, excluded = yield from _refine_categories(
        image,
        prompt,
        negative_prompt,
        resolved.minimum_confidence,
        detect=detect,
        refine=refine,
        report=report,
    )
    if not retained:
        yield from throw(NoDetection(prompt=prompt.text))

    exclusion: MaskArray | None = (
        union_masks(tuple(mask for mask, _ in excluded)) if excluded else None
    )
    regions: tuple[SegmentRegion, ...] = _regions(
        retained, image, dilator, resolved, exclusion
    )
    if exclusion is not None and not any(
        region.mask.any() for region in regions
    ):
        yield from throw(NoDetection(prompt=prompt.text))

    detections: tuple[Detection, ...] = tuple(
        detection for _, detection in retained
    )
    confidence: float = min(detection.confidence for detection in detections)
    return SegmentedImage(
        regions=regions,
        detections=detections,
        confidence=confidence,
        reliable=is_reliable(confidence, policy.reliability_threshold),
        person=person,
        exclusion_mask=exclusion,
    )


__all__: list[str] = ["segment"]
