"""Literals the queue answers with."""

from dataclasses import dataclass
from typing import ClassVar, final


@final
@dataclass(frozen=True, slots=True)
class JobFailure:
    """Failure codes a job can record for itself."""

    #: What a job records when it died of a defect rather than a failure
    #: it could name. Mirrors the transport's ``ErrorCode.INTERNAL``,
    #: which is the value a caller will read back.
    defect: ClassVar[str] = "internal"


@final
@dataclass(frozen=True, slots=True)
class WorkerLog:
    """Format strings the queue worker logs with.

    ``%s`` placeholders rather than f-strings: logging interpolates
    lazily, so a suppressed record costs nothing to not format.
    """

    webhook_failed: ClassVar[str] = "Webhook for %s could not be sent"
    job_raised: ClassVar[str] = "Job %s raised"
    job_defect: ClassVar[str] = "Job %s ended in a defect"
    progress_failed: ClassVar[str] = "Could not store progress for job %s"
    renew_failed: ClassVar[str] = "Could not renew the lease for job %s"
    claim_failed: ClassVar[str] = "Could not claim a queued job"
    claim_retry_seconds: ClassVar[float] = 1.0


@final
@dataclass(frozen=True, slots=True)
class ResultDescription:
    """Descriptions of the segmentation result fields."""

    detection_score: ClassVar[str] = (
        "Detector confidence that the box matches."
    )
    mask_score: ClassVar[str] = "IoU the refiner predicts for its own mask."
    combined_confidence: ClassVar[str] = "Product of the two scores above."
    genders: ClassVar[str] = "0 = Male, 1 = Female. One entry per face."
    age_bands: ClassVar[str] = (
        "Estimated age range per face, index-aligned with genders."
    )
    age_bands_digits: ClassVar[str] = (
        "Youngest and oldest age of each band, inclusive, index-aligned with"
        " age_bands."
    )
    is_adult: ClassVar[str] = (
        "True only when every detected face clears the age threshold."
    )
    age_screen_status: ClassVar[str] = (
        "Classification of the face estimate when screening was requested."
    )
    mask: ClassVar[str] = "Base64 PNG grayscale mask."
    exclusion_mask: ClassVar[str] = (
        "Base64 PNG union of accepted exclusions in original coordinates."
    )
    image: ClassVar[str] = (
        "Base64 PNG of the source under bbox. Null when the caller declined"
        " cropping, since the uncropped image is the one it already holds."
    )
    regions: ClassVar[str] = (
        "One entry when the masks were merged, one per retained detection when"
        " the caller asked for a split."
    )
    detections: ClassVar[str] = "Every detection retained after filtering."
    confidence: ClassVar[str] = "Weakest retained detection's confidence."
    reliable: ClassVar[str] = "Whether confidence clears the threshold."


__all__: list[str] = ["JobFailure", "WorkerLog", "ResultDescription"]
