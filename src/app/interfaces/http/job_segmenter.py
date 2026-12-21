"""Adapt segmentation and screening outcomes to public job results."""

from app.application.jobs import JobPayload, JobResult, ProgressReporter
from app.application.use_cases.process_job import Segmenter
from app.bootstrap import Application, SegmentOutcome
from app.domain import (
    AgeScreenStatus,
    DeviceExhausted,
    FaceAnalysisUnavailable,
    JobStage,
    NoDetection,
    PersonPayload,
    Prompt,
    SegmentedImage,
    SourceImage,
    classify_age,
)
from app.infrastructure.imaging.image_codec import decode_image, encode_png
from app.interfaces.http.failure_constants import ErrorCode
from app.interfaces.http.schemas import RegionSchema, SegmentSchema


def build_job_segmenter(wired: Application) -> Segmenter:
    """Bind the wired application into what a worker can call.

    Translation lives here rather than in the worker: mapping a typed
    outcome onto a wire body is the transport's job, and the worker has
    no business knowing what a caller will read.

    :param wired: The assembled application.
    :type wired: app.bootstrap.Application
    :returns: A callable turning one payload into one result.
    :rtype: app.application.use_cases.process_job.Segmenter
    """

    def run(payload: JobPayload, report: ProgressReporter) -> JobResult:
        """Run one payload to a result.

        :param payload: What the caller submitted.
        :type payload: app.application.jobs.JobPayload
        :param report: Observer of the running stages.
        :type report: app.application.jobs.ProgressReporter
        :returns: The body, or the failure code that stopped it.
        :rtype: app.application.jobs.JobResult
        """
        source: SourceImage = decode_image(payload.image)
        prompt: Prompt = Prompt.parse(payload.prompt)
        screening_requested: bool = (
            payload.person_mode or payload.require_adult
        )
        try:
            person: PersonPayload | None = (
                wired.analyse_faces(source) if screening_requested else None
            )
        except FaceAnalysisUnavailable:
            person = None
        age_status: AgeScreenStatus | None = (
            classify_age(person) if screening_requested else None
        )
        if (
            payload.require_adult
            and age_status is AgeScreenStatus.AGE_RESTRICTED
        ):
            return JobResult(error=ErrorCode.AGE_RESTRICTED)
        outcome: SegmentOutcome = wired.segment(
            payload.backend,
            source,
            prompt,
            person if payload.person_mode else None,
            payload.options,
            report=report,
            negative_prompt=(
                None
                if payload.negative_prompt is None
                else Prompt.parse(payload.negative_prompt)
            ),
        )
        match outcome:
            case NoDetection():
                return JobResult(error=ErrorCode.NO_DETECTION)
            case DeviceExhausted():
                return JobResult(error=ErrorCode.OUT_OF_MEMORY)
            case SegmentedImage():
                report(JobStage.ENCODING)
                body: SegmentSchema = SegmentSchema.of(
                    result=outcome,
                    prompt=prompt.text,
                    segmenter=payload.backend,
                    regions=RegionSchema.of_all(outcome.regions, encode_png),
                    exclusion_mask=(
                        None
                        if outcome.exclusion_mask is None
                        else encode_png(outcome.exclusion_mask)
                    ),
                    adult_screen_passed=(
                        True if payload.require_adult else None
                    ),
                    age_screen_status=age_status,
                )
                return JobResult(body=body)

    return run


__all__: list[str] = ["build_job_segmenter"]
