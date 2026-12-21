"""Schema of a queued job, and of the answer it eventually carries."""

from typing import Self, final

from pydantic import BaseModel, ConfigDict, Field

from app.application.jobs.results import SegmentSchema
from app.domain import Job, JobProgress, JobState
from app.interfaces.http.openapi_constants import (
    JobDescription,
    JobExample,
    JobField,
    OpenApiKey,
)


@final
class JobSchema(BaseModel):
    """What a caller polls for, and collects."""

    # One example rather than a generated one: the generated body fills
    # every field at once, which is a shape no real answer ever has.
    model_config = ConfigDict(
        frozen=True,
        json_schema_extra={
            OpenApiKey.examples: [{
                JobField.identifier: JobExample.identifier,
                JobField.state: JobState.QUEUED,
                JobField.created_at: JobExample.accepted_at,
                JobField.updated_at: JobExample.accepted_at,
                JobField.queue_position: JobExample.queue_position,
            }]
        },
    )

    identifier: str = Field(..., description=JobDescription.identifier)
    state: JobState = Field(
        ...,
        description=JobDescription.state,
    )
    created_at: float
    updated_at: float
    progress: JobProgress | None = Field(
        default=None,
        description=JobDescription.progress,
    )
    error: str | None = Field(default=None, description=JobDescription.error)
    result: SegmentSchema | None = Field(
        default=None, description=JobDescription.result
    )
    queue_position: int | None = Field(
        default=None,
        description=JobDescription.queue_position,
    )

    @classmethod
    def of(
        cls,
        job: Job,
        result: SegmentSchema | None = None,
        queue_position: int | None = None,
    ) -> Self:
        """Project a job onto the wire.

        :param job: The job as stored.
        :type job: app.domain.Job
        :param result: Its answer, when it has one.
        :type result: SegmentSchema | None
        :param queue_position: Jobs ahead of it, while queued.
        :type queue_position: int | None
        :returns: The wire representation.
        :rtype: JobSchema
        """
        return cls(
            identifier=job.identifier,
            state=job.state,
            created_at=job.created_at,
            updated_at=job.updated_at,
            progress=job.progress,
            error=job.error,
            result=result,
            queue_position=queue_position,
        )


__all__: list[str] = ["JobSchema"]
