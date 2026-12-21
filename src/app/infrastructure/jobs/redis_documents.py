"""Validated job metadata, state and results stored as JSON in Redis."""

from typing import Self, final

from pydantic import BaseModel, ConfigDict, Field

from app.application.jobs import JobPayload
from app.application.jobs.results import SegmentSchema
from app.application.policies import SegmentOptions
from app.domain import Job, JobMilestone, JobStage, JobState


@final
class PayloadDocument(BaseModel):
    """How a payload's metadata is written to and read from the store.

    Pydantic here for the same reason as at the HTTP boundary: what
    comes back out of a store is untrusted text until something has
    checked its shape. The image travels beside this, as bytes.
    """

    model_config = ConfigDict(frozen=True)

    prompt: str
    backend: str
    person_mode: bool
    require_adult: bool = False
    options: SegmentOptions
    callback_url: str | None = None
    negative_prompt: str | None = Field(
        default=None, exclude_if=lambda prompt: prompt is None
    )

    @classmethod
    def of(cls, payload: JobPayload) -> Self:
        """Project a payload onto its stored form, image excepted.

        :param payload: What the worker will need.
        :type payload: app.application.jobs.JobPayload
        :returns: The storable document.
        :rtype: PayloadDocument
        """
        return cls(
            prompt=payload.prompt,
            backend=payload.backend,
            person_mode=payload.person_mode,
            require_adult=payload.require_adult,
            options=payload.options,
            callback_url=payload.callback_url,
            negative_prompt=payload.negative_prompt,
        )

    def payload(self, image: bytes) -> JobPayload:
        """Rebuild the payload as it was accepted.

        :param image: The bytes stored alongside this document.
        :type image: bytes
        :returns: The payload.
        :rtype: app.application.jobs.JobPayload
        """
        return JobPayload(
            image=image,
            prompt=self.prompt,
            backend=self.backend,
            person_mode=self.person_mode,
            require_adult=self.require_adult,
            options=self.options,
            callback_url=self.callback_url,
            negative_prompt=self.negative_prompt,
        )


@final
class IdempotencyDocument(BaseModel):
    """What one spent idempotency key remembers.

    The hash is what tells a replay from a conflict: the same key with
    the same request is the client retrying, and with a different one it
    is a client reusing a key it should not have. Only the hash is kept,
    never the request -- comparing digests answers the question, and
    storing the payload twice would double what an abandoned key costs.
    """

    model_config = ConfigDict(frozen=True)

    request_hash: str
    identifier: str


@final
class JobDocument(BaseModel):
    """How a job's state is written to and read from the store."""

    model_config = ConfigDict(frozen=True)

    identifier: str
    state: JobState
    created_at: float
    updated_at: float
    error: str | None = None
    milestones: tuple[JobMilestone, ...] = Field(
        default=(), max_length=len(JobStage)
    )

    @classmethod
    def of(cls, job: Job) -> Self:
        """Project a job onto its stored form.

        :param job: The job to record.
        :type job: app.domain.Job
        :returns: The storable document.
        :rtype: JobDocument
        """
        return cls(
            identifier=job.identifier,
            state=job.state,
            created_at=job.created_at,
            updated_at=job.updated_at,
            error=job.error,
            milestones=job.milestones,
        )

    def job(self) -> Job:
        """Rebuild the recorded job.

        :returns: The job.
        :rtype: app.domain.Job
        """
        return Job(
            identifier=self.identifier,
            state=self.state,
            created_at=self.created_at,
            updated_at=self.updated_at,
            error=self.error,
            milestones=self.milestones,
        )


@final
class ResultDocument(BaseModel):
    """How a finished job's answer is stored.

    ``body`` is the model, so what comes back out of Redis is validated
    against the schema before anything reads a field of it - which is
    the whole reason a document sits between the store and the wire.
    """

    model_config = ConfigDict(frozen=True)

    body: SegmentSchema | None = None
    error: str | None = None


__all__: list[str] = [
    "IdempotencyDocument",
    "JobDocument",
    "PayloadDocument",
    "ResultDocument",
]
