"""What a queued job is, as a value."""

from dataclasses import dataclass, replace
from typing import Self

from app.domain.jobs.constants import Lifecycle
from app.domain.jobs.types import JobStage, JobState


@dataclass(frozen=True, slots=True)
class JobMilestone:
    """Entry into a stage of the segmentation pipeline."""

    stage: JobStage
    at: float


@dataclass(frozen=True, slots=True)
class JobProgress:
    """Observed progress expressed as stages rather than elapsed time."""

    stage: JobStage
    sequence: int
    completed: int
    total: int


@dataclass(frozen=True, slots=True)
class Job:
    """One queued segmentation, and how far it has got.

    The result itself is not here: it is several megabytes of encoded
    pixels, and a caller polling for state should not carry them on
    every answer.
    """

    identifier: str
    state: JobState
    created_at: float
    updated_at: float
    #: Machine-readable reason, set only when ``state`` is ``FAILED``.
    error: str | None = None
    milestones: tuple[JobMilestone, ...] = ()

    @property
    def progress(self) -> JobProgress | None:
        """Project the latest milestone and completed stages.

        :returns: Progress for a job with at least one observed stage.
        :rtype: JobProgress | None
        """
        if not self.milestones:
            return None
        total: int = len(JobStage)
        observed: int = len(self.milestones)
        return JobProgress(
            stage=self.milestones[-1].stage,
            sequence=observed + int(self.terminal),
            completed=(
                total if self.state is JobState.SUCCEEDED else observed - 1
            ),
            total=total,
        )

    def at_milestone(self, index: int) -> Self:
        """Replay the running snapshot at an observed milestone index.

        :param index: Zero-based index into this job's recorded milestones.
        :type index: int
        :returns: The job as it was on entering that stage.
        :rtype: Job
        """
        return replace(
            self,
            state=JobState.RUNNING,
            updated_at=self.milestones[index].at,
            error=None,
            milestones=self.milestones[: index + 1],
        )

    @property
    def terminal(self) -> bool:
        """Report whether this job can still change.

        :returns: ``True`` when no transition remains.
        :rtype: bool
        """
        return self.state in Lifecycle.terminal


__all__: list[str] = ["Job", "JobMilestone", "JobProgress"]
