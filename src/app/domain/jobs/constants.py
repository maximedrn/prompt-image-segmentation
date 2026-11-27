"""Literals of the job lifecycle."""

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import ClassVar, final


@unique
class JobState(StrEnum):
    """Where a job is in its life."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@unique
class JobStage(StrEnum):
    """The ordered work stages of one segmentation."""

    PREPARING = "preparing"
    DETECTING = "detecting"
    REFINING = "refining"
    ENCODING = "encoding"


@final
@dataclass(frozen=True, slots=True)
class Lifecycle:
    """Which states end a job's life."""

    terminal: ClassVar[frozenset[JobState]] = frozenset({
        JobState.SUCCEEDED,
        JobState.FAILED,
        JobState.CANCELLED,
    })


__all__: list[str] = ["Lifecycle", "JobStage", "JobState"]
