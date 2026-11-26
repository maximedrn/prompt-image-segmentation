"""The states one job can be in."""

from enum import StrEnum, unique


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


__all__: list[str] = ["JobStage", "JobState"]
