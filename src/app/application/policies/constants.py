"""Configuration values for application policies."""

from enum import StrEnum, unique


@unique
class CompilationMode(StrEnum):
    """Whether model inference is compiled, and how shapes are handled."""

    EAGER = "eager"
    AUTO = "auto"
    DYNAMIC = "dynamic"


@unique
class JobBackend(StrEnum):
    """Where queued work is kept.

    Chosen by an operator, never inferred from whether Redis happens to
    answer. A queue that silently falls back to process memory hands a
    caller a ``202`` and an identifier that a second worker - or the
    next restart - knows nothing about.
    """

    REDIS = "redis"
    MEMORY = "memory"


__all__: list[str] = ["CompilationMode", "JobBackend"]
