"""What a job carries in and what it carries out.

The payload is the request frozen at acceptance time: once ``POST /jobs``
answers, the connection is gone and nothing can be asked of the caller
again, so everything the worker needs has to be here.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import final

from app.application.jobs.results import SegmentSchema
from app.application.policies import SegmentOptions
from app.domain import Job, JobStage

type ProgressReporter = Callable[[JobStage], None]
"""Reports entry into a stage from the inference thread."""


@final
@dataclass(frozen=True, slots=True)
class JobPayload:
    """One accepted segmentation request, awaiting a worker.

    The image travels as the bytes that arrived rather than a decoded
    array: decoding is a validation boundary, and repeating it in the
    worker keeps the acceptance path cheap and the store small.
    """

    image: bytes
    prompt: str
    backend: str
    person_mode: bool
    options: SegmentOptions
    #: Where to post the outcome, when the caller asked for a push.
    callback_url: str | None = None
    negative_prompt: str | None = None
    require_adult: bool = False


@final
@dataclass(frozen=True, slots=True)
class JobClaim:
    """One attempt, or the terminal failure committed by recovery."""

    job: Job
    payload: JobPayload
    attempt: int
    renew_every: float


@final
@dataclass(frozen=True, slots=True)
class IdempotentRequest:
    """The caller's claim that this submission is one they already made.

    The hash is computed over what makes a request materially the same
    -- the image, the prompt, the backend, the mode and the options --
    and deliberately not over the callback URL or anything else the
    caller cannot keep stable across an honest retry.

    Only the digest travels and only the digest is stored. Two hashes
    being equal is the whole question; the requests behind them are
    never compared, so neither has to be kept.

    The scope is who is claiming, not what they claimed. The key is a
    string the caller picks, so two callers picking the same one would
    otherwise share a ledger entry -- and the second would be handed
    the first's job.
    """

    key: str
    request_hash: str
    scope: str


@final
@dataclass(frozen=True, slots=True)
class JobResult:
    """What a finished job leaves behind for the caller to collect.

    Either a body or a failure code, never both: the state on the job
    itself says which one to read.

    ``body`` is the model itself rather than a mapping of it: a queue
    that answered with a bare ``dict`` would leave every reader to
    guess, and would let a store hand back something no schema had
    checked.
    """

    body: SegmentSchema | None = None
    error: str | None = None


__all__: list[str] = [
    "IdempotentRequest",
    "JobClaim",
    "JobPayload",
    "JobResult",
    "ProgressReporter",
]
