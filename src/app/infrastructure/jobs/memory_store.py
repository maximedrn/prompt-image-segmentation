"""Process-local job store.

Implements :class:`~app.application.capabilities.JobStore` without a
server behind it, for the deployments that have none: a checkout being
developed against, the test suite, and the single-container Space.

Its limits are the reason it is selected explicitly rather than fallen
back to. Nothing here outlives the process, and nothing here is visible
to a second one: two uvicorn workers would each accept jobs the other
answers ``404`` for. ``JOB_BACKEND=redis`` is the answer to both, and
the operator is the one who picks.

Retention is honoured the way Redis honours it - an entry is dropped
once its window elapses - so a caller sees the same expiry behaviour
whichever backend is serving.
"""

from asyncio import Event
from asyncio import TimeoutError as AsyncTimeoutError
from asyncio import wait_for
from collections import deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic, time
from typing import final

from app.application.capabilities.jobs import JobChangeWaiter
from app.application.jobs import (
    IdempotentRequest,
    JobClaim,
    JobFailure,
    JobPayload,
    JobResult,
)
from app.application.policies import JobPolicy
from app.domain import Admission, Job, JobState, fail
from app.infrastructure.jobs.constants import Claiming


@final
@dataclass(slots=True)
class _Entry:
    """One job, everything it carries, and when it stops existing."""

    job: Job
    payload: JobPayload | None
    result: JobResult | None
    expires_at: float
    attempt: int = 0
    leased_until: float = 0.0

    def owns(self, attempt: int) -> bool:
        """Check the fence and expiry before mutating an attempt."""
        return self.attempt == attempt and monotonic() < self.leased_until


def _claim_key(idempotency: IdempotentRequest) -> tuple[str, str]:
    """Name a claim by who made it as well as by what they called it.

    The key is a string the caller picks, so two callers picking the
    same one must not share an entry -- the second would be handed the
    first's job.

    :param idempotency: The caller's claim.
    :type idempotency: app.application.jobs.IdempotentRequest
    :returns: The scoped claim key.
    :rtype: tuple[str, str]
    """
    return (idempotency.scope, idempotency.key)


@final
@dataclass(slots=True)
class _Claim:
    """One spent idempotency key, and what it was spent on.

    Expires with the job it names, like every other entry here: a claim
    outliving its job would answer a replay with an identifier that has
    already been purged.
    """

    request_hash: str
    identifier: str
    expires_at: float


@final
class InMemoryJobStore:
    """Keeps jobs in this process, and only for as long as it runs."""

    def __init__(self, policy: JobPolicy) -> None:
        """Start empty, bound to the same retention Redis would apply.

        :param policy: Retention and queue bounds.
        :type policy: app.application.policies.JobPolicy
        """
        self._policy: JobPolicy = policy
        self._entries: dict[str, _Entry] = {}
        self._claims: dict[tuple[str, str], _Claim] = {}
        self._queue: deque[str] = deque()
        # Lets ``claim`` sleep until there is work rather than poll for
        # it, which is what keeps an idle worker off the CPU.
        self._arrived: Event = Event()
        self._watchers: dict[str, set[Event]] = {}

    def _notify(self, identifier: str) -> None:
        for watcher in self._watchers.get(identifier, ()):
            watcher.set()

    @asynccontextmanager
    async def watch(self, identifier: str) -> AsyncGenerator[JobChangeWaiter]:
        """Register a job watcher before the caller reads the stored state."""
        changed: Event = Event()
        watchers: set[Event] = self._watchers.setdefault(identifier, set())
        watchers.add(changed)

        async def receive() -> None:
            """Wait until this process commits a transition for the job."""
            await changed.wait()
            changed.clear()

        try:
            yield receive
        finally:
            watchers.discard(changed)
            if not watchers:
                del self._watchers[identifier]

    def _purge(self) -> None:
        now: float = time()
        expired: set[str] = {
            identifier
            for identifier, entry in self._entries.items()
            if entry.expires_at <= now
        }
        if not expired:
            return
        for identifier in expired:
            del self._entries[identifier]
            self._notify(identifier)
        self._queue = deque(
            identifier
            for identifier in self._queue
            if identifier not in expired
        )
        # Claims expire on their own clock rather than with the entries
        # above: a claim outlives nothing, but a job cancelled early
        # would otherwise take its claim with it and let the same key
        # queue a second job.
        self._claims = {
            key: claim
            for key, claim in self._claims.items()
            if claim.expires_at > now
        }

    def _expiry(self) -> float:
        return time() + self._policy.retention_seconds

    async def open(self) -> None:
        """Acquire nothing: the store is already here."""

    async def close(self) -> None:
        """Release nothing, for the same reason."""

    # A method because it implements the JobStore capability, which the
    # transport holds as an instance.
    # pylint: disable-next=no-self-use
    async def ready(self) -> bool:
        """Report that the store can serve.

        Always: there is nothing to reach. The store is this object, and
        if the process is answering at all then so is it.

        :returns: ``True``.
        :rtype: bool
        """
        return True

    async def enqueue(
        self,
        job: Job,
        payload: JobPayload,
        idempotency: IdempotentRequest | None = None,
    ) -> Admission:
        """Store a job and put it in line, unless something says not to.

        Admission and storage cannot interleave here: there is no await
        between the depth check and the append, so the event loop cannot
        hand another request the same place in line. The idempotency
        claim is decided in the same uninterrupted stretch, and for the
        same reason.

        :param job: The freshly queued job.
        :type job: app.domain.Job
        :param payload: Everything the worker will need.
        :type payload: app.application.jobs.JobPayload
        :param idempotency: The caller's key and request hash, when one
            was supplied.
        :type idempotency: app.application.jobs.IdempotentRequest | None
        :returns: What became of the submission.
        :rtype: app.domain.Admission
        """
        self._purge()
        if idempotency is not None:
            if (
                spent := self._claims.get(_claim_key(idempotency))
            ) is not None:
                return (
                    Admission.replay(spent.identifier)
                    if spent.request_hash == idempotency.request_hash
                    else Admission.conflict()
                )
        if (position := len(self._queue)) >= self._policy.max_queue_depth:
            return Admission.full()
        self._entries[job.identifier] = _Entry(
            job=job,
            payload=payload,
            result=None,
            expires_at=self._expiry(),
        )
        self._queue.append(job.identifier)
        if idempotency is not None:
            self._claims[_claim_key(idempotency)] = _Claim(
                request_hash=idempotency.request_hash,
                identifier=job.identifier,
                expires_at=self._expiry(),
            )
        self._arrived.set()
        self._notify(job.identifier)
        return Admission.accepted(position)

    def _recover(self, now: float) -> _Entry | None:
        expired = (
            entry
            for entry in self._entries.values()
            if 0 < entry.leased_until <= now
        )
        return min(expired, key=lambda entry: entry.leased_until, default=None)

    def _take(self) -> _Entry | None:
        # A cancelled job is skipped rather than run: cancellation only
        # rewrites the state, so its identifier is still in the queue.
        while self._queue:  # pylint: disable=while-used
            entry: _Entry | None = self._entries.get(self._queue.popleft())
            if entry is None or entry.payload is None:
                continue
            if entry.job.state is JobState.QUEUED and not entry.attempt:
                return entry
        return None

    def _lease(self, entry: _Entry, now: float) -> JobClaim | None:
        if (payload := entry.payload) is None:
            return None
        if entry.attempt >= self._policy.max_attempts:
            entry.job = fail(entry.job, JobFailure.defect, time())
            entry.result = JobResult(error=JobFailure.defect)
            entry.leased_until = 0
            entry.payload = None
            entry.expires_at = self._expiry()
            self._notify(entry.job.identifier)
        else:
            entry.attempt += 1
            entry.leased_until = now + self._policy.lease_seconds
            entry.expires_at = self._expiry() + self._policy.lease_seconds
        return JobClaim(
            entry.job, payload, entry.attempt, self._policy.renew_every
        )

    async def claim(
        self, *, timeout: float | None = Claiming.timeout_seconds
    ) -> JobClaim | None:
        """Take the next job, giving an expired attempt priority.

        :param timeout: Optional caller deadline in seconds.
        :type timeout: float | None
        :returns: The claimed job or ``None`` when the wait elapsed.
        :rtype: app.application.jobs.JobClaim | None
        """
        deadline: float | None = (
            None if timeout is None else monotonic() + timeout
        )
        while True:  # pylint: disable=while-used
            self._purge()
            now: float = monotonic()
            if (entry := self._recover(now) or self._take()) is not None:
                claimed: JobClaim | None = self._lease(entry, now)
                self._arrived.set()
                if claimed is not None:
                    return claimed
                continue
            self._arrived.clear()
            if deadline is not None and deadline <= now:
                return None
            due: float | None = min(
                (
                    entry.leased_until
                    for entry in self._entries.values()
                    if entry.leased_until > now
                ),
                default=deadline,
            )
            if deadline is not None and due is not None:
                due = min(deadline, due)
            try:
                await wait_for(
                    self._arrived.wait(),
                    None if due is None else due - now,
                )
            except AsyncTimeoutError:
                continue

    async def renew(self, identifier: str, attempt: int) -> bool:
        """Extend an active lease and keep its payload available.

        :param identifier: The job identity.
        :type identifier: str
        :param attempt: The claim's fencing token.
        :type attempt: int
        :returns: Whether the attempt still owns the job.
        :rtype: bool
        """
        self._purge()
        entry: _Entry | None = self._entries.get(identifier)
        if entry is None or not entry.owns(attempt):
            return False
        entry.leased_until = monotonic() + self._policy.lease_seconds
        entry.expires_at = self._expiry() + self._policy.lease_seconds
        return True

    async def read(
        self, identifier: str
    ) -> tuple[Job, JobResult | None] | None:
        """Look a job up by identity.

        :param identifier: What the caller was handed at acceptance.
        :type identifier: str
        :returns: The job and its result when finished, or ``None`` when
            no such job exists or it has expired.
        :rtype: tuple[app.domain.Job, app.application.jobs.JobResult
            | None] | None
        """
        self._purge()
        if (entry := self._entries.get(identifier)) is None:
            return None
        if not entry.job.terminal:
            return entry.job, None
        return entry.job, entry.result

    async def write(
        self,
        job: Job,
        result: JobResult | None = None,
        *,
        attempt: int | None = None,
    ) -> bool:
        """Record a job's new state, and its result when it has one.

        :param job: The moved job.
        :type job: app.domain.Job
        :param result: What it produced, when it produced anything.
        :type result: app.application.jobs.JobResult | None
        :param attempt: The claim's fencing token, omitted for cancellation.
        :type attempt: int | None
        :returns: Whether the transition was committed.
        :rtype: bool
        """
        self._purge()
        if (entry := self._entries.get(job.identifier)) is None:
            return False
        allowed: bool = (
            (
                not entry.attempt
                and entry.job.state is JobState.QUEUED
                and job.state is JobState.CANCELLED
            )
            if attempt is None
            else entry.owns(attempt)
        )
        if not allowed:
            return False
        entry.job = job
        if result is not None:
            entry.result = result
        if job.terminal:
            entry.payload = None
            entry.leased_until = 0
            entry.expires_at = self._expiry()
        self._notify(job.identifier)
        return True

    async def depth(self) -> int:
        """Report how many jobs are waiting.

        :returns: Length of the queue, ignoring work already claimed.
        :rtype: int
        """
        self._purge()
        return len(self._queue)


__all__: list[str] = ["InMemoryJobStore"]
