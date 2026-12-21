"""Both job stores, driven through the one capability they implement.

Every scenario runs twice: once in process memory, once against a real
Redis. The two are interchangeable by contract, and the only way to
keep them that way is to hold them to the same tests.

The Redis half is skipped when no server answers, so a checkout without
one still runs a green suite; CI provides the service. Database 15 by
convention, and flushed between tests: these write real keys, and they
should not meet anybody's data.

Everything else about jobs is covered in ``test_jobs.py``, with no
store at all.
"""

# pytest collects the test functions by name; nothing in the module
# calls them, which is what ``allow-global-unused-variables`` flags.
# pylint: disable=unused-variable

from asyncio import Event, create_task, run, sleep, wait_for
from collections.abc import Awaitable, Callable
from dataclasses import asdict, replace
from json import dumps
from os import environ
from threading import Event as ThreadEvent
from typing import Final, final

import pytest
from anyio import from_thread
from coredis import Redis
from coredis.exceptions import RedisError

from app.application.capabilities import JobStore
from app.application.jobs import (
    IdempotentRequest,
    JobClaim,
    JobPayload,
    JobResult,
    ProgressReporter,
)
from app.application.jobs.results import SegmentSchema
from app.application.policies import JobBackend, JobPolicy, SegmentOptions
from app.application.use_cases.process_job import process
from app.domain import (
    Admission,
    Job,
    JobStage,
    JobState,
    advance,
    cancel,
    queued,
    start,
    succeed,
)
from app.infrastructure.jobs import build_store
from app.infrastructure.jobs.redis_store import RedisJobStore, connect
from app.infrastructure.jobs.request_hash import request_hash
from tests.conftest import segment_body

URL: Final[str] = environ.get("REDIS_URL", "redis://localhost:6379/15")
RETENTION: Final[int] = 60
#: One accepted job, before anything claims it.
ONE_JOB: Final[int] = 1
#: Two, when a submission without a key is deliberately not deduplicated.
TWO_JOBS: Final[int] = 2
#: The front of the queue.
FIRST_IN_LINE: Final[int] = 0
FIRST_JOB: Final[str] = "first-job"
SECOND_JOB: Final[str] = "second-job"
DEPTH: Final[int] = 10
ACCEPTED_AT: Final[float] = 1000.0
STARTED_AT: Final[float] = 1001.0
FINISHED_AT: Final[float] = 1002.0
RECOVERY_LEASE: Final[float] = 0.2
RECOVERY_ATTEMPTS: Final[int] = 2
SYNC_TIMEOUT: Final[float] = 5.0
#: Memory first: it needs nothing, so a failure there is the store's
#: own and not the server's.
BACKENDS: Final[tuple[JobBackend, ...]] = (
    JobBackend.MEMORY,
    JobBackend.REDIS,
)
#: Applied to every scenario, so each one states both backends agree.
BOTH_BACKENDS = pytest.mark.parametrize(
    "backend", BACKENDS, ids=[backend.value for backend in BACKENDS]
)


#: One caller, since these scenarios are about keys and not identity.
SCOPE: Final[str] = "scope-a"
SEGMENTATION_HASH: Final[str] = (
    "a537578eed50b02f1d4a294345fcd11dc06d66a99d018cb07575afb4752886a7"
)
NEGATIVE_PROMPT: Final[str] = "face.eyes"


def _payload() -> JobPayload:
    """Build a payload worth round-tripping.

    Every field differs from its default, so a serialisation that drops
    one is visible rather than accidentally correct.

    :returns: The payload.
    :rtype: app.application.jobs.JobPayload
    """
    return JobPayload(
        image=b"\x89PNG\r\n\x1a\n binary and not text",
        prompt="dog. cat",
        backend="sam_dino",
        person_mode=True,
        options=SegmentOptions(
            minimum_confidence=0.25,
            dilation_percentage=7.0,
            padding_percentage=3.0,
            split_masks=True,
            crop=False,
        ),
        callback_url="https://example.com/hook",
    )


def _scenario(
    body: Callable[[JobStore], Awaitable[None]],
    backend: JobBackend,
    policy: JobPolicy | None = None,
) -> None:
    """Run one scenario against an empty store of the given backend.

    Everything happens in a single event loop: the Redis client binds
    its connection pool to the loop that first used it, so a test made
    of several ``run`` calls would talk to a closed one.

    :param body: What to do with the store.
    :type body: collections.abc.Callable[
        [app.application.capabilities.JobStore],
        collections.abc.Awaitable[None]]
    :param backend: Which implementation to hold to the scenario.
    :type backend: app.application.policies.JobBackend
    :param policy: Override the usual queue settings.
    :type policy: app.application.policies.JobPolicy | None
    """
    policy = policy or JobPolicy(
        url=URL,
        retention_seconds=RETENTION,
        max_queue_depth=DEPTH,
        backend=backend,
    )

    if backend is JobBackend.MEMORY:
        # Nothing to reach and nothing to clean up: the store is born
        # empty and dies with the call.
        run(body(build_store(policy)))
        return

    async def main() -> None:
        """Connect, run the body, and leave nothing behind."""
        client: Redis[bytes] = connect(policy)
        # coredis binds its pool to a scope rather than connecting
        # lazily, so everything below happens inside it.
        async with client:
            try:
                await client.ping()
            # Both mean the same thing here: no server to test against,
            # which is a skip and not a failure.
            except (RedisError, OSError) as error:
                pytest.skip(f"no Redis at {URL}: {type(error).__name__}")
            await client.flushdb()
            try:
                await body(RedisJobStore(client, policy))
            finally:
                await client.flushdb()

    run(main())


def _recovery_policy(backend: JobBackend) -> JobPolicy:
    return JobPolicy(
        url=URL,
        retention_seconds=RETENTION,
        max_queue_depth=DEPTH,
        backend=backend,
        lease_seconds=RECOVERY_LEASE,
        max_attempts=RECOVERY_ATTEMPTS,
    )


def _simulated_segment(
    payload: JobPayload, report: ProgressReporter
) -> JobResult:
    report(JobStage.DETECTING)
    report(JobStage.REFINING)
    report(JobStage.ENCODING)
    return JobResult(body=segment_body(payload.prompt))


@final
class _Notifications:
    """Collect the terminal snapshots sent by the worker."""

    def __init__(self) -> None:
        self.sent: list[tuple[Job, JobResult | None, str]] = []

    async def notify(
        self, job: Job, result: JobResult | None, callback_url: str
    ) -> None:
        """Record the delivered outcome.

        :param job: Terminal snapshot.
        :type job: app.domain.Job
        :param result: Stored outcome.
        :type result: app.application.jobs.JobResult | None
        :param callback_url: Address supplied with the job.
        :type callback_url: str
        """
        self.sent.append((job, result, callback_url))


def test_a_replacement_redis_worker_fences_a_paused_worker() -> None:
    """Only the replacement may publish after the first worker's lease."""
    policy: JobPolicy = _recovery_policy(JobBackend.REDIS)

    async def scenario(store: JobStore) -> None:
        """Let one inference finish after the replacement has committed."""
        started: Event = Event()
        release: ThreadEvent = ThreadEvent()
        notifications: _Notifications = _Notifications()

        def paused(payload: JobPayload, report: ProgressReporter) -> JobResult:
            """Simulate a worker paused after the first milestone."""
            report(JobStage.DETECTING)
            from_thread.run_sync(started.set)
            assert release.wait(SYNC_TIMEOUT)
            return JobResult(body=segment_body(payload.prompt + " stale"))

        payload: JobPayload = _payload()
        job: Job = queued(FIRST_JOB, ACCEPTED_AT)
        await store.enqueue(job, payload)
        first = await store.claim()
        assert first is not None
        assert not await store.write(cancel(job, STARTED_AT))
        stalled = replace(first, renew_every=SYNC_TIMEOUT)

        async def replace_worker(replacement: JobStore) -> None:
            """Complete recovery before the first worker returns."""
            await wait_for(started.wait(), SYNC_TIMEOUT)
            next_attempt = await replacement.claim()
            assert next_attempt is not None
            assert next_attempt.attempt > first.attempt
            assert next_attempt.job.progress is not None
            assert next_attempt.job.progress.stage is JobStage.DETECTING
            await process(
                replacement, _simulated_segment, next_attempt, notifications
            )

        async with connect(policy) as client:
            worker = create_task(
                process(store, paused, stalled, notifications)
            )
            try:
                await replace_worker(RedisJobStore(client, policy))
            finally:
                release.set()
                await worker
        found = await store.read(FIRST_JOB)
        assert found is not None
        assert found[1] == JobResult(body=segment_body(payload.prompt))
        assert notifications.sent == [(*found, payload.callback_url)]

    _scenario(scenario, JobBackend.REDIS, policy)


@BOTH_BACKENDS
def test_a_live_worker_renews_its_lease(backend: JobBackend) -> None:
    """Inference can take several lease intervals and still finish."""

    async def scenario(store: JobStore) -> None:
        """Block inference for several lease periods."""

        def slow(payload: JobPayload, report: ProgressReporter) -> JobResult:
            """Run the fixture after the initial lease would have expired."""
            from_thread.run(sleep, RECOVERY_LEASE * 2.5)
            return _simulated_segment(payload, report)

        await store.enqueue(queued(FIRST_JOB, ACCEPTED_AT), _payload())
        claim = await store.claim()
        assert claim is not None
        await process(store, slow, claim)
        found = await store.read(FIRST_JOB)
        assert found is not None
        assert found[0].state is JobState.SUCCEEDED

    _scenario(scenario, backend, _recovery_policy(backend))


@BOTH_BACKENDS
def test_expired_attempt_cannot_change_progress_or_complete(
    backend: JobBackend,
) -> None:
    """Resume with the initial payload and the already-published progress."""

    async def scenario(store: JobStore) -> None:
        """Leave one worker's attempt behind and run with the next one."""
        job: Job = queued(FIRST_JOB, ACCEPTED_AT)
        payload: JobPayload = _payload()
        await store.enqueue(job, payload)
        first = await store.claim()
        assert first is not None
        running = advance(
            start(first.job, STARTED_AT), JobStage.DETECTING, STARTED_AT
        )
        assert await store.write(running, attempt=first.attempt)

        await sleep(RECOVERY_LEASE * 1.5)
        late = advance(running, JobStage.REFINING, FINISHED_AT)
        assert not await store.renew(FIRST_JOB, first.attempt)
        assert not await store.write(late, attempt=first.attempt)
        second = await store.claim()
        assert second is not None
        assert second.job == running
        assert second.payload == payload
        assert second.attempt > first.attempt
        assert not await store.write(
            succeed(late, FINISHED_AT),
            JobResult(body=segment_body("late result")),
            attempt=first.attempt,
        )
        await process(store, _simulated_segment, second)

        found = await store.read(FIRST_JOB)
        assert found is not None
        finished, result = found
        assert finished.state is JobState.SUCCEEDED
        assert finished.milestones[:2] == running.milestones
        assert result == JobResult(body=segment_body(payload.prompt))

    _scenario(scenario, backend, _recovery_policy(backend))


@BOTH_BACKENDS
def test_expiration_after_last_attempt_publishes_one_terminal_failure(
    backend: JobBackend,
) -> None:
    """The recovery cycle terminates repeated losses and returns a failure."""

    async def scenario(store: JobStore) -> None:
        """Expire every attempt, including an attempt lost before startup."""
        await store.enqueue(queued(FIRST_JOB, ACCEPTED_AT), _payload())
        for _ in range(RECOVERY_ATTEMPTS):
            attempt = await store.claim()
            assert attempt is not None
            assert not attempt.job.terminal
            await sleep(RECOVERY_LEASE * 1.5)

        failure = await store.claim()
        assert failure is not None
        assert failure.job.state is JobState.FAILED
        found = await store.read(FIRST_JOB)
        assert found == (failure.job, JobResult(error="internal"))
        notifications: _Notifications = _Notifications()
        await process(store, _simulated_segment, failure, notifications)
        assert found is not None
        assert notifications.sent == [
            (*found, failure.payload.callback_url),
        ]

        await store.enqueue(queued(SECOND_JOB, ACCEPTED_AT), _payload())
        fresh = await store.claim()
        assert fresh is not None
        assert fresh.job.identifier == SECOND_JOB

    _scenario(scenario, backend, _recovery_policy(backend))


def test_redis_claims_an_existing_queue_entry_without_lease_metadata() -> None:
    """The previous Redis queue and job documents still get processed."""
    policy: JobPolicy = _recovery_policy(JobBackend.REDIS)

    async def scenario(store: JobStore) -> None:
        """Insert the Redis documents emitted before leases existed."""
        job: Job = queued(FIRST_JOB, ACCEPTED_AT)
        payload: JobPayload = _payload()
        async with connect(policy) as client:
            await client.set(
                f"job:{FIRST_JOB}",
                dumps({
                    "identifier": FIRST_JOB,
                    "state": "queued",
                    "created_at": ACCEPTED_AT,
                    "updated_at": ACCEPTED_AT,
                    "error": None,
                }),
                ex=RETENTION,
            )
            await client.set(
                f"job:payload:{FIRST_JOB}",
                dumps({
                    "prompt": payload.prompt,
                    "backend": payload.backend,
                    "person_mode": payload.person_mode,
                    "options": asdict(payload.options),
                    "callback_url": payload.callback_url,
                    "obsolete_field": True,
                }),
                ex=RETENTION,
            )
            await client.set(
                f"job:image:{FIRST_JOB}", payload.image, ex=RETENTION
            )
            await client.rpush("jobs:queue", [FIRST_JOB])
        claimed = await store.claim()
        assert claimed is not None
        assert (claimed.job, claimed.payload) == (job, payload)
        await process(store, _simulated_segment, claimed)
        found = await store.read(FIRST_JOB)
        assert found is not None
        assert found[0].state is JobState.SUCCEEDED

    _scenario(scenario, JobBackend.REDIS, policy)


def test_redis_watcher_wakes_on_a_committed_update() -> None:
    """One write wakes both watchers and makes the new state readable."""

    async def scenario(store: JobStore) -> None:
        """Subscribe before changing an admitted job."""
        assert isinstance(store, RedisJobStore)
        job: Job = queued(FIRST_JOB, ACCEPTED_AT)
        running: Job = start(job, STARTED_AT)
        await store.enqueue(job, _payload())
        claimed = await store.claim()
        assert claimed is not None
        async with (
            store.watch(FIRST_JOB) as first,
            store.watch(FIRST_JOB) as second,
        ):
            assert await store.write(running, attempt=claimed.attempt)
            await wait_for(first(), timeout=0.5)
            await wait_for(second(), timeout=0.5)
            snapshot: tuple[Job, JobResult | None] | None = await store.read(
                FIRST_JOB
            )
            assert snapshot == (running, None)

    _scenario(scenario, JobBackend.REDIS)


@BOTH_BACKENDS
def test_a_payload_survives_the_round_trip(backend: JobBackend) -> None:
    """What the worker claims is what the caller submitted."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        sent: JobPayload = replace(_payload(), negative_prompt=NEGATIVE_PROMPT)
        await store.enqueue(queued("round-trip", ACCEPTED_AT), sent)
        assert await store.depth() == ONE_JOB

        claimed: JobClaim | None = await store.claim()
        assert claimed is not None
        received: JobPayload = claimed.payload
        assert received == sent
        # Claiming is what removes it from the queue.
        assert not await store.depth()

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_the_result_appears_only_once_the_job_is_terminal(
    backend: JobBackend,
) -> None:
    """A poll mid-run reports progress, never a half-written answer."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        job: Job = queued("staged", ACCEPTED_AT)
        await store.enqueue(job, _payload())
        claimed = await store.claim()
        assert claimed is not None

        running: Job = advance(
            start(job, STARTED_AT), JobStage.DETECTING, STARTED_AT
        )
        assert await store.write(running, attempt=claimed.attempt)
        midway: tuple[Job, JobResult | None] | None = await store.read(
            "staged"
        )
        assert midway is not None
        assert midway[0].state is JobState.RUNNING
        assert midway[0].milestones == running.milestones
        assert midway[0].progress == running.progress
        assert midway[1] is None

        body: SegmentSchema = segment_body()
        assert await store.write(
            succeed(running, FINISHED_AT),
            JobResult(body=body),
            attempt=claimed.attempt,
        )
        finished: tuple[Job, JobResult | None] | None = await store.read(
            "staged"
        )
        assert finished is not None
        assert finished[0].state is JobState.SUCCEEDED
        assert finished[1] is not None
        assert finished[1].body == body

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_an_unknown_job_is_absent_rather_than_empty(
    backend: JobBackend,
) -> None:
    """A caller asking for a job that expired gets nothing back."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        assert await store.read("never-existed") is None

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_a_cancelled_job_is_never_handed_to_a_worker(
    backend: JobBackend,
) -> None:
    """Cancelling rewrites the state; the queue entry outlives it."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        job: Job = queued("withdrawn", ACCEPTED_AT)
        await store.enqueue(job, _payload())
        assert await store.write(cancel(job, STARTED_AT))

        assert await store.claim() is None

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_a_finished_job_stops_holding_its_image(backend: JobBackend) -> None:
    """The bulk of a job is dropped as soon as it is of no use."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        job: Job = queued("bulky", ACCEPTED_AT)
        await store.enqueue(job, _payload())
        claimed = await store.claim()
        assert claimed is not None
        running: Job = start(job, STARTED_AT)
        assert await store.write(running, attempt=claimed.attempt)
        assert await store.write(
            succeed(running, FINISHED_AT),
            JobResult(body=segment_body()),
            attempt=claimed.attempt,
        )

        # The job itself is still readable; only the payload is gone.
        assert await store.read("bulky") is not None
        assert await store.claim() is None

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_the_queue_ceiling_is_enforced_where_it_is_atomic(
    backend: JobBackend,
) -> None:
    """Admission refuses past the depth, and says where a caller lands.

    Reading the depth and pushing afterwards would let two callers
    racing at the ceiling both through, so the store decides. The
    position it answers is what the caller is told to expect.
    """

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        accepted: list[Admission] = [
            await store.enqueue(
                queued(f"job-{index}", ACCEPTED_AT), _payload()
            )
            for index in range(DEPTH + 2)
        ]

        # One place in line per accepted job, counted from the front.
        assert [one.position for one in accepted[:DEPTH]] == list(range(DEPTH))
        # Everything past the ceiling is refused rather than queued.
        assert [one.queued for one in accepted[DEPTH:]] == [False, False]
        assert await store.depth() == DEPTH

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_a_refused_job_leaves_nothing_behind(backend: JobBackend) -> None:
    """A job the queue had no room for is not readable either."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        for index in range(DEPTH):
            await store.enqueue(
                queued(f"filler-{index}", ACCEPTED_AT), _payload()
            )

        turned_away: Admission = await store.enqueue(
            queued("turned-away", ACCEPTED_AT), _payload()
        )

        assert not turned_away.queued
        assert await store.read("turned-away") is None

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_an_identical_submission_replays_the_first_job(
    backend: JobBackend,
) -> None:
    """The same key and the same request queue one job, not two."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        payload: JobPayload = _payload()
        claim = IdempotentRequest(
            key="retry-key",
            request_hash=request_hash(payload),
            scope=SCOPE,
        )

        first: Admission = await store.enqueue(
            queued(FIRST_JOB, ACCEPTED_AT), payload, idempotency=claim
        )
        second: Admission = await store.enqueue(
            queued(SECOND_JOB, ACCEPTED_AT), payload, idempotency=claim
        )

        assert first.position == FIRST_IN_LINE
        # The second is answered with the first job, and nothing else
        # was queued: a retried POST must not double the work.
        assert second.replayed == FIRST_JOB
        assert not second.queued
        assert await store.depth() == ONE_JOB
        assert await store.read(SECOND_JOB) is None

    _scenario(scenario, backend)


def test_segmentation_preserves_the_previous_request_fingerprint() -> None:
    """Identical segmentation requests still replay existing submissions."""
    assert request_hash(_payload()) == SEGMENTATION_HASH


def test_negative_prompt_changes_the_request_fingerprint() -> None:
    """A request to exclude categories gets its own idempotency identity."""
    payload: JobPayload = replace(_payload(), negative_prompt=NEGATIVE_PROMPT)
    assert request_hash(payload) != SEGMENTATION_HASH


@BOTH_BACKENDS
def test_a_spent_key_on_a_different_request_conflicts(
    backend: JobBackend,
) -> None:
    """Reusing a key for other work is refused, not guessed at."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        first: JobPayload = _payload()
        other: JobPayload = replace(first, prompt="something else entirely")

        await store.enqueue(
            queued(FIRST_JOB, ACCEPTED_AT),
            first,
            idempotency=IdempotentRequest(
                key="shared-key",
                request_hash=request_hash(first),
                scope=SCOPE,
            ),
        )
        clash: Admission = await store.enqueue(
            queued("other-job", ACCEPTED_AT),
            other,
            idempotency=IdempotentRequest(
                key="shared-key",
                request_hash=request_hash(other),
                scope=SCOPE,
            ),
        )

        # Whichever of the two the server picked would be wrong for the
        # other one, so it picks neither.
        assert clash.conflicted
        assert not clash.queued
        assert clash.replayed is None
        assert await store.depth() == ONE_JOB

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_one_callers_key_cannot_answer_another_submission(
    backend: JobBackend,
) -> None:
    """A key is a string the caller picks, not a name they own.

    Two callers picking the same one is not a retry, and handing the
    second the first's job would hand them someone else's work.

    :param backend: Store implementation under test.
    :type backend: tests.conftest.JobBackend
    """

    async def scenario(store: JobStore) -> None:
        """Race one key across two callers.

        :param store: Store under test.
        :type store: app.application.jobs.JobStore
        """
        payload: JobPayload = _payload()

        mine: Admission = await store.enqueue(
            queued(FIRST_JOB, ACCEPTED_AT),
            payload,
            idempotency=IdempotentRequest(
                key="shared-key",
                request_hash=request_hash(payload),
                scope="caller-a",
            ),
        )
        theirs: Admission = await store.enqueue(
            queued("other-job", ACCEPTED_AT),
            payload,
            idempotency=IdempotentRequest(
                key="shared-key",
                request_hash=request_hash(payload),
                scope="caller-b",
            ),
        )

        # Queued, not replayed: the other caller's ledger entry is not
        # theirs to be answered from.
        assert mine.queued
        assert theirs.queued
        assert theirs.replayed is None
        assert await store.depth() == TWO_JOBS

    _scenario(scenario, backend)


@BOTH_BACKENDS
def test_a_submission_without_a_key_is_never_deduplicated(
    backend: JobBackend,
) -> None:
    """Idempotency is opt-in; two plain POSTs are two jobs."""

    async def scenario(store: JobStore) -> None:
        """Drive the store.

        :param store: The store under test.
        :type store: app.application.capabilities.JobStore
        """
        payload: JobPayload = _payload()

        await store.enqueue(queued("plain-one", ACCEPTED_AT), payload)
        await store.enqueue(queued("plain-two", ACCEPTED_AT), payload)

        assert await store.depth() == TWO_JOBS
        assert await store.read("plain-two") is not None

    _scenario(scenario, backend)
