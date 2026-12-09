"""Run one queued job, whatever its outcome.

The consumer side of the queue. It owns the state machine's moves and
nothing else: what to segment came from the payload, how to segment is
the wired application's business, and where to write is the store's.

Inference is synchronous and holds the device lock for its whole
duration, so it runs in a worker thread. The loop itself stays on the
event loop, which is what lets a shutdown interrupt it between jobs.
"""

from collections.abc import Callable
from logging import Logger, getLogger
from time import time
from typing import Final

from anyio import create_task_group, from_thread, sleep, to_thread

from app.application.capabilities import JobNotifier, JobStore
from app.application.jobs import (
    JobClaim,
    JobFailure,
    JobPayload,
    JobResult,
    ProgressReporter,
    WorkerLog,
)
from app.domain import (
    Job,
    JobStage,
    JobState,
    JobStoreUnavailable,
    advance,
    fail,
    start,
    succeed,
)

_logger: Final[Logger] = getLogger(__name__)

type Segmenter = Callable[[JobPayload, ProgressReporter], JobResult]
"""Turns one payload into the answer it deserves, failures included."""


async def _announce(
    notifier: JobNotifier | None,
    job: Job,
    result: JobResult | None,
    callback_url: str | None,
) -> None:
    """Push a terminal state, if the caller asked to be pushed to.

    A delivery that fails must not fail the job it announces: the
    answer is already stored, and polling still reaches it.

    :param notifier: Who delivers, when deliveries are configured.
    :type notifier: app.application.capabilities.JobNotifier | None
    :param job: The finished job.
    :type job: app.domain.Job
    :param result: What it produced, if anything.
    :type result: app.application.jobs.JobResult | None
    :param callback_url: Where the caller asked to be told.
    :type callback_url: str | None
    """
    if notifier is None or callback_url is None:
        return
    try:
        await notifier.notify(job, result, callback_url)
    except Exception:  # pylint: disable=broad-except
        _logger.exception(WorkerLog.webhook_failed, job.identifier)


async def _keep_lease(store: JobStore, claim: JobClaim) -> None:
    identifier: str = claim.job.identifier
    while True:  # pylint: disable=while-used
        await sleep(claim.renew_every)
        try:
            renewed: bool = await store.renew(identifier, claim.attempt)
        except JobStoreUnavailable:
            _logger.warning(WorkerLog.renew_failed, identifier)
            continue
        if not renewed:
            return


def _infer(
    segmenter: Segmenter, payload: JobPayload, report: ProgressReporter
) -> JobResult | Exception:
    try:
        return segmenter(payload, report)
    except Exception as error:  # pylint: disable=broad-except
        return error


async def _leased_inference(
    store: JobStore,
    claim: JobClaim,
    segmenter: Segmenter,
    report: ProgressReporter,
) -> JobResult | Exception:
    outcome: JobResult | Exception | None = None
    async with create_task_group() as tasks:
        tasks.start_soon(_keep_lease, store, claim)
        outcome = await to_thread.run_sync(
            _infer, segmenter, claim.payload, report
        )
        tasks.cancel_scope.cancel()
    assert outcome is not None
    return outcome


def _finished(
    running: Job, outcome: JobResult | Exception
) -> tuple[Job, JobResult]:
    if isinstance(outcome, Exception):
        _logger.error(
            WorkerLog.job_raised, running.identifier, exc_info=outcome
        )
        result = JobResult(error=JobFailure.defect)
    else:
        result = outcome
    at: float = time()
    if result.error is not None:
        return fail(running, result.error, at), result
    return succeed(running, at), result


async def process(
    store: JobStore,
    segmenter: Segmenter,
    claim: JobClaim,
    notifier: JobNotifier | None = None,
) -> None:
    """Run one claimed job to a terminal state.

    :param store: Where the job's state lives.
    :type store: app.application.capabilities.JobStore
    :param segmenter: Runs the pipeline for one payload.
    :type segmenter: Segmenter
    :param claim: The job, its input and the attempt allowed to publish.
    :type claim: app.application.jobs.JobClaim
    :param notifier: Who pushes the outcome, when one is configured.
    :type notifier: app.application.capabilities.JobNotifier | None
    """
    job: Job = claim.job
    payload: JobPayload = claim.payload
    if job.terminal:
        # Recovery has already committed this terminal state and only
        # its winning caller gets a claim to announce.
        await _announce(
            notifier, job, JobResult(error=job.error), payload.callback_url
        )
        return
    running: Job = start(job, time()) if job.state is JobState.QUEUED else job
    if not await store.write(running, attempt=claim.attempt):
        return

    async def publish(stage: JobStage) -> None:
        """Persist a milestone on the store's event loop.

        :param stage: Stage reached by inference.
        :type stage: app.domain.JobStage
        """
        nonlocal running
        if (advanced := advance(running, stage, time())) is running:
            return
        running = advanced
        try:
            await store.write(running, attempt=claim.attempt)
        except JobStoreUnavailable:
            _logger.warning(WorkerLog.progress_failed, job.identifier)

    def report(stage: JobStage) -> None:
        """Transfer a synchronous milestone to the event loop.

        :param stage: Stage reached by inference.
        :type stage: app.domain.JobStage
        """
        from_thread.run(publish, stage)

    outcome: JobResult | Exception = await _leased_inference(
        store, claim, segmenter, report
    )
    finished, result = _finished(running, outcome)
    if await store.write(finished, result, attempt=claim.attempt):
        await _announce(notifier, finished, result, payload.callback_url)
    if isinstance(outcome, Exception):
        raise outcome


async def consume(
    store: JobStore,
    segmenter: Segmenter,
    running: Callable[[], bool],
    notifier: JobNotifier | None = None,
) -> None:
    """Claim and run jobs until asked to stop.

    A failure to run one job must not end the loop: the next caller is
    entitled to its turn, so the fault is logged and the job is already
    terminal by then.

    :param store: Queue to consume.
    :type store: app.application.capabilities.JobStore
    :param segmenter: Runs the pipeline for one payload.
    :type segmenter: Segmenter
    :param running: Answers whether the worker should keep going.
    :type running: collections.abc.Callable[[], bool]
    :param notifier: Who pushes outcomes, when one is configured.
    :type notifier: app.application.capabilities.JobNotifier | None
    """
    # Deliberate: a plain loop, because the queue has no end condition
    # of its own; the flag is what a shutdown flips.
    while running():  # pylint: disable=while-used
        try:
            claimed: JobClaim | None = await store.claim()
        except JobStoreUnavailable:
            _logger.warning(WorkerLog.claim_failed)
            await sleep(WorkerLog.claim_retry_seconds)
            continue
        if claimed is None:
            continue
        try:
            await process(store, segmenter, claimed, notifier)
        # The worker outlives any single job; the alternative is a queue
        # that stops moving because one payload was pathological.
        except Exception:  # pylint: disable=broad-except
            _logger.exception(WorkerLog.job_defect, claimed.job.identifier)


__all__: list[str] = ["Segmenter", "consume", "process"]
