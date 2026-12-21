"""How device work is entered: serialised, half precision, OOM-typed."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from logging import Logger, getLogger
from threading import Lock
from time import monotonic
from typing import Final, final

from anyio import sleep, to_thread
from torch import OutOfMemoryError, inference_mode
from torch.cuda import empty_cache, is_available as cuda_is_available
from transformers import PreTrainedModel

from app.domain import DeviceExhausted, ModelUnavailable
from app.infrastructure.inference.constants import CudaAllocator, InferenceText
from app.infrastructure.inference.device import autocast_context, get_device


def fetching[ArtefactT](
    model: str, build: Callable[[], ArtefactT]
) -> ArtefactT:
    """Build one model artefact, normalising every fault into one failure.

    :param model: Repository identifier, for the failure detail.
    :type model: str
    :param build: Zero-argument builder, usually a bound
        ``from_pretrained`` closed over its arguments.
    :type build: collections.abc.Callable[[], ArtefactT]
    :returns: Whatever the builder produced.
    :rtype: ArtefactT
    :raises app.domain.errors.ModelUnavailable: On any fetch or build
        fault - network, disk or checkpoint - because they all mean
        the same thing here: this capability cannot serve.
    """
    try:
        return build()
    except Exception as error:
        raise ModelUnavailable(model=model, detail=str(error)) from error


def place[ModelT: PreTrainedModel](model: ModelT) -> ModelT:
    """Move a freshly built model onto the device, in inference mode.

    The ignores cover a ``transformers`` stub artefact: ``to()`` and
    ``eval()`` are wrapped by decorators that mypy resolves as unbound
    functions, so it reads the device argument as ``self``.

    :param model: A freshly built model, still on the host.
    :type model: ModelT
    :returns: The same model, device-placed and frozen for inference.
    :rtype: ModelT
    """
    placed: ModelT = model.to(get_device())  # type: ignore[arg-type]
    # torch's evaluation-mode switch, which disables dropout and freezes
    # batch-norm statistics. Unrelated to the Python builtin of the same
    # name: it evaluates no code.
    placed.eval()  # type: ignore[no-untyped-call]
    return placed


@final
@dataclass(slots=True)
class _DeviceActivity:
    """One device lock and the end time of its most recent operation."""

    lock: Lock = field(default_factory=Lock)
    last_used: float | None = None


# The process-wide lock also protects idle cache release from active work.
_ACTIVITY: Final[_DeviceActivity] = _DeviceActivity()
_logger: Logger = getLogger(__name__)


@contextmanager
def exclusive_device(operation: str) -> Generator[None]:
    """Run a block as the only device user, in half precision.

    :param operation: Short name of the work, used in the failure detail.
    :type operation: str
    :returns: A context manager yielding once.
    :rtype: collections.abc.Generator[None]
    :raises app.domain.errors.DeviceExhausted: If the accelerator runs
        out of memory. The allocator cache is released first, otherwise
        it stays fragmented and every later request fails too.
    """
    with _ACTIVITY.lock, inference_mode(), autocast_context():
        try:
            yield
        except OutOfMemoryError as error:
            if cuda_is_available():
                empty_cache()
            raise DeviceExhausted(
                detail=InferenceText.exhausted.format(
                    operation=operation, error=error
                )
            ) from error
        finally:
            _ACTIVITY.last_used = monotonic()


def release_idle_device_cache() -> bool:
    """Release unused CUDA or ROCm allocations after the device is idle.

    :returns: Whether the allocator cache was released.
    :rtype: bool
    """
    if not _ACTIVITY.lock.acquire(blocking=False):
        return False
    try:
        return _release_cache_if_due()
    finally:
        _ACTIVITY.lock.release()


def _release_cache_if_due() -> bool:
    """Check the idle deadline and release the cache with the lock held."""
    if (
        _ACTIVITY.last_used is None
        or monotonic() - _ACTIVITY.last_used < CudaAllocator.idle_seconds
        or not cuda_is_available()
    ):
        return False
    try:
        empty_cache()
    except RuntimeError as error:
        _logger.warning(CudaAllocator.release_failed, error)
        return False
    _ACTIVITY.last_used = None
    return True


async def maintain_idle_device_cache() -> None:
    """Check for idle device memory until the service shuts down."""
    if not cuda_is_available():
        return
    while True:  # pylint: disable=while-used
        await sleep(CudaAllocator.check_seconds)
        await to_thread.run_sync(release_idle_device_cache)


__all__: list[str] = [
    "exclusive_device",
    "fetching",
    "maintain_idle_device_cache",
    "place",
    "release_idle_device_cache",
]
