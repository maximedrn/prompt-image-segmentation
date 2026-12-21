"""Prepare compiled model forwards on representative inputs at startup."""

from collections.abc import Callable
from functools import wraps
from logging import Logger, getLogger
from typing import Protocol, cast

from numpy import uint8, zeros
from torch import OutOfMemoryError, compile as torch_compile
from transformers import PreTrainedModel

from app.application.capabilities import MaskRefiner, ObjectDetector
from app.application.policies import CompilationMode
from app.domain import PixelBox, Prompt, SourceImage
from app.infrastructure.inference.constants import (
    CompilationDefaults,
    DeviceType,
)
from app.infrastructure.inference.device import get_device

_logger: Logger = getLogger(__name__)


class _Forward(Protocol):
    """The model forward accepts adapter inputs and returns model outputs."""

    def __call__(self, *args: object, **kwargs: object) -> object: ...


def warm_detector(detector: ObjectDetector) -> None:
    """Exercise the detector with varied image sizes and prompt lengths.

    :param detector: The detector bound to the compiled forward.
    :type detector: app.application.capabilities.ObjectDetector
    """
    for height, width, prompt in CompilationDefaults.detector_inputs:
        source = SourceImage(pixels=zeros((height, width, 3), dtype=uint8))
        detector.detect(source, Prompt.parse(prompt))


def warm_refiner(refiner: MaskRefiner) -> None:
    """Exercise the refiner with several box counts, including one box.

    :param refiner: The refiner bound to the compiled forward.
    :type refiner: app.application.capabilities.MaskRefiner
    """
    height, width = CompilationDefaults.refiner_size
    source = SourceImage(pixels=zeros((height, width, 3), dtype=uint8))
    boxes = tuple(PixelBox(*box) for box in CompilationDefaults.refiner_boxes)
    for count in CompilationDefaults.refiner_counts:
        refiner.refine(source, boxes[:count])


def compile_and_warm(
    model: PreTrainedModel,
    mode: CompilationMode,
    warmup: Callable[[], None],
    name: str,
) -> None:
    """Compile an accelerator forward and warm it before accepting jobs.

    :param model: Device-placed model in evaluation mode.
    :type model: transformers.PreTrainedModel
    :param mode: Compilation and dynamic shape policy.
    :type mode: app.application.policies.CompilationMode
    :param warmup: Calls through the normal inference adapter.
    :type warmup: collections.abc.Callable[[], None]
    :param name: Model name for startup and fallback logs.
    :type name: str
    """
    if mode is CompilationMode.EAGER:
        return
    if get_device().type != DeviceType.CUDA:
        _logger.info(CompilationDefaults.unsupported, name, get_device().type)
        return

    eager: _Forward = cast(_Forward, model.forward)
    _logger.info(CompilationDefaults.warming, name, mode)
    try:
        compiled = torch_compile(
            eager, dynamic=True if mode is CompilationMode.DYNAMIC else None
        )
    except Exception:  # pylint: disable=broad-except
        _logger.exception(CompilationDefaults.fallback, name)
        return

    model.forward = compiled
    try:
        warmup()
    except Exception:  # pylint: disable=broad-except
        model.forward = eager
        _logger.exception(CompilationDefaults.fallback, name)
        return
    _logger.info(CompilationDefaults.warmed, name)

    model.forward = _recovering_forward(model, eager, compiled, name)


def _recovering_forward(
    model: PreTrainedModel,
    eager: _Forward,
    compiled: _Forward,
    name: str,
) -> _Forward:
    """Restore the eager forward if a later compilation fails."""

    @wraps(eager)
    def forward(*args: object, **kwargs: object) -> object:
        """Fall back to the original forward if a later compile fails."""
        try:
            return compiled(*args, **kwargs)
        except OutOfMemoryError:
            raise
        except Exception:  # pylint: disable=broad-except
            model.forward = eager
            _logger.exception(CompilationDefaults.fallback, name)
            return eager(*args, **kwargs)

    return forward


__all__: list[str] = ["compile_and_warm", "warm_detector", "warm_refiner"]
