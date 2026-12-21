"""Exercise startup warmup and the eager fallback without a GPU."""

# Pytest discovers these tests without an explicit reference.
# pylint: disable=unused-variable

from typing import cast
from unittest.mock import Mock

import pytest
from torch import device
from transformers import PreTrainedModel

from app.application.policies import CompilationMode
from app.infrastructure.inference import compiler
from app.infrastructure.inference.constants import CompilationDefaults


def test_dynamic_compilation_warms_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm the compiled forward and restore eager after a later failure."""
    eager_result = "eager result"
    compiled_result = "compiled result"
    eager = Mock(return_value=eager_result)
    model = Mock(forward=eager)
    compiled = Mock(side_effect=[compiled_result, RuntimeError("fixture")])
    compile_model = Mock(return_value=compiled)
    monkeypatch.setattr(compiler, "get_device", lambda: device("cuda"))
    monkeypatch.setattr(compiler, "torch_compile", compile_model)

    def warmup() -> None:
        """Invoke the installed compiled forward."""
        assert model.forward() == compiled_result

    compiler.compile_and_warm(
        cast(PreTrainedModel, model),
        CompilationMode.DYNAMIC,
        warmup,
        "fixture",
    )
    compile_model.assert_called_once_with(eager, dynamic=True)
    assert model.forward() == eager_result
    assert model.forward is eager
    assert model.forward() == eager_result


def test_failed_warmup_restores_eager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A compiler error during startup leaves the loaded model usable."""
    eager = Mock()
    model = Mock(forward=eager)
    compiled = Mock(side_effect=RuntimeError("fixture"))
    compile_model = Mock(return_value=compiled)
    monkeypatch.setattr(compiler, "get_device", lambda: device("cuda"))
    monkeypatch.setattr(compiler, "torch_compile", compile_model)

    def warmup() -> None:
        """Call the forward after the compiler installs it."""
        model.forward()

    compiler.compile_and_warm(
        cast(PreTrainedModel, model),
        CompilationMode.AUTO,
        warmup,
        "fixture",
    )
    compile_model.assert_called_once_with(eager, dynamic=None)
    assert model.forward is eager


@pytest.mark.parametrize(
    ("mode", "device_name"),
    [(CompilationMode.EAGER, "cuda"), (CompilationMode.AUTO, "cpu")],
)
def test_eager_or_host_mode_avoids_compiler_and_warmup(
    monkeypatch: pytest.MonkeyPatch, mode: CompilationMode, device_name: str
) -> None:
    """Preserve eager startup on host devices or when explicitly disabled."""
    compile_model = Mock()
    warmup = Mock()
    monkeypatch.setattr(compiler, "torch_compile", compile_model)
    monkeypatch.setattr(compiler, "get_device", lambda: device(device_name))
    compiler.compile_and_warm(
        cast(PreTrainedModel, Mock()), mode, warmup, "fixture"
    )
    compile_model.assert_not_called()
    warmup.assert_not_called()


def test_warmup_covers_varying_inputs() -> None:
    """Exercise the detector and refiner through their public adapters."""
    detector = Mock()
    refiner = Mock()
    compiler.warm_detector(detector)
    compiler.warm_refiner(refiner)
    assert (
        tuple(
            (call.args[0].height, call.args[0].width, call.args[1].text)
            for call in detector.detect.call_args_list
        )
        == CompilationDefaults.detector_inputs
    )
    assert (
        tuple(len(call.args[1]) for call in refiner.refine.call_args_list)
        == CompilationDefaults.refiner_counts
    )
