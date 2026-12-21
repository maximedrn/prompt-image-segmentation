"""Memory-management regressions without real model weights or a GPU."""

# Pytest discovers the test functions without explicit references.
# pylint: disable=unused-variable

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
from torch import Tensor
from transformers import Sam2Model, Sam2Processor

from app.application.policies import FacePolicy
from app.domain import ModelUnavailable, PixelBox, SourceImage
from app.infrastructure.inference import execution, person_screening
from app.infrastructure.inference.constants import Checkpoints, TensorKey
from app.infrastructure.inference.sam2 import Sam2MaskRefiner


def test_face_classifiers_load_only_when_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep weights off the device until a face needs classification."""
    detector = Mock()
    detector.detect.return_value = (0, None)
    factory = Mock()
    factory.create.return_value = detector
    monkeypatch.setattr(person_screening, "FaceDetectorYN", factory)

    unavailable = ModelUnavailable(
        model=Checkpoints.age_estimator.repository, detail="fixture"
    )
    fetch = Mock(
        side_effect=[
            "fixture.onnx",
            unavailable,
            Mock(),
            Mock(),
            Mock(),
            Mock(),
        ]
    )
    monkeypatch.setattr(person_screening, "fetching", fetch)
    monkeypatch.setattr(person_screening, "place", lambda model: model)
    winning = Mock(side_effect=["20-29", "male portrait"] * 2)
    monkeypatch.setattr(person_screening, "_winning_label", winning)

    analyser = person_screening.load_face_analyser(
        FacePolicy(score_threshold=0.8)
    )
    image = SourceImage(pixels=np.zeros((32, 32, 3), dtype=np.uint8))
    assert fetch.call_count == 1
    assert not analyser.analyse(image).age_bands
    assert fetch.call_count == 1

    detector.detect.return_value = (
        1,
        np.array([[0, 0, 24, 24]], dtype=np.float32),
    )
    with pytest.raises(ModelUnavailable):
        analyser.analyse(image)

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = tuple(workers.map(analyser.analyse, [image, image]))
    assert all(result.is_adult for result in results)
    assert results[0] == results[1]
    expected_fetches = 6
    expected_predictions = 4
    assert fetch.call_count == expected_fetches
    assert winning.call_count == expected_predictions


def test_sam_restores_masks_on_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transfer compact logits before upscaling to original dimensions."""
    logits = Mock()
    host_logits = Tensor([[[[[-1.0, 1.0], [1.0, -1.0]]]]])
    logits.cpu.return_value = host_logits
    original_sizes = Mock()
    host_sizes = Tensor([[2, 2]]).long()
    original_sizes.cpu.return_value = host_sizes
    batch = Mock()
    batch.to.return_value = {TensorKey.original_sizes: original_sizes}
    processor = Mock(return_value=batch)
    processor.post_process_masks.return_value = [host_logits[0] > 0]
    model = Mock(
        return_value=SimpleNamespace(
            pred_masks=logits, iou_scores=Tensor([[0.75]])
        )
    )
    monkeypatch.setattr(execution, "cuda_is_available", lambda: False)

    refiner = Sam2MaskRefiner(
        cast(Sam2Model, model), cast(Sam2Processor, processor)
    )
    source = SourceImage(pixels=np.zeros((2, 2, 3), dtype=np.uint8))
    masks, scores = refiner.refine(source, (PixelBox(0, 0, 2, 2),))

    processor.post_process_masks.assert_called_once_with(
        host_logits, host_sizes
    )
    assert np.array_equal(
        masks[0], np.array([[0, 255], [255, 0]], dtype=np.uint8)
    )
    assert scores == (0.75,)


def test_idle_cache_released_once_and_only_after_device_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid disrupting active work or flushing after every request."""
    clock = Mock(return_value=100.0)
    empty = Mock()
    monkeypatch.setattr(execution, "monotonic", clock)
    monkeypatch.setattr(execution, "cuda_is_available", lambda: True)
    monkeypatch.setattr(execution, "empty_cache", empty)

    with execution.exclusive_device("fixture"):
        clock.return_value = 200.0
        assert not execution.release_idle_device_cache()

    clock.return_value = 229.0
    assert not execution.release_idle_device_cache()
    assert not empty.called
    clock.return_value = 230.0
    assert execution.release_idle_device_cache()
    assert not execution.release_idle_device_cache()
    empty.assert_called_once_with()
