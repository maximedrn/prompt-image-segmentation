"""Verify that the job worker gates segmentation on its face estimate."""

# pytest discovers the test functions without explicit references.
# pylint: disable=unused-variable

from io import BytesIO
from typing import Final, cast
from unittest.mock import Mock, create_autospec

import pytest
from PIL import Image

from app.application.jobs import JobPayload, JobResult
from app.application.policies import SegmentOptions
from app.bootstrap import Application
from app.domain import (
    AgeBand,
    AgeScreenStatus,
    FaceAnalysisUnavailable,
    Gender,
    PersonPayload,
    SegmentedImage,
)
from app.interfaces.http.failure_constants import ErrorCode
from app.interfaces.http.job_segmenter import build_job_segmenter

_PROMPT: Final[str] = "shirt"
_BACKEND: Final[str] = "sam_dino"
_PNG: Final[str] = "PNG"
_MODE: Final[str] = "RGB"
_SIZE: Final[tuple[int, int]] = (8, 8)
_FACE_UNAVAILABLE: Final[str] = "Face analysis unavailable in fixture"


def _job(require_adult: bool, person_mode: bool = False) -> JobPayload:
    """Create an upload from synthetic pixels."""
    with BytesIO() as data:
        Image.new(_MODE, _SIZE).save(data, format=_PNG)
        return JobPayload(
            image=data.getvalue(),
            prompt=_PROMPT,
            backend=_BACKEND,
            person_mode=person_mode,
            options=SegmentOptions(),
            require_adult=require_adult,
        )


@pytest.mark.parametrize(
    ("bands", "error"),
    [
        ((AgeBand.TWENTIES, AgeBand.CHILD), ErrorCode.AGE_RESTRICTED),
    ],
)
def test_refusal_prevents_segmentation(
    bands: tuple[AgeBand, ...], error: ErrorCode
) -> None:
    """Do not call the segmenter on a child or unverified age estimate."""
    wired: Mock = create_autospec(Application, instance=True)
    wired.analyse_faces.return_value = PersonPayload(
        (Gender.FEMALE,) * len(bands), bands, is_adult=not bands
    )
    run = build_job_segmenter(cast(Application, wired))

    assert run(_job(require_adult=True), Mock()) == JobResult(error=error)
    wired.analyse_faces.assert_called_once()
    wired.segment.assert_not_called()


@pytest.mark.parametrize("require_adult", [True, False])
def test_success_attests_only_a_requested_screen(require_adult: bool) -> None:
    """Keep normal requests compatible and omit private face details."""
    wired: Mock = create_autospec(Application, instance=True)
    wired.analyse_faces.return_value = PersonPayload(
        (Gender.FEMALE,), (AgeBand.TWENTIES,), is_adult=True
    )
    wired.segment.return_value = SegmentedImage(
        regions=(), detections=(), confidence=1.0, reliable=True, person=None
    )
    run = build_job_segmenter(cast(Application, wired))

    result: JobResult = run(_job(require_adult=require_adult), Mock())

    assert result.body is not None
    assert result.body.adult_screen_passed is (True if require_adult else None)
    assert result.body.age_screen_status is (
        AgeScreenStatus.ADULT_ESTIMATE if require_adult else None
    )
    assert result.body.person is None
    assert wired.analyse_faces.called is require_adult
    wired.segment.assert_called_once()


@pytest.mark.parametrize("face_available", [True, False])
def test_optional_unknown_age_returns_segmentation(
    face_available: bool,
) -> None:
    """Generic segmentation may return an explicitly unverified estimate."""
    wired: Mock = create_autospec(Application, instance=True)
    if face_available:
        wired.analyse_faces.return_value = PersonPayload(
            (), (), is_adult=False
        )
    else:
        wired.analyse_faces.side_effect = FaceAnalysisUnavailable(
            _FACE_UNAVAILABLE
        )
    wired.segment.return_value = SegmentedImage(
        regions=(), detections=(), confidence=1.0, reliable=True, person=None
    )
    run = build_job_segmenter(cast(Application, wired))

    result: JobResult = run(
        _job(require_adult=False, person_mode=True), Mock()
    )
    assert result.body is not None
    assert result.body.adult_screen_passed is None
    wired.segment.assert_called_once()


def test_required_screen_unavailable_refuses_segmentation() -> None:
    """A failed mandatory estimate still prevents restricted processing."""
    wired: Mock = create_autospec(Application, instance=True)
    wired.analyse_faces.side_effect = FaceAnalysisUnavailable(
        _FACE_UNAVAILABLE
    )
    run = build_job_segmenter(cast(Application, wired))

    assert run(_job(require_adult=True), Mock()) == JobResult(
        error=ErrorCode.AGE_RESTRICTED
    )
    wired.segment.assert_not_called()
