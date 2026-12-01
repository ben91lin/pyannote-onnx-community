import numpy as np
import pytest
from pyannote.core import Annotation


class _FakeSeg:
    """First 5s speech (class 1 active), rest silence (class 0)."""

    def run(self, _outs, feed):
        x = feed["input_values"]
        b, frames = x.shape[0], 50
        logits = np.full((b, frames, 7), -10.0, dtype=np.float32)
        logits[:, :, 1] = 10.0  # speaker A active across the whole window
        return [logits]


def test_vad_returns_annotation_with_speech():
    from pyannote_onnx_community.vad import ONNXVoiceActivityDetection

    vad = ONNXVoiceActivityDetection(seg_session=_FakeSeg())
    audio = np.ones(16000 * 8, dtype=np.float32)
    ann = vad(audio)
    assert isinstance(ann, Annotation)
    total = sum(seg.duration for seg in ann.get_timeline())
    assert total > 0


def test_vad_short_audio_does_not_exceed_duration():
    """P1: 1s audio is zero-padded to a full 5s window; VAD output must not
    report speech past the real 1s input (relaxed durations so the short clip
    survives filtering — the point under test is the upper bound)."""
    from pyannote_onnx_community.config import VADConfig
    from pyannote_onnx_community.vad import ONNXVoiceActivityDetection

    cfg = VADConfig(min_duration_on=0.1, min_duration_off=0.1)
    vad = ONNXVoiceActivityDetection(seg_session=_FakeSeg(), config=cfg)  # 50 frames/window → 0.1s
    audio = np.ones(16000 * 1, dtype=np.float32)  # 1s
    ann = vad(audio)
    assert len(ann) >= 1
    assert max(seg.end for seg in ann.get_timeline()) <= 1.0 + 0.1


def test_segments_from_active_mask_filters_short():
    from pyannote_onnx_community.vad import _segments_from_active_mask

    active = np.array([True, True, False, True], dtype=bool)  # 0.2s, 0.1s runs
    out = _segments_from_active_mask(active, 0.1, min_duration_on=0.15, min_duration_off=0.0)
    assert out == [(0.0, 0.2)]


_SR = 16000


class _GradedSeg:
    """Stateless fake whose speech probability follows the input amplitude.

    Each output frame's probability is the mean |amplitude| of its 1600 input
    samples, plus a small logit ramp across the window so the same absolute
    frame differs between overlapping windows (exercises window averaging).
    """

    frames = 50

    def run(self, _outs, feed):
        x = feed["input_values"][:, 0, :]
        b = x.shape[0]
        q = np.abs(x).reshape(b, self.frames, -1).mean(axis=-1)
        q = np.clip(q, 1e-4, 1 - 1e-4)
        ramp = 0.2 * (np.arange(self.frames) / (self.frames - 1) - 0.5)
        logits = np.full((b, self.frames, 7), -30.0, dtype=np.float32)
        logits[..., 0] = 0.0
        logits[..., 1] = np.log(q / (1 - q)) + ramp
        return [logits]


_LOW, _MID, _HIGH = 0.1, 0.5, 0.9
# (start_s, end_s, level); gaps default to _LOW. Boundaries on the 0.1 s frame grid.
_GOLDEN_LAYOUT = [
    (1.0, 3.0, _HIGH),  # kept
    (3.0, 4.5, _MID),  # held active by hysteresis, joins the previous region
    (6.0, 6.3, _HIGH),  # shorter than min_duration_on -> dropped
    (8.0, 10.0, _HIGH),  # 0.2 s gap < min_duration_off -> merged with next
    (10.2, 12.0, _HIGH),
    (14.0, 16.0, _MID),  # isolated mid never crosses onset -> never active
]
_GOLDEN_DURATION = 17.0


def _golden_audio() -> np.ndarray:
    audio = np.full(int(_GOLDEN_DURATION * _SR), _LOW, dtype=np.float32)
    for start, end, level in _GOLDEN_LAYOUT:
        audio[round(start * _SR) : round(end * _SR)] = level
    return audio


def _golden_vad():
    from pyannote_onnx_community.config import VADConfig
    from pyannote_onnx_community.vad import ONNXVoiceActivityDetection

    cfg = VADConfig(onset=0.7, offset=0.3, min_duration_on=0.5, min_duration_off=0.4)
    return ONNXVoiceActivityDetection(seg_session=_GradedSeg(), config=cfg)


# Frozen from the pre-refactor __call__ (main@3d2111d); never regenerate.
_GOLDEN_SEGMENTS = [(1.0, 4.5, "SPEECH"), (8.0, 12.0, "SPEECH")]


def test_vad_call_matches_golden():
    ann = _golden_vad()(_golden_audio())
    got = [(seg.start, seg.end, label) for seg, _, label in ann.itertracks(yield_label=True)]
    assert len(got) == len(_GOLDEN_SEGMENTS)
    for (s, e, label), (gs, ge, glabel) in zip(got, _GOLDEN_SEGMENTS, strict=True):
        assert (s, e) == pytest.approx((gs, ge), abs=1e-6)
        assert label == glabel


def test_speech_probability_matches_private_helper():
    from pyannote_onnx_community.vad import (
        _WINDOW_DURATION,
        _WINDOW_STEP,
        _stitched_speech_probability,
    )

    vad = _golden_vad()
    audio = _golden_audio()
    prob, fd = vad.speech_probability(audio)
    ref_prob, ref_fd = _stitched_speech_probability(
        audio,
        sample_rate=_SR,
        session=_GradedSeg(),
        window_duration=_WINDOW_DURATION,
        window_step=_WINDOW_STEP,
    )
    assert np.array_equal(prob, ref_prob)
    assert fd == ref_fd


def test_speech_probability_empty_audio():
    prob, fd = _golden_vad().speech_probability(np.zeros(0, dtype=np.float32))
    assert prob.shape == (0,)
    assert prob.dtype == np.float32
    assert fd == 0.0


@pytest.mark.parametrize(
    ("n_samples", "n_frames"),
    [
        (int(3.2 * _SR), 32),
        (int(3.26 * _SR), 33),  # round(3.26 / 0.1): last frame ends at 3.3 s, past the audio
        (1, 1),  # a single sample still gets one full frame
    ],
)
def test_speech_probability_grid_bounded_by_audio(n_samples, n_frames):
    audio = np.full(n_samples, _HIGH, dtype=np.float32)
    prob, fd = _golden_vad().speech_probability(audio)
    assert prob.shape == (n_frames,)
    assert prob.dtype == np.float32
    assert len(prob) * fd <= n_samples / _SR + fd


def test_speech_probability_in_unit_range():
    prob, _ = _golden_vad().speech_probability(_golden_audio())
    assert prob.size > 0
    assert prob.min() >= 0.0
    assert prob.max() <= 1.0 + 1e-6


def test_call_is_composition_of_public_methods():
    # Wiring check only; output stability is pinned by test_vad_call_matches_golden.
    vad = _golden_vad()
    audio = _golden_audio()
    composed = vad.segments_from_probability(*vad.speech_probability(audio))
    assert vad(audio) == composed
    assert len(composed) > 1


@pytest.mark.parametrize(
    ("prob", "fd"),
    [(np.zeros(0, dtype=np.float32), 0.1), (np.ones(10, dtype=np.float32), 0.0)],
)
def test_segments_from_probability_empty_inputs(prob, fd):
    ann = _golden_vad().segments_from_probability(prob, fd)
    assert isinstance(ann, Annotation)
    assert len(ann) == 0
