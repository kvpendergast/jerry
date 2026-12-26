"""End-of-turn decisions. The Smart Turn model is a fake callable. No ROS."""

import threading
import time

import numpy as np

from deskbot_voice import voice_node
from deskbot_voice.voice_node import UtteranceSegmenter


def _chunk():
    return np.full(voice_node.CHUNK_SAMPLES, 0.1, dtype=np.float32)


def _segmenter(model, **kwargs):
    defaults = dict(
        vad_threshold=0.5,
        turn_detection=True,
        turn_model=model,
        turn_check_chunks=4,
        end_silence_chunks=10,
        max_silence_chunks=12,
    )
    defaults.update(kwargs)
    return UtteranceSegmenter(**defaults)


def _step(seg, prob, n=1):
    """Feed n chunks. Run a queued check before the next chunk."""
    clip = None
    event = None
    for _ in range(n):
        clip, event = seg.feed(_chunk(), prob)
        if event == 'end':
            return clip, event
        seg.run_check()
    return clip, event


def test_chunks_for_ms_lands_on_the_frame_grid():
    assert voice_node.chunks_for_ms(704) == voice_node.END_SILENCE_CHUNKS == 22
    assert voice_node.chunks_for_ms(200) == 6
    assert voice_node.chunks_for_ms(1408) == 44


def test_complete_probability_ends_before_fixed_silence():
    seen = []

    def model(audio):
        seen.append(np.asarray(audio).copy())
        return 0.5

    seg = _segmenter(model)
    assert _step(seg, 0.9, 3)[0] is None
    assert _step(seg, 0.1, 4)[0] is None
    assert len(seen) == 1
    assert len(seen[0]) == (3 + 4) * voice_node.CHUNK_SAMPLES
    clip, event = _step(seg, 0.1, 1)
    assert event == 'end' and clip is not None
    assert seg.last_end_reason == 'smart_turn_complete'
    assert seg.last_eot_probability == 0.5
    assert seg.last_eot_infer_ms is not None and seg.last_eot_infer_ms >= 0
    # The deciding chunk is one frame after the check, still well before 10.
    assert len(clip) // voice_node.CHUNK_SAMPLES == 3 + 5
    assert not seg.in_speech


def test_incomplete_waits_and_speech_resume_continues_the_utterance():
    calls = {'n': 0}

    def model(_audio):
        calls['n'] += 1
        return 0.2 if calls['n'] == 1 else 0.95

    seg = _segmenter(model, max_silence_chunks=12, end_silence_chunks=20)
    assert _step(seg, 0.9, 3)[0] is None
    assert _step(seg, 0.1, 4)[0] is None
    assert calls['n'] == 1
    assert _step(seg, 0.1, 3)[0] is None
    assert seg.in_speech
    assert _step(seg, 0.9, 2)[0] is None
    assert seg.in_speech and calls['n'] == 1
    assert _step(seg, 0.1, 4)[0] is None
    assert calls['n'] == 2
    clip, event = _step(seg, 0.1, 1)
    assert event == 'end' and clip is not None
    assert seg.last_end_reason == 'smart_turn_complete'
    assert seg.last_eot_probability == 0.95


def test_incomplete_then_max_silence_ends_the_utterance():
    calls = {'n': 0}

    def model(_audio):
        calls['n'] += 1
        return 0.1

    seg = _segmenter(model, max_silence_chunks=8, end_silence_chunks=20)
    assert _step(seg, 0.9, 2)[0] is None
    clip = None
    event = None
    for _ in range(8):
        clip, event = _step(seg, 0.1, 1)
        if event == 'end':
            break
    assert event == 'end' and clip is not None
    assert seg.last_end_reason == 'max_silence'
    assert seg.last_eot_probability == 0.1
    assert calls['n'] == 1
    assert len(clip) // voice_node.CHUNK_SAMPLES == 2 + 8


def test_disabled_uses_fixed_silence_and_does_not_call_the_model():
    calls = {'n': 0}

    def model(_audio):
        calls['n'] += 1
        return 0.99

    seg = _segmenter(
        model, turn_detection=False, turn_check_chunks=4,
        end_silence_chunks=8, max_silence_chunks=20)
    assert _step(seg, 0.9, 1)[0] is None
    assert _step(seg, 0.1, 7)[0] is None
    assert seg.in_speech and calls['n'] == 0
    clip, event = _step(seg, 0.1, 1)
    assert event == 'end' and clip is not None
    assert seg.last_end_reason == 'fixed_silence'
    assert seg.last_eot_probability is None
    assert calls['n'] == 0


def test_model_failure_falls_back_to_fixed_silence():
    calls = {'n': 0}

    def model(_audio):
        calls['n'] += 1
        raise RuntimeError('boom')

    seg = _segmenter(
        model, turn_check_chunks=4, end_silence_chunks=10, max_silence_chunks=30)
    assert _step(seg, 0.9, 2)[0] is None
    assert _step(seg, 0.1, 5)[0] is None
    assert seg.in_speech and calls['n'] == 1
    clip = None
    event = None
    for _ in range(5):
        clip, event = _step(seg, 0.1, 1)
        if event == 'end':
            break
    assert event == 'end'
    assert seg.last_end_reason == 'fixed_silence'
    assert seg.last_eot_probability is None
    assert calls['n'] == 1


def test_complete_result_is_ignored_when_speech_resumes_first():
    def model(_audio):
        return 0.99

    seg = _segmenter(model, turn_check_chunks=4, end_silence_chunks=20, max_silence_chunks=20)
    assert _step(seg, 0.9, 2)[0] is None
    assert _step(seg, 0.1, 4)[0] is None  # check stored a complete score
    clip, event = _step(seg, 0.9, 1)
    assert clip is None and event is None
    assert seg.in_speech
    assert _step(seg, 0.1, 2)[0] is None
    assert seg.in_speech


def test_max_length_still_ends_an_utterance():
    def model(_audio):
        raise AssertionError('model should not run during continuous speech')

    max_seconds = 3 * voice_node.CHUNK_SAMPLES / voice_node.SAMPLE_RATE
    seg = _segmenter(model, max_seconds=max_seconds, turn_check_chunks=6)
    first, ev0 = seg.feed(_chunk(), 0.9)
    assert first is None and ev0 == 'start'
    second, ev1 = seg.feed(_chunk(), 0.9)
    assert second is None and ev1 is None
    clip, event = seg.feed(_chunk(), 0.9)
    assert event == 'end' and clip is not None
    assert seg.last_end_reason == 'max_length'
    assert len(clip) // voice_node.CHUNK_SAMPLES == 3


def test_check_runs_off_the_audio_thread():
    seen = {}

    def model(_audio):
        seen['ident'] = threading.get_ident()
        time.sleep(0.05)
        return 0.2

    seg = _segmenter(model, turn_check_chunks=2, end_silence_chunks=20, max_silence_chunks=20)
    seg.feed(_chunk(), 0.9)
    seg.feed(_chunk(), 0.1)
    seg.feed(_chunk(), 0.1)
    seg.start_check_thread()
    deadline = time.time() + 2.0
    while time.time() < deadline and seg._pending is None:
        time.sleep(0.01)
    assert seg._pending is not None
    assert seen['ident'] != threading.get_ident()
    assert seg._pending[2] is False
