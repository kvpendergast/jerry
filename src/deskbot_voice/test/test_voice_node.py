import io
import wave

import numpy as np

from deskbot_voice import voice_node
from deskbot_voice.voice_node import UtteranceSegmenter, voice_to_wav_bytes


def _chunk(value=0.0):
    return np.full(voice_node.CHUNK_SAMPLES, value, dtype=np.float32)


def test_topics_match_brain_convention():
    # brain_node subscribes to /text_in and publishes /text_out (std_msgs/String).
    import inspect
    src = inspect.getsource(voice_node)
    assert "'text_in_topic', '/text_in'" in src
    assert "'text_out_topic', '/text_out'" in src
    assert "'latency_logging', True" in src
    assert "'latency_topic', '/voice/latency'" in src
    assert "'turn_in_topic', '/voice/turn_in'" in src
    assert "'turn_out_topic', '/voice/turn_out'" in src
    assert "'stream_replies', True" in src
    assert "'reply_stream_topic', '/voice/reply_stream'" in src
    assert "'turn_detection', True" in src
    assert "DEFAULT_TURN_MODEL_PATH" in src
    assert voice_node.DEFAULT_TURN_MODEL_PATH.endswith('smart-turn-v3.2-cpu.onnx')
    assert "'turn_check_silence_ms', TURN_CHECK_SILENCE_MS" in src
    assert "'turn_complete_threshold', TURN_COMPLETE_THRESHOLD" in src
    assert "'max_silence_ms', MAX_SILENCE_MS" in src
    assert "'end_silence_ms', END_SILENCE_MS" in src


def test_segmenter_ignores_silence():
    seg = UtteranceSegmenter()
    for _ in range(50):
        clip, event = seg.feed(_chunk(), 0.05)
        assert clip is None and event is None
    assert not seg.in_speech


def test_segmenter_emits_utterance_after_silence_with_pre_roll():
    seg = UtteranceSegmenter(vad_threshold=0.5)
    events = []
    for _ in range(5):
        seg.feed(_chunk(0.0), 0.01)
    for _ in range(20):
        _, ev = seg.feed(_chunk(0.5), 0.9)
        events.append(ev)
    result = None
    for _ in range(voice_node.END_SILENCE_CHUNKS):
        result, ev = seg.feed(_chunk(0.0), 0.1)
        events.append(ev)
    assert events[0] == 'start'
    assert events[-1] == 'end'
    assert result is not None
    # pre-roll (<=10) + 20 speech + 22 trailing silence chunks
    n_chunks = len(result) // voice_node.CHUNK_SAMPLES
    assert n_chunks == 5 + 20 + voice_node.END_SILENCE_CHUNKS
    assert not seg.in_speech


def test_segmenter_short_pause_does_not_end_utterance():
    seg = UtteranceSegmenter()
    seg.feed(_chunk(), 0.9)
    for _ in range(voice_node.END_SILENCE_CHUNKS - 1):
        clip, ev = seg.feed(_chunk(), 0.1)
        assert clip is None and ev is None
    _, ev = seg.feed(_chunk(), 0.9)  # speech resumes, silence counter resets
    assert ev is None
    for _ in range(voice_node.END_SILENCE_CHUNKS - 1):
        clip, ev = seg.feed(_chunk(), 0.1)
        assert ev is None
    assert seg.in_speech


def test_vad_threshold_parameter_is_respected():
    seg = UtteranceSegmenter(vad_threshold=0.8)
    _, ev = seg.feed(_chunk(), 0.7)
    assert ev is None
    _, ev = seg.feed(_chunk(), 0.85)
    assert ev == 'start'


class _FakeChunk:
    def __init__(self, data):
        self.audio_int16_bytes = data


class _NewStyleVoice:
    def synthesize_wav(self, text, wav_file):
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(np.zeros(100, dtype=np.int16).tobytes())


class _OldStyleVoice:
    class config:
        sample_rate = 16000

    def __init__(self, as_bytes):
        self.as_bytes = as_bytes

    def synthesize(self, text):
        data = np.arange(50, dtype=np.int16).tobytes()
        yield data if self.as_bytes else _FakeChunk(data)


def _read_wav(data):
    with wave.open(io.BytesIO(data), 'rb') as wf:
        return wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()


def test_tts_new_api_synthesize_wav():
    assert _read_wav(voice_to_wav_bytes(_NewStyleVoice(), 'hi')) == (1, 2, 22050, 100)


def test_tts_old_api_bytes_and_chunk_objects():
    assert _read_wav(voice_to_wav_bytes(_OldStyleVoice(True), 'hi')) == (1, 2, 16000, 50)
    assert _read_wav(voice_to_wav_bytes(_OldStyleVoice(False), 'hi')) == (1, 2, 16000, 50)
