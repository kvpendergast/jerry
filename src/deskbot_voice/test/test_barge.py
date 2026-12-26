"""Barge-in on the voice side. No audio hardware, no network, no ROS."""

import json

import numpy as np

from deskbot_voice.barge import (
    MicSession,
    ReplyGate,
    decode_client_event,
    encode_server_event,
    utterance_text,
    wav_duration_s,
)
from deskbot_voice.latency import (
    ReplyJobs,
    VoiceTurnLog,
    decode_cancel,
    encode_cancel,
    encode_reply_event,
    encode_turn_out,
)
from deskbot_voice.voice_node import CHUNK_SAMPLES, UtteranceSegmenter


def _chunk(value=0.1):
    return np.full(CHUNK_SAMPLES, value, dtype=np.float32)


def _wav(seconds=0.1) -> bytes:
    import io
    import wave
    frames = b'\x00\x00' * int(16000 * seconds)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(frames)
    return buf.getvalue()


def _session(gate, end_silence=2):
    segmenter = UtteranceSegmenter(
        turn_detection=False, end_silence_chunks=end_silence, pre_roll_chunks=2)
    return MicSession(segmenter, gate, vad_threshold=0.5)


def _speak_queued(gate, items, sent, spoken):
    """The same drop / reply_start / wav / reply_end order as voice_node."""
    for item in items:
        reply_id = item.get('reply_id') or ''
        turn_id = item.get('turn_id') or ''
        if gate.drops(reply_id, turn_id):
            continue
        if item['op'] == 'end':
            if gate.enabled:
                sent.append(json.loads(encode_server_event('reply_end')))
            gate.note_send_complete()
            continue
        phase = gate.begin_wav(reply_id, turn_id)
        if phase == 'drop':
            continue
        text = item['text']
        wav = _wav()
        if gate.drops(reply_id, turn_id):
            continue
        if phase == 'first' and gate.enabled:
            sent.append(json.loads(encode_server_event('reply_start')))
        sent.append(wav)
        spoken.append(text)
        gate.note_audio(wav_duration_s(wav), item.get('now', 0.0))


def test_protocol_messages_round_trip():
    assert json.loads(encode_server_event('reply_start')) == {'type': 'reply_start'}
    assert json.loads(encode_server_event('reply_end')) == {'type': 'reply_end'}
    assert json.loads(encode_server_event('stop')) == {'type': 'stop'}
    assert decode_client_event('{"type": "barge_in"}') == 'barge_in'
    assert decode_client_event('{"type": "nope"}') is None
    assert decode_client_event('not json') is None
    raw = encode_cancel('turn-1', 'reply-9')
    assert decode_cancel(raw) == {'turn_id': 'turn-1', 'reply_id': 'reply-9'}
    assert abs(wav_duration_s(_wav(0.25)) - 0.25) < 0.001


def test_barge_in_while_sentences_are_queued_drops_the_rest_and_sends_stop():
    gate = ReplyGate(enabled=True, min_speech_ms=200)
    gate.open_window('t1', now=0.0)
    sent = []
    spoken = []
    first = {'op': 'sentence', 'text': 'Hi.', 'reply_id': 'r1', 'turn_id': 't1', 'now': 1.0}
    rest = [
        {'op': 'sentence', 'text': 'More.', 'reply_id': 'r1', 'turn_id': 't1', 'now': 2.0},
        {'op': 'end', 'reply_id': 'r1', 'turn_id': 't1', 'now': 2.0},
    ]
    _speak_queued(gate, [first], sent, spoken)
    session = _session(gate)
    decision = None
    for index in range(7):
        fed = session.feed(_chunk(), 0.95, now=1.0 + index * 0.032)
        if fed.barge is not None:
            decision = fed.barge
    assert decision is not None
    assert decision.source == 'vad'
    assert decision.turn_id == 't1'
    assert decision.reply_id == 'r1'
    sent.append(json.loads(encode_server_event('stop')))
    assert gate.client_barge(2.0) is None  # already accepted
    _speak_queued(gate, rest, sent, spoken)
    later = {'op': 'sentence', 'text': 'Later.', 'reply_id': 'r1', 'turn_id': 't1'}
    assert gate.observe_event('t1', 'r1', 'Hi. Later.', 'end') is True
    _speak_queued(gate, [later], sent, spoken)
    assert spoken == ['Hi.']
    assert {'type': 'stop'} in sent
    assert {'type': 'reply_start'} in sent
    assert not any(item == {'type': 'reply_end'} for item in sent if isinstance(item, dict))
    assert all(item != b'' for item in sent)


def test_barge_in_disabled_ignores_speech_and_keeps_the_queue():
    gate = ReplyGate(enabled=False, min_speech_ms=200)
    gate.open_window('t1', now=0.0)
    session = _session(gate)
    for index in range(10):
        fed = session.feed(_chunk(), 0.99, now=index * 0.032)
        assert fed.barge is None
    assert gate.client_barge(1.0) is None
    sent = []
    spoken = []
    items = [
        {'op': 'sentence', 'text': 'One.', 'reply_id': 'r1', 'turn_id': 't1'},
        {'op': 'sentence', 'text': 'Two.', 'reply_id': 'r1', 'turn_id': 't1'},
        {'op': 'end', 'reply_id': 'r1', 'turn_id': 't1'},
    ]
    _speak_queued(gate, items, sent, spoken)
    assert spoken == ['One.', 'Two.']
    assert not any(isinstance(item, dict) for item in sent)


def test_short_noise_during_a_reply_does_not_barge_or_start_a_turn():
    gate = ReplyGate(enabled=True, min_speech_ms=200)
    gate.open_window('t1', now=0.0)
    session = _session(gate, end_silence=2)
    # Six frames are 192 ms, under the 200 ms gate.
    for index in range(6):
        fed = session.feed(_chunk(), 0.95, now=index * 0.032)
        assert fed.barge is None
    texts = []
    for index in range(3):
        fed = session.feed(_chunk(0.0), 0.0, now=1.0 + index * 0.032)
        text = utterance_text(fed, lambda _clip: 'noise')
        if text:
            texts.append(text)
    assert texts == []
    assert gate.pending(1.2)


def test_speech_outside_a_reply_is_a_normal_utterance():
    gate = ReplyGate(enabled=True, min_speech_ms=200)
    session = _session(gate, end_silence=2)
    barges = []
    for index in range(4):
        fed = session.feed(_chunk(), 0.95, now=index * 0.032)
        if fed.barge:
            barges.append(fed.barge)
    texts = []
    for index in range(3):
        fed = session.feed(_chunk(0.0), 0.0, now=1.0 + index * 0.032)
        text = utterance_text(fed, lambda _clip: 'hello there')
        if text:
            texts.append(text)
    assert barges == []
    assert texts == ['hello there']


def test_interrupting_utterance_is_transcribed_and_would_be_sent():
    gate = ReplyGate(enabled=True, min_speech_ms=200)
    gate.open_window('t1', now=0.0)
    session = _session(gate, end_silence=2)
    decision = None
    for index in range(8):
        fed = session.feed(_chunk(), 0.95, now=index * 0.032)
        if fed.barge is not None:
            decision = fed.barge
    assert decision is not None
    texts = []
    clips = []

    def transcribe(clip):
        clips.append(clip)
        return 'stop talking'

    for index in range(3):
        fed = session.feed(_chunk(0.0), 0.01, now=1.0 + index * 0.032)
        text = utterance_text(fed, transcribe)
        if text:
            texts.append(text)
            gate.open_window('t2', now=1.2)
    assert texts == ['stop talking']
    assert clips and len(clips[0]) > CHUNK_SAMPLES
    # The new window is a normal turn, not still cancelled.
    assert gate.drops('r2', 't2') is False
    assert gate.drops('r1', 't1') is True


def test_abandoned_reply_does_not_stamp_the_next_turn():
    jobs = ReplyJobs()
    turn = VoiceTurnLog('t1', 'hello')
    turn.mark('speech_end', 10.0)
    jobs.open_turn(turn)
    jobs.note_stream_sentence('r1', 't1', 12.0, {'llm_start': 11.0, 'llm_first_token': 11.2})
    jobs.abandon('t1', 'r1')
    assert jobs.note_stream_end('r1', 't1', 'Hi. More.', {'llm_done': 12.8}) is None
    assert jobs.complete_stream('r1', 13.0) is None
    assert jobs.on_envelope(encode_turn_out('t1', 'Hi. More.', {'llm_done': 99})) is None
    assert jobs.is_abandoned('t1', 'r1')

    later = VoiceTurnLog('t2', 'next')
    later.mark('speech_end', 20.0)
    jobs.open_turn(later)
    jobs.note_stream_sentence('r2', 't2', 22.0, {'llm_start': 21.0, 'llm_first_token': 21.4})
    jobs.add_stream_audio('r2', {'tts_done': 22.2, 'first_audio_sent': 22.3})
    assert jobs.note_stream_end('r2', 't2', 'Okay.', {'llm_done': 22.5}) is None
    done = jobs.complete_stream('r2', 22.6)
    assert done is later
    assert later.stamps['llm_first_token'] == 21.4
    assert later.stamps['llm_done'] == 22.5
    assert 'reply_received' in later.stamps
    payload = encode_reply_event('t2', 'r2', 0, 'sentence', 'Okay.')
    assert '"r2"' in payload
