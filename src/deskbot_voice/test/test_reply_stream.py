"""Reply-stream ordering, playback, and no double speaking. No ROS."""

import asyncio
import json

from deskbot_voice.latency import (
    ReplyJobs,
    StreamAssembler,
    VoiceTurnLog,
    decode_reply_event,
    encode_latency,
    encode_reply_event,
    encode_turn_out,
    merge_audio_stamps,
    plain_reply_to_speak,
    play_ordered,
)


def _event(reply_id, seq, kind, text, turn_id='t1', timing=None) -> str:
    return encode_reply_event(turn_id, reply_id, seq, kind, text, timing)


def test_reply_event_round_trip_and_rejects_bad_payloads():
    raw = _event('ab', 0, 'sentence', 'Hi Kyle.', timing={
        'llm_first_token': 1.5,
        'first_sentence': 1.7,
        'speech_end': 1.0,
        'llm_done': None,
    })
    event = decode_reply_event(raw)
    assert event == {
        'turn_id': 't1',
        'reply_id': 'ab',
        'seq': 0,
        'kind': 'sentence',
        'text': 'Hi Kyle.',
        'timing': {'llm_first_token': 1.5, 'first_sentence': 1.7},
    }
    assert decode_reply_event('nope') is None
    assert decode_reply_event('{"turn_id": "a", "reply_id": "b", "seq": 1, "kind": "nope", "text": "x"}') is None
    assert decode_reply_event('{"turn_id": "a", "reply_id": "b", "seq": true, "kind": "end", "text": "x"}') is None


def test_sentences_play_in_seq_order_and_plain_text_is_not_repeated():
    assembler = StreamAssembler()
    spoken: list[str] = []
    # seq 1 arrives before seq 0, then the full reply, then /text_out.
    spoken.extend(assembler.push(_event('r', 1, 'sentence', 'How are you?'))[0])
    assert spoken == []
    sentences, ended = assembler.push(_event('r', 0, 'sentence', 'Hi Kyle.'))
    spoken.extend(sentences)
    assert ended is False
    sentences, ended = assembler.push(
        _event('r', 2, 'end', 'Hi Kyle. How are you?'))
    spoken.extend(sentences)
    assert ended is True
    assert spoken == ['Hi Kyle.', 'How are you?']

    full = 'Hi Kyle. How are you?'
    assert assembler.covers(full)
    assert plain_reply_to_speak(True, assembler.covers(full), full) is None
    # A line that was not streamed is still spoken.
    assert plain_reply_to_speak(True, assembler.covers("There's Sam"), "There's Sam") == "There's Sam"
    # Streaming off speaks the plain reply even if a stream covered it.
    assert plain_reply_to_speak(False, assembler.covers(full), full) == full
    assert plain_reply_to_speak(True, False, '   ') is None


def test_end_before_sentence_does_not_release_the_end_early():
    assembler = StreamAssembler()
    sentences, ended = assembler.push(_event('r', 1, 'end', 'Hi Kyle.'))
    assert sentences == [] and ended is False
    assert assembler.covers('Hi Kyle.')
    sentences, ended = assembler.push(_event('r', 0, 'sentence', 'Hi Kyle.'))
    assert sentences == ['Hi Kyle.']
    assert ended is True


def test_playback_queue_finishes_sentence_one_before_starting_sentence_two():
    log: list[tuple[str, str]] = []

    async def speak(item: str) -> None:
        log.append(('start', item))
        await asyncio.sleep(0.02)
        log.append(('sent', item))

    async def run() -> None:
        queue: asyncio.Queue = asyncio.Queue()
        worker = asyncio.create_task(play_ordered(queue, speak))
        await queue.put('one')
        await queue.put('two')
        await queue.put(None)
        await worker

    asyncio.run(run())
    assert log.index(('sent', 'one')) < log.index(('start', 'two'))


def test_merge_keeps_the_first_sentence_audio_stamp():
    merged = merge_audio_stamps(
        {'tts_done': 12.1, 'first_audio_sent': 12.11},
        {'tts_done': 13.0, 'first_audio_sent': 13.1},
    )
    assert merged == {'tts_done': 12.1, 'first_audio_sent': 12.11}


def test_stream_latency_uses_the_first_sentence_audio():
    bridge = ReplyJobs()
    turn = VoiceTurnLog('t1', 'hello')
    turn.mark('speech_end', 10.0)
    bridge.open_turn(turn)
    bridge.note_stream_sentence('r1', 't1', 12.0, {
        'llm_start': 11.0,
        'llm_first_token': 11.2,
        'first_sentence': 11.4,
    })
    bridge.add_stream_audio('r1', {'tts_done': 12.1, 'first_audio_sent': 12.11})
    bridge.add_stream_audio('r1', {'tts_done': 13.0, 'first_audio_sent': 13.1})
    assert bridge.note_stream_end('r1', 't1', 'Hi Kyle. How are you?', {
        'llm_done': 12.8,
    }) is None
    # /text_out of the same reply must not open a second speak job.
    same = bridge.on_reply('Hi Kyle. How are you?', 14.0)
    assert same.streamed is True
    done = bridge.complete_stream('r1', 13.2)
    assert done is turn
    assert turn.reply == 'Hi Kyle. How are you?'
    assert turn.stamps['reply_received'] == 12.0
    assert turn.stamps['llm_first_token'] == 11.2
    assert turn.stamps['first_sentence'] == 11.4
    assert turn.stamps['llm_done'] == 12.8
    assert turn.stamps['tts_done'] == 12.1
    assert turn.stamps['first_audio_sent'] == 12.11
    assert turn.stamps['turn_complete'] == 13.2
    # The turn_out envelope still applies and does not log a second time.
    assert bridge.on_envelope(encode_turn_out('t1', 'Hi Kyle. How are you?', {
        'llm_done': 99,
    })) is None
    assert turn.stamps['llm_done'] == 12.8

    line_bits = json.loads(encode_latency(turn))
    assert line_bits['intervals_ms']['llm_first_token'] == 200
    assert line_bits['intervals_ms']['first_sentence'] == 400
    # First sentence arrived at 12.0, before llm_done at 12.8.
    assert line_bits['intervals_ms']['reply_to_voice'] == 600
