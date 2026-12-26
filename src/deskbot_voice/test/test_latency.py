"""Turn envelopes, reply matching, and the latency summary. No ROS."""

import json

from deskbot_voice.latency import (
    ReplyJobs,
    TurnMatcher,
    VoiceTurnLog,
    apply_brain_stamps,
    decode_turn_in,
    decode_turn_out,
    encode_latency,
    encode_turn_in,
    encode_turn_out,
    format_summary,
    interval_ms,
    new_turn_id,
)


def test_turn_id_is_short_hex():
    turn_id = new_turn_id()
    assert len(turn_id) == 8
    int(turn_id, 16)


def test_turn_in_round_trip_and_matcher():
    first = encode_turn_in('aaaabbbb', 'What time is it?')
    second = encode_turn_in('ccccdddd', 'hello')
    assert decode_turn_in(first) == {'turn_id': 'aaaabbbb', 'text': 'What time is it?'}

    matcher = TurnMatcher()
    assert matcher.note_turn_in('not json') is False
    assert matcher.note_turn_in('[]') is False
    assert matcher.note_turn_in('{"turn_id": 1, "text": "hi"}') is False
    assert matcher.note_turn_in(encode_turn_in('', 'no id')) is False
    assert matcher.take_for_text('What time is it?') == ''

    assert matcher.note_turn_in(first) is True
    assert matcher.note_turn_in(second) is True
    # Same text twice: oldest envelope wins. A different line is left queued.
    assert matcher.note_turn_in(encode_turn_in('eeeeffff', 'What time is it?')) is True
    assert matcher.take_for_text('What time is it?') == 'aaaabbbb'
    assert matcher.take_for_text('hello') == 'ccccdddd'
    assert matcher.take_for_text('typed on the terminal') == ''
    assert matcher.take_for_text('What time is it?') == 'eeeeffff'
    assert matcher.take_for_text('What time is it?') == ''


def test_turn_out_round_trip_drops_non_numeric_stamps():
    raw = encode_turn_out('abc', 'pong', {
        'brain_received': 10,
        'llm_start': 10.25,
        'llm_first_token': None,
        'llm_done': 12,
        'speech_end': 9,  # voice-side; not part of the brain envelope
        'llm_start_note': 'nope',
    })
    env = decode_turn_out(raw)
    assert env == {
        'turn_id': 'abc',
        'text': 'pong',
        'timing': {'brain_received': 10.0, 'llm_start': 10.25, 'llm_done': 12.0},
    }
    assert decode_turn_out('not json') is None
    assert decode_turn_out('{"turn_id": "a", "text": "hi", "timing": []}') is None
    assert decode_turn_out('{"turn_id": "a", "text": 5}') is None


def test_summary_formats_present_stages_and_leaves_first_token_blank():
    turn = VoiceTurnLog('3f9a', 'What time is it?')
    origin = 1_700_000_000.0
    turn.mark('last_voice', origin)
    turn.mark('speech_end', origin + 0.704)
    turn.mark('transcript_ready', origin + 0.916)
    turn.mark('brain_received', origin + 0.919)
    turn.mark('llm_start', origin + 0.920)
    turn.mark('llm_done', origin + 2.430)
    turn.mark('reply_received', origin + 2.432)
    turn.mark('tts_done', origin + 2.582)
    turn.mark('first_audio_sent', origin + 2.583)
    turn.mark('turn_complete', origin + 2.584)
    turn.reply = 'It is noon.'

    line = format_summary(turn)
    assert '\n' not in line
    assert line == (
        '[latency] turn=3f9a "What time is it?"'
        ' | silence_wait 704'
        ' | transcribe 212'
        ' | to_brain 3'
        ' | brain_wait 1'
        ' | llm_first_token n/a'
        ' | first_sentence n/a'
        ' | llm_total 1510'
        ' | reply_to_voice 2'
        ' | tts 150'
        ' | send 1'
        ' | speech_end->first_audio 1879'
        ' | last_voice->first_audio 2583'
    )
    # A second mark does not move the stopwatch.
    turn.mark('speech_end', origin + 9)
    assert format_summary(turn) == line

    payload = json.loads(encode_latency(turn))
    assert payload['turn_id'] == '3f9a'
    assert payload['text'] == 'What time is it?'
    assert payload['reply'] == 'It is noon.'
    assert payload['end_reason'] is None
    assert payload['intervals_ms']['silence_wait'] == 704
    assert payload['intervals_ms']['llm_first_token'] is None
    assert payload['stamps']['turn_complete'] == origin + 2.584


def test_summary_missing_stages_and_end_reason():
    turn = VoiceTurnLog('ab', 'hello\nthere "friend"')
    turn.mark('last_voice', 50.0)
    turn.mark('speech_end', 50.5)
    line = format_summary(turn)
    assert '\n' not in line
    assert line.startswith('[latency] turn=ab "hello there \'friend\'"')
    assert 'silence_wait 500' in line
    assert 'transcribe n/a' in line
    assert 'llm_first_token n/a' in line
    assert 'llm_total n/a' in line
    assert 'last_voice->first_audio n/a' in line
    assert 'eot ' not in line

    turn.end_reason = 'silence'
    assert format_summary(turn).endswith('| eot silence')

    turn.end_reason = 'smart_turn_complete'
    turn.eot_probability = 0.82
    turn.eot_infer_ms = 11
    assert format_summary(turn).endswith('| eot smart_turn_complete p=0.82 infer=11')
    payload = json.loads(encode_latency(turn))
    assert payload['end_reason'] == 'smart_turn_complete'
    assert payload['eot_probability'] == 0.82
    assert payload['eot_infer_ms'] == 11


def test_reply_to_voice_uses_first_sentence_and_omits_a_negative_gap():
    # Streaming: the first sentence is on the wire before llm_done, so
    # llm_done -> reply_received would be -97 ms.
    streamed = VoiceTurnLog('s', 'hi')
    streamed.mark('llm_start', 4.0)
    streamed.mark('first_sentence', 4.90)
    streamed.mark('reply_received', 4.903)
    streamed.mark('llm_done', 5.0)
    assert interval_ms(streamed)['reply_to_voice'] == 3
    assert 'reply_to_voice 3' in format_summary(streamed)
    assert '-97' not in format_summary(streamed)

    negative = VoiceTurnLog('n', 'hi')
    negative.mark('llm_done', 5.0)
    negative.mark('reply_received', 4.903)
    assert interval_ms(negative)['reply_to_voice'] is None
    assert 'reply_to_voice n/a' in format_summary(negative)
    assert '-97' not in format_summary(negative)

    # A non-streamed reply still measures llm_done -> reply_received.
    plain = VoiceTurnLog('p', 'hi')
    plain.mark('llm_done', 5.0)
    plain.mark('reply_received', 5.002)
    assert interval_ms(plain)['reply_to_voice'] == 2


def test_reply_matching_by_id_either_order_and_unknown_replies():
    bridge = ReplyJobs()
    turn = VoiceTurnLog('t1', 'What time is it?')
    turn.mark('last_voice', 10.0)
    turn.mark('speech_end', 10.7)
    bridge.open_turn(turn)

    # Envelope arrives before the plain reply.
    assert bridge.on_envelope(encode_turn_out(
        't1', 'It is noon.', {'brain_received': 11.0, 'llm_start': 11.001, 'llm_done': 12.0},
    )) is None
    job = bridge.on_reply('It is noon.', 12.002)
    assert job.turn is turn
    assert turn.stamps['brain_received'] == 11.0
    assert 'llm_first_token' not in turn.stamps
    done = bridge.finish_audio(job, {
        'tts_done': 12.15,
        'first_audio_sent': 12.151,
        'turn_complete': 12.152,
    })
    assert done is turn
    assert turn.reply == 'It is noon.'
    assert turn.stamps['first_audio_sent'] == 12.151
    # Logging twice does not return the turn again.
    assert bridge.finish_audio(job, {'tts_done': 99}) is None

    # Audio finishes before the envelope. A brain-only line does not close the turn.
    other = VoiceTurnLog('t2', 'next')
    other.mark('speech_end', 20.0)
    bridge.open_turn(other)
    status = bridge.on_reply("There's Sam", 21.0)
    assert bridge.on_envelope(encode_turn_out('', "There's Sam", {})) is None
    assert bridge.finish_audio(status, {'tts_done': 21.2}) is None

    voice_job = bridge.on_reply('hello', 22.0)
    assert bridge.finish_audio(voice_job, {'tts_done': 22.2, 'first_audio_sent': 22.21}) is None
    ready = bridge.on_envelope(encode_turn_out('t2', 'hello ', {'llm_done': 22.1}))
    assert ready is other
    assert other.reply == 'hello '
    assert other.stamps['reply_received'] == 22.0
    assert other.stamps['llm_done'] == 22.1
    assert 't2' not in bridge._open

    # Malformed envelope and an unknown id do not raise or steal a later turn.
    kept = VoiceTurnLog('t3', 'stay')
    bridge.open_turn(kept)
    assert bridge.on_envelope('not-json') is None
    stray = bridge.on_reply('announcement', 30.0)
    assert bridge.on_envelope(encode_turn_out('no-such-turn', 'announcement', {})) is None
    assert bridge.finish_audio(stray, {'tts_done': 30.1}) is None
    assert 't3' in bridge._open


def test_apply_brain_stamps_does_not_clobber_voice_stages():
    turn = VoiceTurnLog('t', 'hi')
    turn.mark('speech_end', 5.0)
    apply_brain_stamps(turn, {
        'speech_end': 9,
        'brain_received': 6,
        'llm_first_token': 'later',
        'llm_done': True,
    })
    assert turn.stamps == {'speech_end': 5.0, 'brain_received': 6.0}
