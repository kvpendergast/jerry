"""Per-turn voice latency stopwatch.

Pure bookkeeping shared by voice_node and brain_node. No ROS imports.

Wall-clock stamps use time.time() so the two processes can be compared on
one machine. llm_first_token stays unset when the brain's non-streaming
model call cannot see a token boundary; the summary prints n/a for it.
end_reason is reserved for a later end-of-turn detector and is omitted
from the summary until something sets it.

/text_in and /text_out stay plain text. The turn id travels beside them:

    /voice/turn_in  {"turn_id", "text"}          just before /text_in
    /voice/turn_out {"turn_id", "text", "timing"} just before /text_out
"""

from __future__ import annotations

import json
import threading
import time
import uuid

TURN_IN_TOPIC = '/voice/turn_in'
TURN_OUT_TOPIC = '/voice/turn_out'
LATENCY_TOPIC = '/voice/latency'

# Brain stamps copied from /voice/turn_out onto the voice turn.
# llm_start is the moment the model call begins, so brain_wait and
# llm_first_token can be told apart. It is not a public stage name.
BRAIN_STAMPS = ('brain_received', 'llm_start', 'llm_first_token', 'llm_done')

# (summary label, start stamp, end stamp)
INTERVALS = (
    ('silence_wait', 'last_voice', 'speech_end'),
    ('transcribe', 'speech_end', 'transcript_ready'),
    ('to_brain', 'transcript_ready', 'brain_received'),
    ('brain_wait', 'brain_received', 'llm_start'),
    ('llm_first_token', 'llm_start', 'llm_first_token'),
    ('llm_total', 'llm_start', 'llm_done'),
    ('reply_to_voice', 'llm_done', 'reply_received'),
    ('tts', 'reply_received', 'tts_done'),
    ('send', 'tts_done', 'first_audio_sent'),
    ('speech_end->first_audio', 'speech_end', 'first_audio_sent'),
    ('last_voice->first_audio', 'last_voice', 'first_audio_sent'),
)

_ENVELOPE_LIMIT = 32


def new_turn_id() -> str:
    """Short id. Unique enough for turns in flight, readable in a log line."""
    return uuid.uuid4().hex[:8]


class VoiceTurnLog:
    """Stamps for one utterance. mark() keeps the first time for a stage."""

    def __init__(self, turn_id: str, text: str = '') -> None:
        self.turn_id = turn_id or ''
        self.text = text or ''
        self.reply = ''
        # Set by a later end-of-turn detector (silence, smart-turn, ...).
        self.end_reason: str | None = None
        self.stamps: dict[str, float] = {}

    def mark(self, stage: str, when: float | None = None) -> None:
        if stage in self.stamps:
            return
        self.stamps[stage] = time.time() if when is None else float(when)


def _ms(stamps: dict[str, float], start: str, end: str) -> int | None:
    if start not in stamps or end not in stamps:
        return None
    return int(round((stamps[end] - stamps[start]) * 1000.0))


def interval_ms(turn: VoiceTurnLog) -> dict[str, int | None]:
    return {label: _ms(turn.stamps, start, end) for label, start, end in INTERVALS}


def _show_text(text: str) -> str:
    """One log field: no newlines, no double quotes."""
    collapsed = ' '.join((text or '').split())
    return collapsed.replace('"', "'")


def format_summary(turn: VoiceTurnLog) -> str:
    """One readable line. Missing stages are n/a. end_reason is appended when set."""
    parts = [f'[latency] turn={turn.turn_id or "-"} "{_show_text(turn.text)}"']
    for label, start, end in INTERVALS:
        value = _ms(turn.stamps, start, end)
        parts.append(f'{label} {"n/a" if value is None else value}')
    if turn.end_reason:
        parts.append(f'eot {turn.end_reason}')
    return ' | '.join(parts)


def latency_payload(turn: VoiceTurnLog) -> dict:
    """Same numbers as the summary line, plus the raw stamps."""
    return {
        'turn_id': turn.turn_id,
        'text': turn.text,
        'reply': turn.reply,
        'end_reason': turn.end_reason,
        'intervals_ms': interval_ms(turn),
        'stamps': {key: float(value) for key, value in turn.stamps.items()},
    }


def encode_latency(turn: VoiceTurnLog) -> str:
    return json.dumps(latency_payload(turn), separators=(',', ':'))


def encode_turn_in(turn_id: str, text: str) -> str:
    return json.dumps(
        {'turn_id': turn_id or '', 'text': text if text is not None else ''},
        ensure_ascii=False,
        separators=(',', ':'),
    )


def decode_turn_in(payload: str) -> dict | None:
    data = _load_object(payload)
    if data is None:
        return None
    turn_id = data.get('turn_id', '')
    text = data.get('text', '')
    if not isinstance(turn_id, str) or not isinstance(text, str):
        return None
    return {'turn_id': turn_id, 'text': text}


def _clean_timing(timing: object) -> dict[str, float]:
    if not isinstance(timing, dict):
        return {}
    cleaned: dict[str, float] = {}
    for key in BRAIN_STAMPS:
        value = timing.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        cleaned[key] = float(value)
    return cleaned


def encode_turn_out(turn_id: str, text: str, timing: dict | None = None) -> str:
    body = {
        'turn_id': turn_id or '',
        'text': text if text is not None else '',
        'timing': _clean_timing(timing),
    }
    return json.dumps(body, ensure_ascii=False, separators=(',', ':'))


def decode_turn_out(payload: str) -> dict | None:
    data = _load_object(payload)
    if data is None:
        return None
    turn_id = data.get('turn_id', '')
    text = data.get('text', '')
    if not isinstance(turn_id, str) or not isinstance(text, str):
        return None
    timing = data.get('timing', {})
    if timing is None:
        timing = {}
    if not isinstance(timing, dict):
        return None
    return {'turn_id': turn_id, 'text': text, 'timing': _clean_timing(timing)}


def _load_object(payload: str) -> dict | None:
    if not isinstance(payload, str):
        return None
    try:
        data = json.loads(payload)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def apply_brain_stamps(turn: VoiceTurnLog, timing: dict | None) -> None:
    """Copy brain stamps onto a voice turn. Voice-side stamps are left alone."""
    for key, value in _clean_timing(timing).items():
        turn.mark(key, value)


class TurnMatcher:
    """Match /voice/turn_in envelopes to a later /text_in with the same text.

    Publish order on one connection usually delivers the envelope first.
    Matching is by exact text, oldest envelope first, so a reordering or a
    line typed on the terminal (no envelope) falls back to an empty id.
    """

    def __init__(self, limit: int = _ENVELOPE_LIMIT) -> None:
        self._pending: list[dict] = []
        self._limit = limit
        self._lock = threading.Lock()

    def note_turn_in(self, payload: str) -> bool:
        env = decode_turn_in(payload)
        if env is None or not env['turn_id']:
            return False
        with self._lock:
            self._pending.append(env)
            if len(self._pending) > self._limit:
                del self._pending[: len(self._pending) - self._limit]
        return True

    def take_for_text(self, text: str) -> str:
        with self._lock:
            for index, env in enumerate(self._pending):
                if env['text'] == text:
                    self._pending.pop(index)
                    return env['turn_id']
        return ''


class SpeechJob:
    """One plain /text_out that may belong to an open voice turn."""

    def __init__(self, text: str, received_at: float) -> None:
        self.text = text
        self.received_at = received_at
        self.turn: VoiceTurnLog | None = None
        self.settled = False
        self.audio_done = False
        self.logged = False
        self.audio_stamps: dict[str, float] = {}


class ReplyJobs:
    """Pair /voice/turn_out with the plain /text_out that follows it.

    A reply the brain publishes on its own (attention status, terminal chat)
    has an empty or unknown turn id. It is spoken and does not close a
    voice turn.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: dict[str, VoiceTurnLog] = {}
        self._envelopes: list[dict] = []
        self._jobs: list[SpeechJob] = []

    def open_turn(self, turn: VoiceTurnLog) -> None:
        if not turn.turn_id:
            return
        with self._lock:
            self._open[turn.turn_id] = turn

    def on_reply(self, text: str, received_at: float) -> SpeechJob:
        """Register a plain reply. The returned job is what TTS finishes."""
        spoken = (text or '').strip()
        job = SpeechJob(spoken, received_at)
        with self._lock:
            env = self._pop_envelope(spoken)
            if env is not None:
                self._bind(job, env)
            else:
                self._jobs.append(job)
        return job

    def on_envelope(self, payload: str) -> VoiceTurnLog | None:
        """Note a turn_out. Returns a turn whose audio already finished."""
        env = decode_turn_out(payload)
        if env is None:
            return None
        with self._lock:
            for job in self._jobs:
                if not job.settled and job.text == env['text'].strip():
                    self._bind(job, env)
                    return self._maybe_done(job)
            self._envelopes.append(env)
            if len(self._envelopes) > _ENVELOPE_LIMIT:
                del self._envelopes[: len(self._envelopes) - _ENVELOPE_LIMIT]
        return None

    def finish_audio(self, job: SpeechJob | None, audio_stamps: dict | None) -> VoiceTurnLog | None:
        """Record TTS/send stamps. Returns the turn when it is ready to log."""
        if job is None:
            return None
        with self._lock:
            for stage, when in (audio_stamps or {}).items():
                if isinstance(when, bool) or not isinstance(when, (int, float)):
                    continue
                job.audio_stamps.setdefault(stage, float(when))
            job.audio_done = True
            return self._maybe_done(job)

    def _pop_envelope(self, spoken: str) -> dict | None:
        for index, env in enumerate(self._envelopes):
            if env['text'].strip() == spoken:
                return self._envelopes.pop(index)
        return None

    def _bind(self, job: SpeechJob, env: dict) -> None:
        job.settled = True
        turn_id = env.get('turn_id') or ''
        turn = self._open.get(turn_id) if turn_id else None
        if turn is None:
            job.turn = None
            return
        apply_brain_stamps(turn, env.get('timing'))
        turn.reply = env.get('text') or job.text
        turn.mark('reply_received', job.received_at)
        job.turn = turn

    def _maybe_done(self, job: SpeechJob) -> VoiceTurnLog | None:
        if job.logged or not job.audio_done or not job.settled:
            return None
        job.logged = True
        if job in self._jobs:
            self._jobs.remove(job)
        turn = job.turn
        if turn is None:
            return None
        for stage, when in job.audio_stamps.items():
            turn.mark(stage, when)
        self._open.pop(turn.turn_id, None)
        return turn
