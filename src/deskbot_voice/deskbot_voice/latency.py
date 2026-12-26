"""Per-turn voice latency stopwatch.

Pure bookkeeping shared by voice_node and brain_node. No ROS imports.

Wall-clock stamps use time.time() so the two processes can be compared on
one machine. llm_first_token is the first streamed text fragment.
first_sentence is when that sentence was emitted. The summary prints n/a
when a stamp was never set. end_reason is how the utterance ended
(smart_turn_complete, max_silence, fixed_silence, max_length). The summary
appends it as ``eot``, with the Smart Turn probability and inference time
when the model ran. reply_to_voice is first_sentence -> reply_received when
the brain stamped the sentence (a streamed sentence arrives before
llm_done). Otherwise it is llm_done -> reply_received. A negative gap is
n/a.

/text_in and /text_out stay plain text. The turn id travels beside them:

    /voice/turn_in  {"turn_id", "text"}          just before /text_in
    /voice/turn_out {"turn_id", "text", "timing"} just before /text_out

A streamed reply also publishes /voice/reply_stream. Each message is JSON:

    {"turn_id", "reply_id", "seq", "kind": "sentence", "text", "timing"?}
    {"turn_id", "reply_id", "seq", "kind": "end", "text": <full reply>, "timing"?}

seq starts at 0 for each reply_id. kind "end" follows the sentences and
carries the same full string as /text_out. timing, when present, uses the
brain stamps.
"""

from __future__ import annotations

import json
import threading
import time
import uuid

TURN_IN_TOPIC = '/voice/turn_in'
TURN_OUT_TOPIC = '/voice/turn_out'
LATENCY_TOPIC = '/voice/latency'
REPLY_STREAM_TOPIC = '/voice/reply_stream'
# voice_node -> brain_node. Stop the in-flight streamed reply.
CANCEL_TOPIC = '/voice/cancel'

# Brain stamps copied from /voice/turn_out onto the voice turn.
# llm_start is the moment the model call begins, so brain_wait and
# llm_first_token can be told apart. It is not a public stage name.
# first_sentence is when the brain emitted the first spoken sentence.
BRAIN_STAMPS = (
    'brain_received',
    'llm_start',
    'llm_first_token',
    'first_sentence',
    'llm_done',
)

# (summary label, start stamp, end stamp)
INTERVALS = (
    ('silence_wait', 'last_voice', 'speech_end'),
    ('transcribe', 'speech_end', 'transcript_ready'),
    ('to_brain', 'transcript_ready', 'brain_received'),
    ('brain_wait', 'brain_received', 'llm_start'),
    ('llm_first_token', 'llm_start', 'llm_first_token'),
    ('first_sentence', 'llm_start', 'first_sentence'),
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


def encode_cancel(turn_id: str, reply_id: str = '') -> str:
    """Tell the brain to stop one streamed reply. Empty fields are allowed."""
    return json.dumps(
        {'turn_id': turn_id or '', 'reply_id': reply_id or ''},
        separators=(',', ':'))


def decode_cancel(payload: str) -> dict | None:
    """Return ``{turn_id, reply_id}`` or None when the payload is not a cancel."""
    data = _load_object(payload)
    if data is None:
        return None
    turn_id = data.get('turn_id', '')
    reply_id = data.get('reply_id', '')
    if not isinstance(turn_id, str) or not isinstance(reply_id, str):
        return None
    if 'turn_id' not in data and 'reply_id' not in data:
        return None
    return {'turn_id': turn_id, 'reply_id': reply_id}


class VoiceTurnLog:
    """Stamps for one utterance. mark() keeps the first time for a stage."""

    def __init__(self, turn_id: str, text: str = '') -> None:
        self.turn_id = turn_id or ''
        self.text = text or ''
        self.reply = ''
        # smart_turn_complete, max_silence, fixed_silence, or max_length.
        self.end_reason: str | None = None
        self.eot_probability: float | None = None
        self.eot_infer_ms: int | None = None
        self.stamps: dict[str, float] = {}

    def mark(self, stage: str, when: float | None = None) -> None:
        if stage in self.stamps:
            return
        self.stamps[stage] = time.time() if when is None else float(when)


def _ms(stamps: dict[str, float], start: str, end: str) -> int | None:
    if start not in stamps or end not in stamps:
        return None
    return int(round((stamps[end] - stamps[start]) * 1000.0))


def _reply_to_voice_ms(stamps: dict[str, float]) -> int | None:
    """Delay until voice_node has the reply, or None when that gap is negative.

    Streaming publishes the first sentence before llm_done, so
    llm_done -> reply_received goes negative. Measure from first_sentence
    when the brain recorded it.
    """
    if 'first_sentence' in stamps and 'reply_received' in stamps:
        value = _ms(stamps, 'first_sentence', 'reply_received')
    else:
        value = _ms(stamps, 'llm_done', 'reply_received')
    if value is None or value < 0:
        return None
    return value


def _interval_ms(label: str, start: str, end: str, stamps: dict[str, float]) -> int | None:
    if label == 'reply_to_voice':
        return _reply_to_voice_ms(stamps)
    return _ms(stamps, start, end)


def interval_ms(turn: VoiceTurnLog) -> dict[str, int | None]:
    return {
        label: _interval_ms(label, start, end, turn.stamps)
        for label, start, end in INTERVALS
    }


def _eot_text(turn: VoiceTurnLog) -> str | None:
    if not turn.end_reason:
        return None
    text = str(turn.end_reason)
    if turn.eot_probability is not None:
        text += f' p={float(turn.eot_probability):.2f}'
    if turn.eot_infer_ms is not None:
        text += f' infer={int(turn.eot_infer_ms)}'
    return text


def _show_text(text: str) -> str:
    """One log field: no newlines, no double quotes."""
    collapsed = ' '.join((text or '').split())
    return collapsed.replace('"', "'")


def format_summary(turn: VoiceTurnLog) -> str:
    """One readable line. Missing stages are n/a. end_reason is appended when set."""
    parts = [f'[latency] turn={turn.turn_id or "-"} "{_show_text(turn.text)}"']
    for label, start, end in INTERVALS:
        value = _interval_ms(label, start, end, turn.stamps)
        parts.append(f'{label} {"n/a" if value is None else value}')
    eot = _eot_text(turn)
    if eot:
        parts.append(f'eot {eot}')
    return ' | '.join(parts)


def latency_payload(turn: VoiceTurnLog) -> dict:
    """Same numbers as the summary line, plus the raw stamps."""
    return {
        'turn_id': turn.turn_id,
        'text': turn.text,
        'reply': turn.reply,
        'end_reason': turn.end_reason,
        'eot_probability': turn.eot_probability,
        'eot_infer_ms': turn.eot_infer_ms,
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


def encode_reply_event(
    turn_id: str,
    reply_id: str,
    seq: int,
    kind: str,
    text: str,
    timing: dict | None = None,
) -> str:
    """One /voice/reply_stream message. timing is omitted when it is empty."""
    body: dict = {
        'turn_id': turn_id or '',
        'reply_id': reply_id or '',
        'seq': int(seq),
        'kind': kind,
        'text': text if text is not None else '',
    }
    cleaned = _clean_timing(timing)
    if cleaned:
        body['timing'] = cleaned
    return json.dumps(body, ensure_ascii=False, separators=(',', ':'))


def decode_reply_event(payload: str) -> dict | None:
    """Parse a reply-stream message. None when the payload is not one."""
    data = _load_object(payload)
    if data is None:
        return None
    turn_id = data.get('turn_id', '')
    reply_id = data.get('reply_id', '')
    kind = data.get('kind', '')
    text = data.get('text', '')
    seq = data.get('seq', None)
    if (not isinstance(turn_id, str) or not isinstance(reply_id, str)
            or not isinstance(text, str) or kind not in ('sentence', 'end')):
        return None
    if isinstance(seq, bool) or not isinstance(seq, int):
        return None
    timing = data.get('timing', {})
    if timing is None:
        timing = {}
    if not isinstance(timing, dict):
        return None
    return {
        'turn_id': turn_id,
        'reply_id': reply_id,
        'seq': seq,
        'kind': kind,
        'text': text,
        'timing': _clean_timing(timing),
    }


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


def merge_audio_stamps(accumulated: dict | None, clip: dict | None) -> dict[str, float]:
    """Keep the first sentence's tts_done and first_audio_sent.

    Later clips fill only stamps that are not set yet. turn_complete is not
    inferred here; the caller sets it when the last sentence has been sent.
    """
    merged: dict[str, float] = {}
    for source in (accumulated, clip):
        if not isinstance(source, dict):
            continue
        for key, value in source.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if key == 'turn_complete':
                merged[key] = float(value)
                continue
            merged.setdefault(key, float(value))
    return merged


def plain_reply_to_speak(stream_replies: bool, covered: bool, text: str) -> str | None:
    """The /text_out line to speak, or None when the stream already covers it.

    Streaming off always speaks the plain reply. Streaming on speaks it only
    when no matching end event has been seen, so a reply is never spoken twice.
    """
    cleaned = (text or '').strip()
    if not cleaned:
        return None
    if stream_replies and covered:
        return None
    return cleaned


class StreamAssembler:
    """Release /voice/reply_stream sentences in seq order for one reply_id.

    An end event is not spoken. Its text is remembered so a later /text_out
    of the same reply can be dropped. A seq that arrives early is held until
    the gap in front of it is filled.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next: dict[str, int] = {}
        self._held: dict[str, dict[int, dict]] = {}
        self._covered: set[str] = set()

    def push(self, payload: str) -> tuple[list[str], bool]:
        """Return (sentences now in order, whether this reply's end was released).

        The end text is covered as soon as the end message is seen, so a
        reordered /text_out is not spoken while sentences are still held.
        """
        event = decode_reply_event(payload)
        if event is None:
            return [], False
        with self._lock:
            if event['kind'] == 'end':
                self._covered.add(event['text'].strip())
            key = event['reply_id'] or event['turn_id'] or '_'
            held = self._held.setdefault(key, {})
            if event['seq'] not in held:
                held[event['seq']] = event
            ready: list[str] = []
            ended = False
            nxt = self._next.get(key, 0)
            while nxt in held:
                current = held.pop(nxt)
                nxt += 1
                if current['kind'] == 'sentence':
                    sentence = current['text'].strip()
                    if sentence:
                        ready.append(sentence)
                elif current['kind'] == 'end':
                    ended = True
            self._next[key] = nxt
            if not held and ended:
                self._held.pop(key, None)
            return ready, ended

    def covers(self, text: str) -> bool:
        cleaned = (text or '').strip()
        if not cleaned:
            return False
        with self._lock:
            return cleaned in self._covered


async def play_ordered(queue, speak) -> None:
    """Run speak on each queued item, and never start the next one early.

    A None item stops the worker. sentence 2 cannot start until sentence 1's
    speak coroutine has finished sending.
    """
    while True:
        item = await queue.get()
        try:
            if item is None:
                return
            await speak(item)
        finally:
            queue.task_done()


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
        self.streamed = False
        self.reply_id = ''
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
        self._by_reply: dict[str, SpeechJob] = {}
        self._abandoned_turns: set[str] = set()
        self._abandoned_replies: set[str] = set()

    def abandon(self, turn_id: str = '', reply_id: str = '') -> None:
        """Drop an interrupted turn so its summary cannot attach to a later one.

        A barge-in does not publish a latency line. Late envelopes and stream
        events for these ids are ignored.
        """
        with self._lock:
            if turn_id:
                self._abandoned_turns.add(turn_id)
                self._open.pop(turn_id, None)
            if reply_id:
                self._abandoned_replies.add(reply_id)
            doomed = [
                job for job in self._jobs
                if (reply_id and job.reply_id == reply_id)
                or (turn_id and job.turn is not None and job.turn.turn_id == turn_id)
            ]
            for job in doomed:
                job.logged = True
                if job in self._jobs:
                    self._jobs.remove(job)
                if job.reply_id:
                    self._abandoned_replies.add(job.reply_id)
                    self._by_reply.pop(job.reply_id, None)
            if turn_id:
                self._envelopes = [
                    env for env in self._envelopes if env.get('turn_id') != turn_id
                ]
            self._trim_abandoned()

    def is_abandoned(self, turn_id: str = '', reply_id: str = '') -> bool:
        with self._lock:
            return self._is_abandoned(turn_id, reply_id)

    def _is_abandoned(self, turn_id: str = '', reply_id: str = '') -> bool:
        if turn_id and turn_id in self._abandoned_turns:
            return True
        return bool(reply_id and reply_id in self._abandoned_replies)

    def _trim_abandoned(self) -> None:
        if len(self._abandoned_turns) > 64:
            self._abandoned_turns = set(list(self._abandoned_turns)[-64:])
        if len(self._abandoned_replies) > 64:
            self._abandoned_replies = set(list(self._abandoned_replies)[-64:])

    def open_turn(self, turn: VoiceTurnLog) -> None:
        if not turn.turn_id:
            return
        with self._lock:
            self._open[turn.turn_id] = turn

    def on_reply(self, text: str, received_at: float) -> SpeechJob:
        """Register a plain reply. The returned job is what TTS finishes."""
        spoken = (text or '').strip()
        with self._lock:
            existing = self._stream_job_for_text(spoken)
            if existing is not None:
                return existing
            job = SpeechJob(spoken, received_at)
            env = self._pop_envelope(spoken)
            if env is not None:
                self._bind(job, env)
            else:
                self._jobs.append(job)
        return job

    def note_stream_sentence(
        self,
        reply_id: str,
        turn_id: str,
        received_at: float,
        timing: dict | None = None,
    ) -> None:
        """Record the first streamed sentence as reply_received for its turn."""
        if not reply_id:
            return
        with self._lock:
            if self._is_abandoned(turn_id, reply_id):
                if turn_id:
                    self._abandoned_turns.add(turn_id)
                self._abandoned_replies.add(reply_id)
                return
            job = self._by_reply.get(reply_id)
            if job is None:
                job = SpeechJob('', received_at)
                job.streamed = True
                job.reply_id = reply_id
                self._by_reply[reply_id] = job
                self._jobs.append(job)
            self._attach_stream_turn(job, turn_id, timing)

    def note_stream_end(
        self,
        reply_id: str,
        turn_id: str,
        text: str,
        timing: dict | None = None,
    ) -> VoiceTurnLog | None:
        """Store the full reply. Returns the turn if its audio already finished."""
        spoken = (text or '').strip()
        if not reply_id:
            return None
        with self._lock:
            if self._is_abandoned(turn_id, reply_id):
                if turn_id:
                    self._abandoned_turns.add(turn_id)
                self._abandoned_replies.add(reply_id)
                return None
            job = self._by_reply.get(reply_id)
            if job is None:
                job = SpeechJob(spoken, time.time())
                job.streamed = True
                job.reply_id = reply_id
                self._by_reply[reply_id] = job
                self._jobs.append(job)
            job.text = spoken
            self._attach_stream_turn(job, turn_id, timing)
            if job.turn is not None and spoken:
                job.turn.reply = spoken
            if job.turn is None:
                job.settled = True
            env = self._pop_envelope(spoken)
            if env is not None:
                if not job.settled:
                    self._bind(job, env)
                elif job.turn is not None:
                    apply_brain_stamps(job.turn, env.get('timing'))
            return self._maybe_done(job)

    def add_stream_audio(self, reply_id: str, stamps: dict | None) -> None:
        """Merge clip stamps. The first sentence's send time is kept."""
        if not reply_id:
            return
        with self._lock:
            job = self._by_reply.get(reply_id)
            if job is None:
                return
            job.audio_stamps = merge_audio_stamps(job.audio_stamps, stamps)

    def complete_stream(self, reply_id: str, turn_complete: float | None = None) -> VoiceTurnLog | None:
        """The last sentence has been sent. Log the turn when it is settled."""
        if not reply_id:
            return None
        with self._lock:
            if self._is_abandoned('', reply_id):
                return None
            job = self._by_reply.get(reply_id)
            if job is None:
                return None
            if turn_complete is not None and 'first_audio_sent' in job.audio_stamps:
                job.audio_stamps.setdefault('turn_complete', float(turn_complete))
            job.audio_done = True
            return self._maybe_done(job)

    def on_envelope(self, payload: str) -> VoiceTurnLog | None:
        """Note a turn_out. Returns a turn whose audio already finished."""
        env = decode_turn_out(payload)
        if env is None:
            return None
        with self._lock:
            if self._is_abandoned(env.get('turn_id') or '', ''):
                return None
            spoken = env['text'].strip()
            for job in self._jobs:
                if not job.text or job.text != spoken:
                    continue
                if not job.settled:
                    self._bind(job, env)
                    return self._maybe_done(job)
                if job.streamed and job.turn is not None:
                    apply_brain_stamps(job.turn, env.get('timing'))
                    if not job.turn.reply:
                        job.turn.reply = spoken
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

    def _stream_job_for_text(self, spoken: str) -> SpeechJob | None:
        if not spoken:
            return None
        for job in self._jobs:
            if job.streamed and job.text == spoken:
                return job
        return None

    def _attach_stream_turn(self, job: SpeechJob, turn_id: str, timing: dict | None) -> None:
        if not turn_id:
            return
        turn = self._open.get(turn_id)
        if turn is None:
            return
        apply_brain_stamps(turn, timing)
        turn.mark('reply_received', job.received_at)
        if job.text:
            turn.reply = job.text
        job.turn = turn
        job.settled = True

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
        if job.reply_id:
            self._by_reply.pop(job.reply_id, None)
        turn = job.turn
        if turn is None:
            return None
        for stage, when in job.audio_stamps.items():
            turn.mark(stage, when)
        self._open.pop(turn.turn_id, None)
        return turn
