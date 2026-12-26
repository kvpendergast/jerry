"""Barge-in: the user starts talking while Jerry is still speaking a reply.

The Mac client and voice_node share one small JSON text protocol on the
same WebSocket as the binary audio frames. Old clients ignore text frames,
so a server that sends these messages still works with the previous
half-duplex client.

Server -> client (text):

    {"type": "reply_start"}   before the first WAV of a reply
    {"type": "reply_end"}     after the last WAV of that reply has been sent
    {"type": "stop"}          barge-in accepted; stop playback and drop queued WAVs

Client -> server (text):

    {"type": "barge_in"}      the client heard sustained speech over the reply

Mic audio stays 16 kHz mono int16, 512 samples per binary frame. Reply audio
stays a complete WAV per binary frame. The server also treats sustained
Silero speech during a reply as a barge-in, so a client that only forwards
loud mic frames (and never sends the JSON) still interrupts.

A barged-in turn is abandoned. Its latency summary is not published and
cannot pick up stamps from the next turn. History on the brain stores the
sentences that were actually published, not the rest of the model stream.
"""

from __future__ import annotations

import json

SERVER_EVENTS = ('reply_start', 'reply_end', 'stop')
CLIENT_BARGE = 'barge_in'

# 32 ms frames. 200 ms of speech is the 7th frame (224 ms); 6 frames are 192 ms.
DEFAULT_MIN_SPEECH_MS = 200.0
DEFAULT_PLAYBACK_TAIL_MS = 400.0
CHUNK_S = 0.032


class BargeDecision:
    """One accepted barge-in. Later calls for the same reply return nothing."""

    def __init__(self, turn_id: str, reply_id: str, source: str) -> None:
        self.turn_id = turn_id
        self.reply_id = reply_id
        self.source = source

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BargeDecision):
            return NotImplemented
        return (self.turn_id, self.reply_id, self.source) == (
            other.turn_id, other.reply_id, other.source)


def encode_server_event(kind: str) -> str:
    """One server text frame. ``kind`` is reply_start, reply_end, or stop."""
    if kind not in SERVER_EVENTS:
        raise ValueError(f'unknown server event {kind!r}')
    return json.dumps({'type': kind}, separators=(',', ':'))


def decode_client_event(payload: str) -> str | None:
    """Return ``barge_in`` or None. Binary frames are not events."""
    try:
        data = json.loads(payload)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    kind = data.get('type')
    if kind == CLIENT_BARGE:
        return CLIENT_BARGE
    return None


def wav_duration_s(wav_bytes: bytes) -> float:
    """Playback length of a WAV payload. 0 when the header cannot be read."""
    import io
    import wave
    try:
        with wave.open(io.BytesIO(wav_bytes), 'rb') as wav_file:
            rate = wav_file.getframerate() or 1
            return wav_file.getnframes() / float(rate)
    except (wave.Error, EOFError):
        return 0.0


class ReplyGate:
    """Which reply may still be spoken, and when incoming speech is a barge-in.

    A window opens when an utterance is sent to the brain. It stays open
    while the reply is generating, queued, or recently sent and still
    playing (WAV duration plus ``playback_tail_ms``). Speech in that window
    has to last ``min_speech_ms`` before it counts. ``enabled`` false ignores
    barge-ins and never drops audio.
    """

    def __init__(
        self,
        enabled: bool = True,
        min_speech_ms: float = DEFAULT_MIN_SPEECH_MS,
        playback_tail_ms: float = DEFAULT_PLAYBACK_TAIL_MS,
        chunk_s: float = CHUNK_S,
    ) -> None:
        self.enabled = bool(enabled)
        self.min_speech_s = max(0.0, float(min_speech_ms) / 1000.0)
        self.tail_s = max(0.0, float(playback_tail_ms) / 1000.0)
        self.chunk_s = float(chunk_s)
        self._epoch = 0
        self._turn_id = ''
        self._reply_id = ''
        self._generating = False
        # No reply has been opened. 0 would look like playback until the tail.
        self._play_until = float('-inf')
        self._speech_s = 0.0
        self._fired = False
        self._started: set[str] = set()
        self._cancelled_epochs: set[int] = set()
        self._reply_epoch: dict[str, int] = {}
        self._turn_epoch: dict[str, int] = {}
        self._ignored_plain: set[str] = set()

    @property
    def fired(self) -> bool:
        """True after a barge-in until the next user window opens."""
        return self._fired

    def open_window(self, turn_id: str, now: float) -> None:
        """A new user utterance was handed to the brain. A reply is pending."""
        self._epoch += 1
        self._turn_id = turn_id or ''
        self._reply_id = ''
        self._generating = True
        self._play_until = float(now)
        self._speech_s = 0.0
        self._fired = False
        if self._turn_id:
            self._turn_epoch[self._turn_id] = self._epoch
        self._trim()

    def pending(self, now: float) -> bool:
        """True while this client should treat incoming speech as a possible barge-in."""
        if not self.enabled or self._fired:
            return False
        if self._generating:
            return True
        return float(now) < self._play_until + self.tail_s

    def bind(self, reply_id: str, turn_id: str) -> None:
        epoch = self._epoch
        if turn_id and turn_id in self._turn_epoch:
            epoch = self._turn_epoch[turn_id]
        elif reply_id and reply_id in self._reply_epoch:
            epoch = self._reply_epoch[reply_id]
        if turn_id:
            self._turn_epoch.setdefault(turn_id, epoch)
        if reply_id:
            self._reply_epoch.setdefault(reply_id, epoch)
            if epoch == self._epoch and not self._fired:
                self._reply_id = reply_id
                if turn_id:
                    self._turn_id = turn_id

    def drops(self, reply_id: str = '', turn_id: str = '') -> bool:
        """True when this item belongs to a reply that barge-in already stopped."""
        if not self.enabled:
            return False
        epoch = None
        if reply_id and reply_id in self._reply_epoch:
            epoch = self._reply_epoch[reply_id]
        elif turn_id and turn_id in self._turn_epoch:
            epoch = self._turn_epoch[turn_id]
        elif self._fired:
            return True
        return epoch is not None and epoch in self._cancelled_epochs

    def observe_event(self, turn_id: str, reply_id: str, text: str, kind: str) -> bool:
        """Bind a reply-stream event. True means do not speak it.

        An end event's text is remembered so the matching /text_out is not
        spoken a second time.
        """
        self.bind(reply_id or '', turn_id or '')
        dropped = self.drops(reply_id or '', turn_id or '')
        if dropped and kind == 'end':
            self.ignore_plain(text)
        return dropped

    def request(self, now: float, source: str) -> BargeDecision | None:
        """Accept one barge-in for the open reply. None when nothing is active."""
        if not self.pending(now):
            return None
        epoch = self._epoch
        self._cancelled_epochs.add(epoch)
        self._fired = True
        self._generating = False
        self._play_until = float(now)
        self._speech_s = 0.0
        if self._turn_id:
            self._turn_epoch[self._turn_id] = epoch
        if self._reply_id:
            self._reply_epoch[self._reply_id] = epoch
        self._trim()
        return BargeDecision(self._turn_id, self._reply_id, source)

    def observe(self, prob: float, now: float, vad_threshold: float) -> BargeDecision | None:
        """Feed one VAD probability. Fires once speech crosses ``min_speech_ms``."""
        if not self.pending(now):
            self._speech_s = 0.0
            return None
        if prob > vad_threshold:
            self._speech_s += self.chunk_s
        else:
            self._speech_s = 0.0
            return None
        if self._speech_s + 1e-9 >= self.min_speech_s:
            return self.request(now, 'vad')
        return None

    def client_barge(self, now: float) -> BargeDecision | None:
        """The client already required sustained loud speech. Honor it once."""
        return self.request(now, 'client')

    def begin_wav(self, reply_id: str, turn_id: str) -> str:
        """``drop``, ``first`` (send reply_start), or ``more``."""
        self.bind(reply_id, turn_id)
        if self.drops(reply_id, turn_id):
            return 'drop'
        key = reply_id or f'plain-{self._epoch}'
        if key not in self._started:
            self._started.add(key)
            return 'first'
        return 'more'

    def note_audio(self, duration_s: float, now: float) -> None:
        """Extend the estimated moment the client finishes playing."""
        if self._fired:
            return
        start = max(float(now), self._play_until)
        self._play_until = start + max(0.0, float(duration_s))

    def note_send_complete(self) -> None:
        """The last WAV of this reply has been sent. Playback may still be going."""
        if self._fired:
            return
        self._generating = False

    def ignore_plain(self, text: str) -> None:
        cleaned = (text or '').strip()
        if cleaned:
            self._ignored_plain.add(cleaned)
            self._trim()

    def suppresses_plain(self, text: str) -> bool:
        """True when /text_out is the reply a barge-in already stopped."""
        if not self.enabled:
            return False
        cleaned = (text or '').strip()
        if cleaned in self._ignored_plain:
            return True
        return self._fired

    def _trim(self) -> None:
        if len(self._reply_epoch) > 64:
            for key in list(self._reply_epoch)[: len(self._reply_epoch) - 64]:
                self._reply_epoch.pop(key, None)
        if len(self._turn_epoch) > 64:
            for key in list(self._turn_epoch)[: len(self._turn_epoch) - 64]:
                self._turn_epoch.pop(key, None)
        if len(self._ignored_plain) > 64:
            self._ignored_plain = set(list(self._ignored_plain)[-64:])
        if len(self._cancelled_epochs) > 64:
            self._cancelled_epochs = set(sorted(self._cancelled_epochs)[-64:])
        if len(self._started) > 64:
            self._started = set(list(self._started)[-64:])


class Feed:
    """One mic frame after the segmenter and the barge gate."""

    def __init__(self, clip, event, barge: BargeDecision | None, discard: bool) -> None:
        self.clip = clip
        self.event = event
        self.barge = barge
        self.discard = discard


class MicSession:
    """Per-connection VAD frames in, utterance ends and barge decisions out.

    Speech that starts while a reply is pending and never reaches
    ``min_speech_ms`` is discarded, so a click does not become a new turn.
    Speech that does trip the gate stays in the segmenter and is transcribed
    when the utterance ends.
    """

    def __init__(self, segmenter, gate: ReplyGate, vad_threshold: float = 0.5) -> None:
        self.segmenter = segmenter
        self.gate = gate
        self.vad_threshold = vad_threshold
        self._overlap = False

    def feed(self, audio_f32, prob: float, now: float) -> Feed:
        _clip, event = self.segmenter.feed(audio_f32, prob)
        # Re-read: feed returns the clip only on end. Keep that object.
        if event == 'start' and self.gate.pending(now):
            self._overlap = True
        barge = self.gate.observe(prob, now, self.vad_threshold)
        if barge is not None:
            self._overlap = True
        discard = False
        if event == 'end':
            discard = self._overlap and not self.gate.fired
            self._overlap = False
        return Feed(_clip, event, barge, discard)


def utterance_text(feed: Feed, transcribe) -> str:
    """Transcript to publish, or '' when this end is silence, noise, or empty."""
    if feed.event != 'end' or feed.discard or feed.clip is None:
        return ''
    return (transcribe(feed.clip) or '').strip()
