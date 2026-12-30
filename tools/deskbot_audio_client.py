#!/usr/bin/env python3
"""Deskbot audio client: stream the Mac mic to the voice server and play replies.

The server URL is read from DESKBOT_SERVER_URL (for example
ws://<gaming-pc-host>:8765). Override it with --url, or with a positional
URL for older command lines. --url wins, then the positional URL, then
DESKBOT_SERVER_URL. Needs only sounddevice, numpy, and websockets (the Mac
venv ~/.deskbot-audio-venv has them).

Protocol
--------
Binary frames are unchanged. Mic audio is 16 kHz mono int16, 512 samples
(1024 bytes) per frame. Each reply utterance is one complete WAV per binary
message. Text frames are JSON objects with a ``type`` field. An old client
ignores text, and this client still plays a server that sends only WAVs.

Server -> client:

    {"type": "reply_start"}  before the first WAV of a reply
    {"type": "reply_end"}    after the last WAV of that reply has been sent
    {"type": "stop"}         barge-in accepted; stop playback and drop the queue

Client -> server:

    {"type": "barge_in"}     sustained speech while Jerry is speaking

``reply_start`` through ``reply_end`` is one reply, including the gaps
between streamed sentences. Without those markers (the old server), each
WAV is its own reply and playback ends when that WAV ends.

Barge-in
--------
On by default. Turn it off with --no-barge-in or DESKBOT_BARGE_IN=0, which
restores the old half-duplex client: mic frames are dropped while a WAV
plays, then the mic queue is drained after a 0.25 s tail.

While a reply is playing, and for a short tail after it, frames quieter
than the threshold are not forwarded. The threshold is --barge-threshold
(a linear RMS in 0..1, or a negative dBFS value such as -20 or -20dB),
raised to the recent echo floor times --barge-margin when that is higher.
The echo floor is the mic level just before playback, updated only by
frames that stay under the threshold, so a real voice does not train it.
--barge-ms of consecutive loud frames (default 192, about six 32 ms frames)
declares a barge-in, so a click or a cough does not. Playback stops within
about one poll (20 ms), queued WAVs are dropped, {"type": "barge_in"} is
sent, and a short pre-roll of the frames that crossed the threshold is
forwarded so the new utterance is transcribed from its start.

The Mac's built-in speakers and mic can echo. If Jerry's own voice trips
the gate, raise --barge-threshold or disable barge-in here and on
voice_node (barge_in:=false).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import io
import json
import os
import sys
import time
import wave

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512  # 1024 bytes of int16 mono
CHUNK_S = CHUNK_SAMPLES / SAMPLE_RATE
HALF_DUPLEX_TAIL_S = 0.25
DEFAULT_THRESHOLD = 0.08
DEFAULT_BARGE_MS = 192.0
DEFAULT_MARGIN = 2.5
DEFAULT_TAIL_S = 0.25
DEFAULT_PREROLL = 8
DEFAULT_GAP_S = 0.6

_OFF = ('0', 'false', 'no', 'off')


def barge_enabled_from_env(no_flag: bool = False) -> bool:
    """False when --no-barge-in is set or DESKBOT_BARGE_IN is 0/false/no/off."""
    if no_flag:
        return False
    return os.environ.get('DESKBOT_BARGE_IN', '1').strip().lower() not in _OFF


def parse_level(value) -> float:
    """RMS in (0, 1], or a negative dBFS number (``-20`` or ``-20dB``)."""
    text = str(value).strip().lower().replace('dbfs', 'db')
    if text.endswith('db'):
        return _db_to_rms(float(text[:-2]))
    level = float(text)
    if level <= 0:
        return _db_to_rms(level)
    if level > 1:
        raise ValueError('RMS threshold must be in (0, 1], or a negative dBFS value')
    return level


def _db_to_rms(db: float) -> float:
    rms = float(10 ** (db / 20.0))
    if rms <= 0 or rms > 1:
        raise ValueError(f'dBFS {db} is outside the int16 full scale')
    return rms


def chunks_for_ms(ms: float, chunk_s: float = CHUNK_S) -> int:
    return max(1, int(round(float(ms) / (chunk_s * 1000.0))))


def pcm_rms(data: bytes) -> float:
    """Linear RMS of one int16 frame, 0..1 of full scale."""
    if not data:
        return 0.0
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)) / 32768.0)


def decode_event(message: str) -> str | None:
    """Return the ``type`` of a server text frame, or None."""
    try:
        data = json.loads(message)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    kind = data.get('type')
    if kind in ('reply_start', 'reply_end', 'stop'):
        return kind
    return None


def encode_barge_in() -> str:
    return json.dumps({'type': 'barge_in'}, separators=(',', ':'))


def decode_wav(wav_bytes: bytes):
    """Return (int16 samples, sample rate) for playback."""
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wav_file:
        rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        frames = wav_file.readframes(wav_file.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels)
    return samples, rate


class MicAction:
    """What to send after one mic frame. ``forward`` is in capture order."""

    def __init__(self, forward: list[bytes], barge: bool) -> None:
        self.forward = forward
        self.barge = barge


class EchoGate:
    """Forward mic frames, but hold quiet echo while Jerry is playing.

    ``set_playing(True)`` freezes the ambient level as the echo floor.
    A frame is loud when its RMS is at least the configured threshold and
    at least ``echo_floor * margin``. ``consecutive`` loud frames in a row
    declare a barge-in and return the pre-roll, which includes those frames.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        margin: float = DEFAULT_MARGIN,
        consecutive: int = 6,
        pre_roll: int = DEFAULT_PREROLL,
        tail_s: float = DEFAULT_TAIL_S,
    ) -> None:
        self.threshold = float(threshold)
        self.margin = float(margin)
        self.consecutive = max(1, int(consecutive))
        self.tail_s = float(tail_s)
        self._pre: collections.deque[bytes] = collections.deque(maxlen=max(1, int(pre_roll)))
        self._playing_until = 0.0
        self._ambient = 0.0
        self._echo = 0.0
        self._loud_run = 0

    def playing(self, now: float) -> bool:
        return float(now) < self._playing_until

    def set_playing(self, playing: bool, now: float, tail: bool = True) -> None:
        if playing:
            self._playing_until = float(now) + 3600.0
            self._echo = self._ambient
            self._loud_run = 0
            return
        extra = self.tail_s if tail else 0.0
        self._playing_until = float(now) + extra
        self._loud_run = 0

    def limit(self) -> float:
        return max(self.threshold, self._echo * self.margin)

    def feed(self, chunk: bytes, now: float) -> MicAction:
        rms = pcm_rms(chunk)
        now = float(now)
        if not self.playing(now):
            self._ambient = _ema(self._ambient, rms, 0.05)
            self._loud_run = 0
            self._pre.append(chunk)
            return MicAction([chunk], False)
        limit = self.limit()
        self._pre.append(chunk)
        if rms < limit:
            self._echo = _ema(self._echo, rms, 0.2)
            self._loud_run = 0
            return MicAction([], False)
        self._loud_run += 1
        if self._loud_run < self.consecutive:
            return MicAction([], False)
        forwarded = list(self._pre)
        self._pre.clear()
        self._loud_run = 0
        self._playing_until = now
        return MicAction(forwarded, True)


def _ema(previous: float, sample: float, alpha: float) -> float:
    if previous <= 0:
        return sample
    return (1.0 - alpha) * previous + alpha * sample


class SpeakingTracker:
    """Whether Jerry is in a reply, from markers plus local playback.

    ``reply_start`` (or the first unmarked WAV) opens it. ``reply_end``
    closes it once queued playback has drained. A local barge or ``stop``
    drops the queue immediately. Until ``reply_end``, later WAVs of a
    marked reply are discarded after a barge. An unmarked (old server) reply
    stops discarding after ``gap_s`` with nothing new to play.
    """

    def __init__(self, gap_s: float = DEFAULT_GAP_S) -> None:
        self.gap_s = float(gap_s)
        self.marked = False
        self.end_received = False
        self.queued = 0
        self.playing = False
        self.dropping = False
        self.active = False
        self.idle_since: float | None = None

    def holds_gate(self) -> bool:
        return self.active and not self.dropping

    def on_reply_start(self) -> None:
        self.marked = True
        self.end_received = False
        self.dropping = False
        self.active = True
        self.idle_since = None

    def on_wav(self) -> bool:
        """True when this WAV should be queued. False when it is dropped."""
        if self.dropping:
            return False
        self.queued += 1
        self.active = True
        self.idle_since = None
        return True

    def on_play_start(self) -> None:
        self.playing = True
        self.active = True

    def on_play_done(self) -> bool:
        """True when the reply is fully done (markers and playback)."""
        self.playing = False
        self.queued = max(0, self.queued - 1)
        if self.playing or self.queued > 0:
            return False
        if self.marked and not self.end_received:
            return False
        self._idle()
        return True

    def on_reply_end(self) -> bool:
        self.end_received = True
        self.marked = True
        if self.playing or self.queued > 0:
            return False
        self._idle()
        return True

    def on_stop(self) -> None:
        self.queued = 0
        self.playing = False
        self.dropping = False
        self.end_received = False
        self.marked = False
        self.active = False
        self.idle_since = None

    def on_local_barge(self, now: float) -> None:
        self.queued = 0
        self.playing = False
        self.dropping = True
        self.active = False
        self.idle_since = float(now)

    def notice(self, now: float) -> None:
        if not self.dropping or self.marked or self.idle_since is None:
            return
        if float(now) - self.idle_since >= self.gap_s:
            self.dropping = False
            self.idle_since = None

    def _idle(self) -> None:
        self.active = False
        self.dropping = False
        self.marked = False
        self.end_received = False
        self.queued = 0
        self.playing = False
        self.idle_since = None


class ClientLogic:
    """Barge-in and half-duplex decisions. No audio device and no network."""

    def __init__(
        self,
        barge_in: bool = True,
        threshold: float = DEFAULT_THRESHOLD,
        margin: float = DEFAULT_MARGIN,
        barge_ms: float = DEFAULT_BARGE_MS,
        tail_s: float = DEFAULT_TAIL_S,
        pre_roll: int = DEFAULT_PREROLL,
        gap_s: float = DEFAULT_GAP_S,
    ) -> None:
        self.barge_in = bool(barge_in)
        self.gate = EchoGate(
            threshold=threshold,
            margin=margin,
            consecutive=chunks_for_ms(barge_ms),
            pre_roll=max(pre_roll, chunks_for_ms(barge_ms)),
            tail_s=tail_s,
        )
        self.speaking = SpeakingTracker(gap_s=gap_s)
        self.blocked = False  # half-duplex: drop mic until the post-play drain
        self.stop_playback = False

    def on_server_text(self, kind: str, now: float) -> list[str]:
        """Apply one server event. Actions include ``stop_playback``."""
        actions: list[str] = []
        if kind == 'reply_start':
            self.speaking.on_reply_start()
            self.stop_playback = False
            self._sync_gate(now)
        elif kind == 'reply_end':
            if self.speaking.on_reply_end():
                self._sync_gate(now, tail=True)
        elif kind == 'stop':
            self.speaking.on_stop()
            self.stop_playback = True
            self.blocked = False
            if self.barge_in:
                self.gate.set_playing(False, now, tail=False)
            actions.append('stop_playback')
        return actions

    def on_wav(self, now: float) -> str:
        """``play`` or ``drop``."""
        if not self.speaking.on_wav():
            return 'drop'
        self.stop_playback = False
        if not self.barge_in:
            self.blocked = True
        self._sync_gate(now)
        return 'play'

    def on_play_start(self) -> None:
        self.speaking.on_play_start()

    def on_playback_finished(self, now: float) -> list[str]:
        actions: list[str] = []
        finished = self.speaking.on_play_done()
        if finished:
            if self.barge_in:
                self._sync_gate(now, tail=True)
            else:
                actions.append('drain_mic')
        return actions

    def end_drain(self) -> None:
        """Half-duplex tail is over. Mic frames are forwarded again."""
        self.blocked = False

    def on_mic(self, chunk: bytes, now: float) -> MicAction:
        self.speaking.notice(now)
        if not self.barge_in:
            if self.blocked or self.speaking.playing or self.speaking.queued > 0:
                return MicAction([], False)
            return MicAction([chunk], False)
        action = self.gate.feed(chunk, now)
        if action.barge:
            self.speaking.on_local_barge(now)
            self.stop_playback = True
            self.gate.set_playing(False, now, tail=False)
        return action

    def _sync_gate(self, now: float, tail: bool = False) -> None:
        if not self.barge_in:
            return
        if self.speaking.holds_gate():
            self.gate.set_playing(True, now)
        else:
            self.gate.set_playing(False, now, tail=tail)


def _play_interruptible(wav_bytes: bytes, stop_event) -> None:
    """Play one WAV and return within about 20 ms of stop_event."""
    import sounddevice as sd
    samples, rate = decode_wav(wav_bytes)
    sd.play(samples, samplerate=rate)
    while True:
        if stop_event.is_set():
            sd.stop()
            return
        try:
            stream = sd.get_stream()
        except Exception:
            return
        if stream is None or not getattr(stream, 'active', False):
            return
        time.sleep(0.02)


def resolve_server_url(url_option: str | None, positional: str | None) -> str | None:
    """Return --url, else the positional URL, else DESKBOT_SERVER_URL."""
    for candidate in (url_option, positional, os.environ.get('DESKBOT_SERVER_URL')):
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument(
        '--url', dest='url_option', default=None,
        help='voice WebSocket URL; overrides the positional URL and DESKBOT_SERVER_URL')
    parser.add_argument(
        'url', nargs='?', default=None,
        help='voice WebSocket URL; overrides DESKBOT_SERVER_URL (--url wins if both are set)')
    parser.add_argument(
        '--no-barge-in', action='store_true',
        help='half-duplex, drop the mic while a reply plays (or set DESKBOT_BARGE_IN=0)')
    parser.add_argument(
        '--barge-threshold',
        default=os.environ.get('DESKBOT_BARGE_THRESHOLD', str(DEFAULT_THRESHOLD)),
        help='RMS 0..1, or negative dBFS (default 0.08). DESKBOT_BARGE_THRESHOLD overrides the default.')
    parser.add_argument('--barge-ms', type=float, default=DEFAULT_BARGE_MS,
                        help='consecutive loud audio required, milliseconds (default 192)')
    parser.add_argument('--barge-margin', type=float, default=DEFAULT_MARGIN,
                        help='adaptive threshold is echo floor times this (default 2.5)')
    return parser


async def run_client(logic: ClientLogic, url: str) -> None:
    import sounddevice as sd
    import websockets

    loop = asyncio.get_running_loop()
    mic_queue: asyncio.Queue = asyncio.Queue()
    play_queue: asyncio.Queue = asyncio.Queue()
    stop_event = __import__('threading').Event()

    def mic_callback(indata, frames, time_info, status) -> None:
        if status:
            print(f'Mic status: {status}', flush=True)
        loop.call_soon_threadsafe(mic_queue.put_nowait, bytes(indata))

    print(f'Connecting to {url} ...', flush=True)
    async with websockets.connect(url, max_size=None) as ws:
        print('Connected. Speak into the mic.', flush=True)
        if logic.barge_in:
            print('Barge-in is on. Talk over Jerry to interrupt.', flush=True)
        else:
            print('Barge-in is off (half-duplex).', flush=True)

        async def send_mic() -> None:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype='int16',
                blocksize=CHUNK_SAMPLES,
                callback=mic_callback,
            ):
                while True:
                    chunk = await mic_queue.get()
                    if len(chunk) != CHUNK_SAMPLES * 2:
                        continue
                    action = logic.on_mic(chunk, time.monotonic())
                    if action.barge:
                        stop_event.set()
                        sd.stop()
                        _drain_queue(play_queue)
                        await ws.send(encode_barge_in())
                        print('Barge-in.', flush=True)
                    for frame in action.forward:
                        await ws.send(frame)

        async def play_audio() -> None:
            while True:
                wav_bytes = await play_queue.get()
                if wav_bytes is None:
                    return
                if logic.stop_playback or stop_event.is_set():
                    continue
                logic.on_play_start()
                print('Playing reply...', flush=True)
                try:
                    await asyncio.to_thread(_play_interruptible, wav_bytes, stop_event)
                finally:
                    actions = logic.on_playback_finished(time.monotonic())
                    if 'drain_mic' in actions:
                        await asyncio.sleep(HALF_DUPLEX_TAIL_S)
                        _drain_queue(mic_queue)
                        logic.end_drain()
                    if logic.speaking.holds_gate() or logic.speaking.queued > 0:
                        continue
                    if not logic.stop_playback:
                        print('Listening...', flush=True)

        async def receive() -> None:
            async for message in ws:
                now = time.monotonic()
                if isinstance(message, str):
                    kind = decode_event(message)
                    if kind is None:
                        continue
                    actions = logic.on_server_text(kind, now)
                    if 'stop_playback' in actions:
                        stop_event.set()
                        sd.stop()
                        _drain_queue(play_queue)
                        stop_event.clear()
                        print('Stopped.', flush=True)
                    continue
                if not isinstance(message, (bytes, bytearray)):
                    continue
                if logic.on_wav(now) == 'drop':
                    continue
                # A WAV with no reply_start is still a reply (old server).
                if not logic.speaking.marked:
                    logic.speaking.active = True
                await play_queue.put(bytes(message))

        sender = asyncio.create_task(send_mic())
        player = asyncio.create_task(play_audio())
        receiver = asyncio.create_task(receive())
        done, pending = await asyncio.wait(
            {sender, player, receiver}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            task.result()
        print('Server closed the connection.', flush=True)


def _drain_queue(queue: asyncio.Queue) -> None:
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            return


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    url = resolve_server_url(args.url_option, args.url)
    if not url:
        parser.error(
            'No server URL: set DESKBOT_SERVER_URL '
            '(e.g. ws://<gaming-pc-host>:8765) or pass --url.')
    logic = ClientLogic(
        barge_in=barge_enabled_from_env(args.no_barge_in),
        threshold=parse_level(args.barge_threshold),
        margin=args.barge_margin,
        barge_ms=args.barge_ms,
    )
    try:
        asyncio.run(run_client(logic, url))
    except KeyboardInterrupt:
        print('\nBye!', flush=True)


if __name__ == '__main__':
    main()
