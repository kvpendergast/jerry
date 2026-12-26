#!/usr/bin/env python3
"""Voice bridge for Deskbot.

Runs the same WebSocket audio protocol as the Mac/Pi audio client
(16 kHz mono int16 PCM in 512-sample / 1024-byte binary frames in,
complete WAV bytes out) and connects it to the brain:

    mic -> WebSocket -> Silero VAD -> Smart Turn -> faster-whisper -> /voice/turn_in + /text_in
    brain -> /voice/turn_out + /text_out -> Piper TTS -> WAV -> WebSocket
    brain -> /voice/reply_stream (sentences) -> Piper TTS -> one WAV each

/text_in and /text_out stay plain text. When stream_replies is on, each
finished sentence is synthesized as it arrives and sent as its own WAV.
One [latency] line per turn is also published as JSON on /voice/latency.
first_audio_sent is the first sentence's WAV, not the last.

With barge_in on, a reply also sends text frames reply_start, reply_end,
and stop. Sustained speech while that reply is generating or still playing
drops the rest of it, tells the client to stop, and asks the brain to
cancel the stream on /voice/cancel. The interrupting audio stays in the
segmenter and becomes the next utterance. A short noise does not.
"""
import asyncio
import collections
import glob
import io
import math
import os
import sys
import threading
import time
import wave

from deskbot_voice.barge import (
    MicSession,
    ReplyGate,
    decode_client_event,
    encode_server_event,
    wav_duration_s,
)
from deskbot_voice.latency import (
    ReplyJobs,
    StreamAssembler,
    VoiceTurnLog,
    decode_reply_event,
    decode_turn_out,
    encode_cancel,
    encode_latency,
    encode_turn_in,
    format_summary,
    merge_audio_stamps,
    new_turn_id,
    plain_reply_to_speak,
    play_ordered,
)

VENV_SITE = os.path.expanduser(
    '~/projects/ros2_ws/.venv/lib/python3.12/site-packages')


def ensure_runtime_env() -> None:
    """Make the venv's voice packages and CUDA libs visible.

    ros2 run starts the console script with /usr/bin/python3, which does not
    see ~/projects/ros2_ws/.venv. Add the venv site-packages to sys.path, and
    if the venv's nvidia/*/lib dirs are not on LD_LIBRARY_PATH, re-exec this
    process once with them added so faster-whisper finds cuBLAS/cuDNN.
    """
    if os.path.isdir(VENV_SITE) and VENV_SITE not in sys.path:
        sys.path.insert(0, VENV_SITE)  # before /usr/lib dist-packages
    lib_dirs = sorted(glob.glob(os.path.join(VENV_SITE, 'nvidia', '*', 'lib')))
    current = [p for p in os.environ.get('LD_LIBRARY_PATH', '').split(':') if p]
    missing = [p for p in lib_dirs if p not in current]
    if missing and os.environ.get('DESKBOT_VOICE_REEXEC') != '1':
        os.environ['LD_LIBRARY_PATH'] = ':'.join(missing + current)
        os.environ['DESKBOT_VOICE_REEXEC'] = '1'
        os.execv(sys.executable, [sys.executable] + sys.argv)


SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512  # 32 ms at 16 kHz (Silero VAD frame size)
CHUNK_BYTES = CHUNK_SAMPLES * 2
CHUNK_MS = CHUNK_SAMPLES * 1000.0 / SAMPLE_RATE
SILENCE_THRESHOLD = 0.35
END_SILENCE_CHUNKS = 22  # ~0.7 s of silence ends an utterance
END_SILENCE_MS = 704  # 22 chunks; used when Smart Turn is off or fails
TURN_CHECK_SILENCE_MS = 200  # six 32 ms chunks (192 ms) before a Smart Turn call
MAX_SILENCE_MS = 1408  # 44 chunks, inside the 1.2–1.5 s fallback window
TURN_COMPLETE_THRESHOLD = 0.5
PRE_ROLL_CHUNKS = 10  # ~320 ms kept before speech starts
MAX_UTTERANCE_SECONDS = 30
DEFAULT_TURN_MODEL_PATH = '~/.deskbot/models/smart-turn-v3.2-cpu.onnx'
# /text_out can be reordered ahead of the reply-stream messages that were
# published first. Wait briefly so a streamed reply is not also spoken whole.
PLAIN_REPLY_GRACE_S = 0.2


def chunks_for_ms(ms) -> int:
    """How many 32 ms frames cover ``ms``, rounded to the nearest frame."""
    return max(1, int(round(float(ms) / CHUNK_MS)))


class UtteranceSegmenter:
    """Turns per-chunk speech probabilities into finished utterance clips.

    Silero (or a test double) supplies ``prob``. When ``turn_model`` is set
    and ``turn_detection`` is on, a short silence arms one Smart Turn call
    for that pause. ``feed`` never calls the model. The audio thread calls
    ``run_check`` or ``start_check_thread``, and a later ``feed`` applies
    the result. The model is ``callable(audio_f32) -> probability`` and may
    raise; a failure finishes the utterance with the fixed silence timeout.

    ``feed`` returns ``(clip, event)``. ``clip`` is a numpy array when the
    utterance ends. ``event`` is ``'start'``, ``'end'``, or ``None``.
    ``last_end_reason`` is ``smart_turn_complete``, ``max_silence``,
    ``fixed_silence``, or ``max_length``.
    """

    def __init__(self, vad_threshold=0.5, silence_threshold=SILENCE_THRESHOLD,
                 end_silence_chunks=END_SILENCE_CHUNKS,
                 pre_roll_chunks=PRE_ROLL_CHUNKS,
                 max_seconds=MAX_UTTERANCE_SECONDS,
                 turn_detection=True, turn_model=None,
                 turn_check_chunks=None, max_silence_chunks=None,
                 turn_complete_threshold=TURN_COMPLETE_THRESHOLD,
                 on_turn_error=None):
        self.vad_threshold = vad_threshold
        self.silence_threshold = silence_threshold
        self.end_silence_chunks = end_silence_chunks
        self.max_chunks = int(max_seconds * SAMPLE_RATE / CHUNK_SAMPLES)
        self.turn_detection = bool(turn_detection)
        self._turn_model = turn_model
        self.turn_check_chunks = (
            chunks_for_ms(TURN_CHECK_SILENCE_MS)
            if turn_check_chunks is None else int(turn_check_chunks))
        self.max_silence_chunks = (
            chunks_for_ms(MAX_SILENCE_MS)
            if max_silence_chunks is None else int(max_silence_chunks))
        if self.max_silence_chunks <= self.turn_check_chunks:
            self.max_silence_chunks = self.turn_check_chunks + 1
        self.turn_complete_threshold = float(turn_complete_threshold)
        self._on_turn_error = on_turn_error
        self.pre_roll = collections.deque(maxlen=pre_roll_chunks)
        self._lock = threading.Lock()
        self._generation = 0
        self.last_end_reason = None
        self.last_eot_probability = None
        self.last_eot_infer_ms = None
        self._reset_locked()

    def reset(self):
        with self._lock:
            self._reset_locked()

    def _reset_locked(self):
        self.pre_roll.clear()
        self.speech_chunks = []
        self.in_speech = False
        self.silence_count = 0
        self._generation += 1
        self._queued_audio = None
        self._queued_generation = 0
        self._pending = None
        self._checked_this_pause = False
        self._fallback = False
        self._scored_probability = None
        self._scored_infer_s = None

    def _snapshot(self):
        import numpy as np
        if not self.speech_chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.speech_chunks)

    def _finish(self, reason):
        import numpy as np
        clip = np.concatenate(self.speech_chunks) if self.speech_chunks else None
        self.last_end_reason = reason
        self.last_eot_probability = self._scored_probability
        if self._scored_infer_s is None:
            self.last_eot_infer_ms = None
        else:
            self.last_eot_infer_ms = int(round(self._scored_infer_s * 1000.0))
        self._reset_locked()
        return clip, 'end'

    def _abandon_pause(self):
        """Speech resumed. Drop this pause's check so the next pause can run."""
        self._generation += 1
        self._queued_audio = None
        self._pending = None
        self._checked_this_pause = False
        self._scored_probability = None
        self._scored_infer_s = None

    def _use_smart(self):
        return (self.turn_detection and self._turn_model is not None
                and not self._fallback)

    def _consider_smart(self):
        if self._pending is not None and self.silence_count > 0:
            probability, infer_s, failed = self._pending
            self._pending = None
            self._scored_infer_s = infer_s
            if failed or probability is None:
                self._scored_probability = None
                self._fallback = True
            else:
                self._scored_probability = float(probability)
                if self._scored_probability >= self.turn_complete_threshold:
                    return self._finish('smart_turn_complete')
        if self._fallback:
            if self.silence_count >= self.end_silence_chunks:
                return self._finish('fixed_silence')
            return None
        if self.silence_count >= self.max_silence_chunks:
            return self._finish('max_silence')
        if (self.silence_count >= self.turn_check_chunks
                and not self._checked_this_pause
                and self._queued_audio is None):
            self._checked_this_pause = True
            self._queued_audio = self._snapshot()
            self._queued_generation = self._generation
        return None

    def _feed_locked(self, audio_f32, prob):
        if not self.in_speech:
            self.pre_roll.append(audio_f32)
            if prob > self.vad_threshold:
                self.in_speech = True
                self.speech_chunks = list(self.pre_roll)
                self.silence_count = 0
                return None, 'start'
            return None, None
        self.speech_chunks.append(audio_f32)
        if prob < self.silence_threshold:
            self.silence_count += 1
        else:
            if self.silence_count > 0:
                self._abandon_pause()
            self.silence_count = 0
        if self._use_smart():
            ended = self._consider_smart()
            if ended is not None:
                return ended
        elif self.silence_count >= self.end_silence_chunks:
            return self._finish('fixed_silence')
        if len(self.speech_chunks) >= self.max_chunks:
            return self._finish('max_length')
        return None, None

    def feed(self, audio_f32, prob):
        with self._lock:
            return self._feed_locked(audio_f32, prob)

    def _take_queued(self):
        with self._lock:
            audio = self._queued_audio
            generation = self._queued_generation
            self._queued_audio = None
            return audio, generation

    def _infer(self, audio, generation):
        started = time.perf_counter()
        failed = False
        probability = None
        try:
            probability = float(self._turn_model(audio))
            if not math.isfinite(probability):
                failed = True
                probability = None
        except Exception as exc:  # noqa: BLE001 — model faults fall back to silence
            failed = True
            probability = None
            if self._on_turn_error is not None:
                try:
                    self._on_turn_error(exc)
                except Exception:  # noqa: BLE001
                    pass
        infer_s = time.perf_counter() - started
        with self._lock:
            if generation != self._generation:
                return
            self._pending = (probability, infer_s, failed)

    def run_check(self):
        """Run the injected model once, on this thread. No-op if none is queued."""
        audio, generation = self._take_queued()
        if audio is None:
            return
        self._infer(audio, generation)

    def start_check_thread(self):
        """Run a queued check off the audio thread. No-op if none is queued."""
        audio, generation = self._take_queued()
        if audio is None:
            return
        threading.Thread(
            target=self._infer, args=(audio, generation), daemon=True).start()


def voice_to_wav_bytes(voice, text: str) -> bytes:
    """Synthesize text with a Piper voice into a complete WAV file."""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wav_file:
        if hasattr(voice, 'synthesize_wav'):
            voice.synthesize_wav(text, wav_file)
        else:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(voice.config.sample_rate)
            for chunk in voice.synthesize(text):
                if isinstance(chunk, (bytes, bytearray)):
                    wav_file.writeframes(chunk)
                elif hasattr(chunk, 'audio_int16_bytes'):
                    wav_file.writeframes(chunk.audio_int16_bytes)
                else:
                    wav_file.writeframes(chunk.audio_int16_array.tobytes())
    return buf.getvalue()


def load_piper_voice(path):
    try:
        from piper_tts import PiperVoice
    except ImportError:
        from piper import PiperVoice
    return PiperVoice.load(path)


def main(args=None) -> None:
    ensure_runtime_env()

    import numpy as np
    import torch
    import websockets
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    from faster_whisper import WhisperModel
    from silero_vad import load_silero_vad

    class DeskbotVoiceNode(Node):
        def __init__(self):
            super().__init__('voice_node')
            self.declare_parameter('host', '0.0.0.0')
            self.declare_parameter('port', 8765)
            self.declare_parameter('whisper_model', 'small.en')
            self.declare_parameter(
                'voice_path', '~/.deskbot/voices/en_US-lessac-medium.onnx')
            self.declare_parameter('vad_threshold', 0.5)
            self.declare_parameter('text_in_topic', '/text_in')
            self.declare_parameter('text_out_topic', '/text_out')
            self.declare_parameter('latency_logging', True)
            self.declare_parameter('latency_topic', '/voice/latency')
            self.declare_parameter('turn_in_topic', '/voice/turn_in')
            self.declare_parameter('turn_out_topic', '/voice/turn_out')
            self.declare_parameter('stream_replies', True)
            self.declare_parameter('reply_stream_topic', '/voice/reply_stream')
            self.declare_parameter('turn_detection', True)
            self.declare_parameter('turn_model_path', DEFAULT_TURN_MODEL_PATH)
            self.declare_parameter('turn_check_silence_ms', TURN_CHECK_SILENCE_MS)
            self.declare_parameter('turn_complete_threshold', TURN_COMPLETE_THRESHOLD)
            self.declare_parameter('max_silence_ms', MAX_SILENCE_MS)
            self.declare_parameter('end_silence_ms', END_SILENCE_MS)
            self.declare_parameter('barge_in', True)
            self.declare_parameter('barge_in_min_speech_ms', 200.0)
            self.declare_parameter('barge_playback_tail_ms', 400.0)
            self.declare_parameter('cancel_topic', '/voice/cancel')

            self.host = self.get_parameter('host').value
            self.port = int(self.get_parameter('port').value)
            whisper_model = self.get_parameter('whisper_model').value
            voice_path = os.path.expanduser(self.get_parameter('voice_path').value)
            self.vad_threshold = float(self.get_parameter('vad_threshold').value)
            text_in = self.get_parameter('text_in_topic').value
            text_out = self.get_parameter('text_out_topic').value
            self._latency_logging = bool(self.get_parameter('latency_logging').value)
            latency_topic = self.get_parameter('latency_topic').value
            turn_in_topic = self.get_parameter('turn_in_topic').value
            turn_out_topic = self.get_parameter('turn_out_topic').value
            self._stream_replies = bool(self.get_parameter('stream_replies').value)
            reply_stream_topic = self.get_parameter('reply_stream_topic').value
            self._turn_detection = bool(self.get_parameter('turn_detection').value)
            turn_model_path = self.get_parameter('turn_model_path').value
            self._turn_check_silence_ms = float(
                self.get_parameter('turn_check_silence_ms').value)
            self._turn_complete_threshold = float(
                self.get_parameter('turn_complete_threshold').value)
            self._max_silence_ms = float(self.get_parameter('max_silence_ms').value)
            self._end_silence_ms = float(self.get_parameter('end_silence_ms').value)
            self._barge_enabled = bool(self.get_parameter('barge_in').value)
            self._gate = ReplyGate(
                enabled=self._barge_enabled,
                min_speech_ms=float(self.get_parameter('barge_in_min_speech_ms').value),
                playback_tail_ms=float(self.get_parameter('barge_playback_tail_ms').value),
                chunk_s=CHUNK_MS / 1000.0,
            )
            cancel_topic = self.get_parameter('cancel_topic').value

            self.get_logger().info('Loading Silero VAD (ONNX)...')
            self._vad_lock = threading.Lock()
            self._load_vad = load_silero_vad

            self.get_logger().info(f'Loading faster-whisper ({whisper_model})...')
            device = 'cuda'
            try:
                self.whisper = WhisperModel(
                    whisper_model, device='cuda', compute_type='float16')
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(
                    f'CUDA load failed ({exc}); falling back to CPU int8')
                device = 'cpu'
                self.whisper = WhisperModel(
                    whisper_model, device='cpu', compute_type='int8')
            self.get_logger().info(f'faster-whisper running on {device}')

            self.get_logger().info(f'Loading Piper voice {voice_path}...')
            self.voice = load_piper_voice(voice_path)
            self._turn_model = None
            if self._turn_detection:
                self._turn_model = self._load_turn_model(turn_model_path)

            self._text_pub = self.create_publisher(String, text_in, 10)
            self.create_subscription(String, text_out, self._on_text_out, 10)
            self._text_in_topic = text_in
            self._text_out_topic = text_out
            self._replies = ReplyJobs()
            self._assembler = StreamAssembler()
            self._stream_audio: dict[str, dict] = {}
            self._speech_queue = None
            if self._stream_replies:
                self.create_subscription(
                    String, reply_stream_topic, self._on_reply_stream, 20)
            self._turn_in_pub = None
            self._latency_pub = None
            self._cancel_pub = self.create_publisher(String, cancel_topic, 10)
            if self._latency_logging:
                self._turn_in_pub = self.create_publisher(String, turn_in_topic, 10)
                self._latency_pub = self.create_publisher(String, latency_topic, 10)
                self.create_subscription(String, turn_out_topic, self._on_turn_out, 10)

            self._audio_clients = set()
            self._loop = None
            self._loop_ready = threading.Event()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            self._loop_ready.wait(timeout=10)

        def _load_turn_model(self, path):
            try:
                from deskbot_voice.smart_turn import SmartTurnModel
                model = SmartTurnModel(path)
                self.get_logger().info(
                    f'Smart Turn ready ({model.path}, '
                    f'warmup {model.warmup_ms:.0f} ms)')
                return model
            except Exception as exc:  # noqa: BLE001 — missing model must not kill voice
                self.get_logger().warning(
                    f'Smart Turn unavailable ({exc}); '
                    'falling back to fixed silence')
                return None

        def _log_turn_error(self, exc) -> None:
            self.get_logger().warning(
                f'Smart Turn inference failed ({exc}); '
                'using fixed silence for this utterance')

        # ---------- ROS side ----------
        def _on_turn_out(self, msg: String) -> None:
            # Brain replies that are not a voice turn (attention, terminal)
            # carry an empty or unknown id. ReplyJobs ignores those.
            env = decode_turn_out(msg.data)
            if env is not None and (
                self._replies.is_abandoned(env['turn_id'], '')
                or self._gate.drops('', env['turn_id'])
            ):
                self._gate.ignore_plain(env['text'])
                self._replies.abandon(env['turn_id'], '')
                return
            done = self._replies.on_envelope(msg.data)
            if done is not None:
                self._emit_latency(done)

        def _on_reply_stream(self, msg: String) -> None:
            if not self._stream_replies or self._loop is None:
                return
            event = decode_reply_event(msg.data)
            if event is None:
                return
            if self._gate.observe_event(
                    event['turn_id'], event['reply_id'], event['text'], event['kind']):
                return
            sentences, ended = self._assembler.push(msg.data)
            now = time.time()
            reply_id = event['reply_id']
            if self._latency_logging and sentences:
                self._replies.note_stream_sentence(
                    reply_id, event['turn_id'], now, event.get('timing'))
            if self._latency_logging and event['kind'] == 'end':
                done = self._replies.note_stream_end(
                    reply_id, event['turn_id'], event['text'], event.get('timing'))
                if done is not None:
                    self._emit_latency(done)
            for sentence in sentences:
                self._enqueue({
                    'op': 'sentence',
                    'text': sentence,
                    'reply_id': reply_id,
                    'turn_id': event['turn_id'],
                })
            if ended:
                self._enqueue({
                    'op': 'end',
                    'reply_id': reply_id,
                    'turn_id': event['turn_id'],
                })

        def _on_text_out(self, msg: String) -> None:
            text = msg.data.strip()
            if not text or self._gate.suppresses_plain(text):
                return
            self.get_logger().info(
                f'Received from brain on {self._text_out_topic}: {text}')
            if self._loop is None:
                return
            if self._stream_replies:
                if plain_reply_to_speak(
                        True, self._assembler.covers(text), text) is None:
                    return
                received_at = time.time()
                asyncio.run_coroutine_threadsafe(
                    self._fallback_plain(text, received_at), self._loop)
                return
            received_at = time.time()
            job = None
            if self._latency_logging:
                job = self._replies.on_reply(text, received_at)
            self._enqueue({'op': 'plain', 'text': text, 'job': job, 'reply_id': '', 'turn_id': ''})

        def _publish_cancel(self, turn_id: str, reply_id: str) -> None:
            if self._cancel_pub is None:
                return
            out = String()
            out.data = encode_cancel(turn_id, reply_id)
            self._cancel_pub.publish(out)

        async def _broadcast(self, payload) -> None:
            clients = list(self._audio_clients)
            for ws in clients:
                try:
                    await ws.send(payload)
                except Exception as exc:  # noqa: BLE001
                    self.get_logger().warning(f'Send to audio client failed: {exc}')

        async def _apply_barge(self, decision) -> None:
            self._replies.abandon(decision.turn_id, decision.reply_id)
            self.get_logger().info(
                f'Barge-in ({decision.source}) stopped reply '
                f'{decision.reply_id or "-"} turn {decision.turn_id or "-"}')
            if self._gate.enabled:
                await self._broadcast(encode_server_event('stop'))
            self._publish_cancel(decision.turn_id, decision.reply_id)

        def _publish_turn_in(self, turn_id: str, text: str) -> None:
            if self._turn_in_pub is None:
                return
            out = String()
            out.data = encode_turn_in(turn_id, text)
            self._turn_in_pub.publish(out)

        def _publish_text_in(self, text: str) -> None:
            out = String()
            out.data = text
            self._text_pub.publish(out)
            self.get_logger().info(
                f'Published to brain on {self._text_in_topic}: {text}')

        def _emit_latency(self, turn: VoiceTurnLog) -> None:
            if not self._latency_logging:
                return
            line = format_summary(turn)
            self.get_logger().info(line)
            if self._latency_pub is None:
                return
            out = String()
            out.data = encode_latency(turn)
            self._latency_pub.publish(out)

        # ---------- audio side ----------
        def _transcribe(self, clip) -> str:
            segments, _ = self.whisper.transcribe(
                clip, language='en', beam_size=1)
            return ' '.join(seg.text.strip() for seg in segments).strip()

        def _enqueue(self, item: dict) -> None:
            if self._loop is None or self._speech_queue is None:
                return
            asyncio.run_coroutine_threadsafe(self._speech_queue.put(item), self._loop)

        async def _fallback_plain(self, text: str, received_at: float) -> None:
            await asyncio.sleep(PLAIN_REPLY_GRACE_S)
            chosen = plain_reply_to_speak(
                True, self._assembler.covers(text), text)
            if chosen is None:
                return
            job = None
            if self._latency_logging:
                job = self._replies.on_reply(chosen, received_at)
            await self._speech_queue.put({
                'op': 'plain', 'text': chosen, 'job': job, 'reply_id': '', 'turn_id': '',
            })

        async def _handle_speech(self, item: dict) -> None:
            op = item.get('op')
            reply_id = item.get('reply_id') or ''
            turn_id = item.get('turn_id') or ''
            if self._gate.drops(reply_id, turn_id):
                return
            if op == 'plain':
                await self._speak(item['text'], item.get('job'), reply_id, turn_id)
                return
            if op == 'sentence':
                await self._speak_sentence(item['text'], reply_id, turn_id)
                return
            if op == 'end':
                if self._gate.enabled:
                    await self._broadcast(encode_server_event('reply_end'))
                self._gate.note_send_complete()
                await self._finish_stream(reply_id)

        async def _speak_sentence(self, text: str, reply_id: str, turn_id: str = '') -> None:
            clip = await self._synthesize_and_send(text, reply_id, turn_id)
            if not self._latency_logging or not reply_id:
                return
            merged = merge_audio_stamps(self._stream_audio.get(reply_id), clip)
            self._stream_audio[reply_id] = merged
            self._replies.add_stream_audio(reply_id, merged)

        async def _finish_stream(self, reply_id: str) -> None:
            if not self._latency_logging or not reply_id:
                self._stream_audio.pop(reply_id, None)
                return
            stamps = dict(self._stream_audio.pop(reply_id, {}))
            complete_at = time.time() if 'first_audio_sent' in stamps else None
            done = self._replies.complete_stream(reply_id, complete_at)
            if done is not None:
                self._emit_latency(done)

        async def _synthesize_and_send(
            self, text: str, reply_id: str = '', turn_id: str = '',
        ) -> dict:
            phase = self._gate.begin_wav(reply_id, turn_id)
            if phase == 'drop':
                return {}
            try:
                wav_bytes = await asyncio.to_thread(
                    voice_to_wav_bytes, self.voice, text)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f'TTS failed: {exc}')
                return {}
            if self._gate.drops(reply_id, turn_id):
                return {}
            tts_done = time.time()
            stamps = {'tts_done': tts_done}
            if phase == 'first' and self._gate.enabled:
                await self._broadcast(encode_server_event('reply_start'))
            clients = list(self._audio_clients)
            if not clients:
                self.get_logger().warning(
                    'No audio client connected; reply not spoken')
                return stamps
            sent = False
            for ws in clients:
                try:
                    await ws.send(wav_bytes)
                except Exception as exc:  # noqa: BLE001
                    self.get_logger().warning(f'Send to audio client failed: {exc}')
                    continue
                if not sent:
                    stamps['first_audio_sent'] = time.time()
                    sent = True
            if sent:
                self._gate.note_audio(wav_duration_s(wav_bytes), time.time())
                self.get_logger().info(
                    f'Sent spoken reply ({len(wav_bytes)} WAV bytes) to '
                    f'{len(clients)} audio client(s)')
            return stamps

        async def _speak(self, text: str, job=None, reply_id: str = '', turn_id: str = '') -> None:
            stamps = await self._synthesize_and_send(text, reply_id, turn_id)
            if self._gate.drops(reply_id, turn_id):
                return
            if self._gate.enabled and stamps:
                await self._broadcast(encode_server_event('reply_end'))
            self._gate.note_send_complete()
            if 'first_audio_sent' in stamps:
                stamps['turn_complete'] = time.time()
            done = self._replies.finish_audio(job, stamps)
            if done is not None:
                self._emit_latency(done)

        async def _handle_client(self, ws) -> None:
            peer = getattr(ws, 'remote_address', None)
            self._audio_clients.add(ws)
            self.get_logger().info(f'Audio client connected: {peer}')
            # Each connection gets its own VAD instance and segmenter.
            vad = self._load_vad(onnx=True)
            seg = UtteranceSegmenter(
                vad_threshold=self.vad_threshold,
                end_silence_chunks=chunks_for_ms(self._end_silence_ms),
                turn_detection=self._turn_detection,
                turn_model=None if self._turn_model is None else self._turn_model.predict,
                turn_check_chunks=chunks_for_ms(self._turn_check_silence_ms),
                max_silence_chunks=chunks_for_ms(self._max_silence_ms),
                turn_complete_threshold=self._turn_complete_threshold,
                on_turn_error=self._log_turn_error,
            )
            session = MicSession(seg, self._gate, vad_threshold=self.vad_threshold)
            # Arrival time of the last chunk that still counted as speech.
            last_voice_at = None
            try:
                async for message in ws:
                    if isinstance(message, str):
                        if decode_client_event(message) == 'barge_in':
                            decision = self._gate.client_barge(time.time())
                            if decision is not None:
                                await self._apply_barge(decision)
                        continue
                    if (not isinstance(message, (bytes, bytearray))
                            or len(message) != CHUNK_BYTES):
                        continue
                    audio_f32 = (np.frombuffer(message, dtype=np.int16)
                                 .astype(np.float32) / 32768.0)
                    now = time.time()
                    with self._vad_lock:
                        prob = vad(torch.from_numpy(audio_f32.copy()),
                                   SAMPLE_RATE).item()
                    was_in_speech = seg.in_speech
                    fed = session.feed(audio_f32, prob, now)
                    seg.start_check_thread()
                    if fed.barge is not None:
                        await self._apply_barge(fed.barge)
                    if fed.event == 'start' or (
                            was_in_speech and prob >= seg.silence_threshold):
                        last_voice_at = now
                    if fed.event == 'start':
                        self.get_logger().info('Speech started, listening...')
                    elif fed.event == 'end':
                        vad.reset_states()
                        if fed.discard:
                            self.get_logger().info(
                                'Ignored short noise during a reply')
                            last_voice_at = None
                            continue
                        reason = seg.last_end_reason or 'fixed_silence'
                        if seg.last_eot_probability is None:
                            self.get_logger().info(f'Utterance ended ({reason})')
                        else:
                            self.get_logger().info(
                                f'Utterance ended ({reason}, '
                                f'p={seg.last_eot_probability:.2f})')
                        timing = None
                        if self._latency_logging:
                            timing = VoiceTurnLog(new_turn_id())
                            timing.end_reason = seg.last_end_reason
                            timing.eot_probability = seg.last_eot_probability
                            timing.eot_infer_ms = seg.last_eot_infer_ms
                            timing.mark(
                                'last_voice',
                                now if last_voice_at is None else last_voice_at)
                            timing.mark('speech_end', now)
                        last_voice_at = None
                        text = ''
                        if fed.clip is not None and not fed.discard:
                            text = await asyncio.to_thread(self._transcribe, fed.clip)
                            text = (text or '').strip()
                        if timing is not None:
                            timing.mark('transcript_ready')
                            timing.text = text or ''
                        if text:
                            self.get_logger().info(f'Heard: {text}')
                            if timing is not None:
                                self._replies.open_turn(timing)
                                # Envelope first, then the plain transcript.
                                self._publish_turn_in(timing.turn_id, text)
                            self._publish_text_in(text)
                            self._gate.open_window(
                                timing.turn_id if timing is not None else '',
                                time.time())
                        else:
                            self.get_logger().info('Heard speech but no words')
                            if timing is not None and not fed.discard:
                                self._emit_latency(timing)
            except websockets.ConnectionClosed:
                pass
            finally:
                self._audio_clients.discard(ws)
                self.get_logger().info(f'Audio client disconnected: {peer}')

        def _run_loop(self) -> None:
            asyncio.run(self._serve())

        async def _serve(self) -> None:
            self._loop = asyncio.get_running_loop()
            self._speech_queue = asyncio.Queue()
            self._speech_worker = asyncio.create_task(
                play_ordered(self._speech_queue, self._handle_speech))
            async with websockets.serve(
                    self._handle_client, self.host, self.port, max_size=None):
                self.get_logger().info(
                    f'Ready! Voice WebSocket listening on '
                    f'ws://{self.host}:{self.port}')
                self._loop_ready.set()
                await asyncio.Future()

    rclpy.init(args=args)
    node = None
    try:
        node = DeskbotVoiceNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
