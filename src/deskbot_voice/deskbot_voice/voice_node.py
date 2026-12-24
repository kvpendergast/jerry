#!/usr/bin/env python3
"""Voice bridge for Deskbot.

Runs the same WebSocket audio protocol as the Mac/Pi audio client
(16 kHz mono int16 PCM in 512-sample / 1024-byte binary frames in,
complete WAV bytes out) and connects it to the brain:

    mic -> WebSocket -> Silero VAD -> faster-whisper -> /text_in (brain)
    brain -> /text_out -> Piper TTS -> WAV -> WebSocket -> speaker
"""
import asyncio
import collections
import glob
import io
import os
import sys
import threading
import wave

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
SILENCE_THRESHOLD = 0.35
END_SILENCE_CHUNKS = 22  # ~0.7 s of silence ends an utterance
PRE_ROLL_CHUNKS = 10  # ~320 ms kept before speech starts
MAX_UTTERANCE_SECONDS = 30


class UtteranceSegmenter:
    """Turns per-chunk speech probabilities into finished utterance clips.

    Pure state machine (no model inside) so it can be unit tested.
    feed() returns a numpy array when an utterance ends, otherwise None.
    """

    def __init__(self, vad_threshold=0.5, silence_threshold=SILENCE_THRESHOLD,
                 end_silence_chunks=END_SILENCE_CHUNKS,
                 pre_roll_chunks=PRE_ROLL_CHUNKS,
                 max_seconds=MAX_UTTERANCE_SECONDS):
        self.vad_threshold = vad_threshold
        self.silence_threshold = silence_threshold
        self.end_silence_chunks = end_silence_chunks
        self.max_chunks = int(max_seconds * SAMPLE_RATE / CHUNK_SAMPLES)
        self.pre_roll = collections.deque(maxlen=pre_roll_chunks)
        self.speech_chunks = []
        self.in_speech = False
        self.silence_count = 0

    def reset(self):
        self.pre_roll.clear()
        self.speech_chunks = []
        self.in_speech = False
        self.silence_count = 0

    def _finish(self):
        import numpy as np
        clip = np.concatenate(self.speech_chunks) if self.speech_chunks else None
        self.reset()
        return clip

    def feed(self, audio_f32, prob):
        if not self.in_speech:
            self.pre_roll.append(audio_f32)
            if prob > self.vad_threshold:
                self.in_speech = True
                self.speech_chunks = list(self.pre_roll)
                self.silence_count = 0
                return None, 'start'
            return None, None
        self.speech_chunks.append(audio_f32)
        self.silence_count = self.silence_count + 1 if prob < self.silence_threshold else 0
        if (self.silence_count >= self.end_silence_chunks
                or len(self.speech_chunks) >= self.max_chunks):
            return self._finish(), 'end'
        return None, None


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

            self.host = self.get_parameter('host').value
            self.port = int(self.get_parameter('port').value)
            whisper_model = self.get_parameter('whisper_model').value
            voice_path = os.path.expanduser(self.get_parameter('voice_path').value)
            self.vad_threshold = float(self.get_parameter('vad_threshold').value)
            text_in = self.get_parameter('text_in_topic').value
            text_out = self.get_parameter('text_out_topic').value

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

            self._text_pub = self.create_publisher(String, text_in, 10)
            self.create_subscription(String, text_out, self._on_text_out, 10)
            self._text_in_topic = text_in
            self._text_out_topic = text_out

            self._audio_clients = set()
            self._loop = None
            self._loop_ready = threading.Event()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            self._loop_ready.wait(timeout=10)

        # ---------- ROS side ----------
        def _on_text_out(self, msg: String) -> None:
            text = msg.data.strip()
            if not text:
                return
            self.get_logger().info(
                f'Received from brain on {self._text_out_topic}: {text}')
            if self._loop is None:
                return
            asyncio.run_coroutine_threadsafe(self._speak(text), self._loop)

        def _publish_text_in(self, text: str) -> None:
            out = String()
            out.data = text
            self._text_pub.publish(out)
            self.get_logger().info(
                f'Published to brain on {self._text_in_topic}: {text}')

        # ---------- audio side ----------
        def _transcribe(self, clip) -> str:
            segments, _ = self.whisper.transcribe(
                clip, language='en', beam_size=1)
            return ' '.join(seg.text.strip() for seg in segments).strip()

        async def _speak(self, text: str) -> None:
            try:
                wav_bytes = await asyncio.to_thread(
                    voice_to_wav_bytes, self.voice, text)
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f'TTS failed: {exc}')
                return
            clients = list(self._audio_clients)
            if not clients:
                self.get_logger().warning(
                    'No audio client connected; reply not spoken')
                return
            for ws in clients:
                try:
                    await ws.send(wav_bytes)
                except Exception as exc:  # noqa: BLE001
                    self.get_logger().warning(f'Send to audio client failed: {exc}')
            self.get_logger().info(
                f'Sent spoken reply ({len(wav_bytes)} WAV bytes) to '
                f'{len(clients)} audio client(s)')

        async def _handle_client(self, ws) -> None:
            peer = getattr(ws, 'remote_address', None)
            self._audio_clients.add(ws)
            self.get_logger().info(f'Audio client connected: {peer}')
            # Each connection gets its own VAD instance and segmenter.
            vad = self._load_vad(onnx=True)
            seg = UtteranceSegmenter(vad_threshold=self.vad_threshold)
            try:
                async for message in ws:
                    if (not isinstance(message, (bytes, bytearray))
                            or len(message) != CHUNK_BYTES):
                        continue
                    audio_f32 = (np.frombuffer(message, dtype=np.int16)
                                 .astype(np.float32) / 32768.0)
                    with self._vad_lock:
                        prob = vad(torch.from_numpy(audio_f32.copy()),
                                   SAMPLE_RATE).item()
                    clip, event = seg.feed(audio_f32, prob)
                    if event == 'start':
                        self.get_logger().info('Speech started, listening...')
                    elif event == 'end':
                        vad.reset_states()
                        text = await asyncio.to_thread(self._transcribe, clip)
                        if text:
                            self.get_logger().info(f'Heard: {text}')
                            self._publish_text_in(text)
                        else:
                            self.get_logger().info('Heard speech but no words')
            except websockets.ConnectionClosed:
                pass
            finally:
                self._audio_clients.discard(ws)
                self.get_logger().info(f'Audio client disconnected: {peer}')

        def _run_loop(self) -> None:
            asyncio.run(self._serve())

        async def _serve(self) -> None:
            self._loop = asyncio.get_running_loop()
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
