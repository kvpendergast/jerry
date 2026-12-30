# Deskbot

ROS 2 Jazzy workspace for a desk robot with a camera on a pan-tilt head.
The PC-side graph is split so each node owns one job:

- `deskbot_face` detects faces.
- `deskbot_memory` tracks people and stores names.
- `deskbot_chat` talks, using a PydanticAI brain.
- `deskbot_attention` owns look targets, search, and attention states.
- `deskbot_attention` `gaze_node` owns pan/tilt motion. Gaze clamps the head.
- `deskbot_voice` is an optional speech bridge.

The brain only picks targets. It publishes `/attention_request` and later
speaks the `/attention_status` outcome. `remember_person` still asks before
saving a face.

## Requirements

- Ubuntu 24.04
- ROS 2 Jazzy
- Python 3.12

## Install

```bash
cd ~/projects/ros2_ws   # or this clone
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r src/deskbot_chat/requirements.txt
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
```

`src/deskbot_chat/requirements.txt` installs `pydantic-ai-slim[xai]`, which is
enough for the default Grok brain. Install another extra only when you switch
providers:

```bash
pip install "pydantic-ai-slim[openai]"       # OpenAI, Ollama, OpenAI-compatible
pip install "pydantic-ai-slim[anthropic]"    # Anthropic
pip install "pydantic-ai-slim[google]"       # Gemini
pip install "pydantic-ai-slim[openrouter]"   # OpenRouter
```

You can combine extras:

```bash
pip install "pydantic-ai-slim[xai,openai,anthropic,google,openrouter]"
```

Face detection still uses the existing InsightFace venv notes in
`src/deskbot_face/requirements.txt`.

## Configure the brain

Copy `.env.example` to `.env`, fill in the key for the provider you use, and
export it. `.env` is gitignored. `brain_node` reads the process environment
and never logs a key.

```bash
cp .env.example .env
# edit .env, then:
set -a
source .env
set +a
```

The model is one string. Set it with any of:

- environment variable `DESKBOT_MODEL`
- ROS parameter `model`
- launch argument `model:=...`

A bare Grok id such as `grok-4.3` still selects xAI, so existing
`XAI_API_KEY` setups keep working.

### xAI / Grok (default)

```bash
pip install "pydantic-ai-slim[xai]"
export XAI_API_KEY=your-xai-key
export DESKBOT_MODEL=xai:grok-4.3
```

### OpenAI

```bash
pip install "pydantic-ai-slim[openai]"
export OPENAI_API_KEY=your-openai-key
export DESKBOT_MODEL=openai:gpt-4.1
```

### Anthropic

```bash
pip install "pydantic-ai-slim[anthropic]"
export ANTHROPIC_API_KEY=your-anthropic-key
export DESKBOT_MODEL=anthropic:claude-sonnet-4-5
```

### Google Gemini

```bash
pip install "pydantic-ai-slim[google]"
export GOOGLE_API_KEY=your-google-key
export DESKBOT_MODEL=google:gemini-2.5-flash
```

`google-gla:gemini-2.5-flash` is accepted and rewritten to `google:...`.
`GEMINI_API_KEY` is also accepted.

### OpenRouter

```bash
pip install "pydantic-ai-slim[openrouter]"
export OPENROUTER_API_KEY=your-openrouter-key
export DESKBOT_MODEL=openrouter:openai/gpt-4.1
```

### Local Ollama

```bash
pip install "pydantic-ai-slim[openai]"
export DESKBOT_MODEL=ollama:llama3.2
export OLLAMA_BASE_URL=http://localhost:11434/v1
```

Ollama does not need a key for a local server. Override the URL with
`OLLAMA_BASE_URL`, `DESKBOT_LLM_BASE_URL`, or the `base_url` ROS parameter.

### Other OpenAI-compatible endpoints

```bash
pip install "pydantic-ai-slim[openai]"
export DESKBOT_MODEL=openai-compatible:local-model
export DESKBOT_LLM_BASE_URL=http://localhost:8000/v1
export DESKBOT_LLM_API_KEY=optional-local-key
```

`openai:local-model` plus `DESKBOT_LLM_BASE_URL` or `OPENAI_BASE_URL` uses the
same compatible path.

## Run

```bash
source .venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch deskbot_bringup pc.launch.py
```

On the Pi, start the camera and the servo driver with
`ros2 launch deskbot_bringup pi.launch.py`. `deskbot_hw` is that Pi servo
driver (PCA9685 over I2C). `camera_ros` is Pi-only
(christianrauch/camera_ros 0.8.1, commit 9a48529); it is not installed on
the gaming PC, so run rosdep there with `--skip-keys camera_ros`.

Text chat without the camera stack:

```bash
ros2 run deskbot_memory memory_node
ros2 run deskbot_chat brain_node
ros2 run deskbot_chat terminal_node
```

Switch models at launch:

```bash
ros2 launch deskbot_bringup pc.launch.py model:=openai:gpt-4.1
ros2 run deskbot_chat brain_node --ros-args -p model:=ollama:llama3.2
```

`brain_node` listens on `/text_in` and publishes `/text_out`. Both stay plain
text, so `terminal_node` is unchanged. A voice turn also publishes
`/voice/turn_in` (`{"turn_id", "text"}`) immediately before `/text_in`, and
`/voice/turn_out` (`{"turn_id", "text", "timing"}`) immediately before
`/text_out`. `voice_node` logs one `[latency]` line per turn and publishes
the same numbers as JSON on `/voice/latency`.

`voice_node` parameters: `latency_logging` (true), `latency_topic`
(`/voice/latency`), `turn_in_topic` (`/voice/turn_in`), `turn_out_topic`
(`/voice/turn_out`), `stream_replies` (true), `reply_stream_topic`
(`/voice/reply_stream`). `brain_node` parameters: `latency_logging` (true),
`stream_replies` (true). Text typed on the terminal has no turn id. The
summary leaves `llm_first_token` as `n/a` when the model call is not
streamed. `reply_to_voice` is the delay from `first_sentence` to the first
sentence arriving at `voice_node` when the brain stamped that sentence,
otherwise from `llm_done` to `/text_out`. A negative gap is shown as `n/a`.

With `stream_replies` on, the brain publishes each finished sentence on
`/voice/reply_stream` while the model is still generating:

```json
{"turn_id": "3f9a00ab", "reply_id": "a1b2c3d4", "seq": 0, "kind": "sentence", "text": "Hi Kyle."}
{"turn_id": "3f9a00ab", "reply_id": "a1b2c3d4", "seq": 1, "kind": "end", "text": "Hi Kyle. How are you?"}
```

`seq` starts at 0 for each `reply_id`. `kind: "end"` carries the full reply,
the same string published once on `/text_out`. `timing` is included when the
brain has stamps (`llm_first_token`, `first_sentence`, and the rest).
`voice_node` synthesizes each sentence into its own WAV, in order, and
stamps `first_audio_sent` on the first of those. Attention lines, confirmation
answers, and errors are one sentence plus `end`, so they are still spoken.
Set `stream_replies` false on both nodes to speak the whole `/text_out` as
one WAV again.

### Voice end of turn

Silero VAD still marks speech and silence. With `turn_detection` true (the
default), a short silence runs [Pipecat Smart Turn v3](https://huggingface.co/pipecat-ai/smart-turn-v3)
on the utterance audio so far. The weights are BSD-2-Clause. This repo does
not ship them. Install `transformers` in the workspace venv and download the
CPU int8 ONNX file once:

```bash
source ~/projects/ros2_ws/.venv/bin/activate
pip install transformers
mkdir -p ~/.deskbot/models
curl -L -o ~/.deskbot/models/smart-turn-v3.2-cpu.onnx \
  https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx
```

`voice_node` downloads that file on first use when `turn_model_path` is
missing. Inference is ONNX Runtime on CPU. Features are Whisper log-mel
from `transformers` (`WhisperFeatureExtractor`, 8 s, 16 kHz). A probability
at or above `turn_complete_threshold` ends the turn and transcription
starts. A lower score keeps the same utterance open until speech resumes
or silence reaches `max_silence_ms`. The check runs at most once per
silence pause, off the audio thread. If the model cannot be loaded or an
inference fails, `voice_node` logs a warning and uses fixed silence.

`voice_node` parameters: `turn_detection` (true), `turn_model_path`
(`~/.deskbot/models/smart-turn-v3.2-cpu.onnx`), `turn_check_silence_ms`
(200), `turn_complete_threshold` (0.5), `max_silence_ms` (1408),
`end_silence_ms` (704, used when Smart Turn is off or the model fails).
Audio frames are 32 ms, so 200 ms is six frames (192 ms) and 704 ms is the
old 22-frame silence. The longest utterance is still 30 s. The latency
line's `eot` field is the reason (`smart_turn_complete`, `max_silence`,
`fixed_silence`, `max_length`) plus the Smart Turn probability and
inference time in milliseconds when the model ran. The same fields are
`end_reason`, `eot_probability`, and `eot_infer_ms` in the JSON on
`/voice/latency`.

### Barge-in

While Jerry is speaking a reply, speech from the user stops playback and
becomes the next utterance. `voice_node` parameter `barge_in` defaults to
true. Set it false to ignore barge-ins and keep the old behavior:

```bash
ros2 run deskbot_voice voice_node --ros-args -p barge_in:=false
```

`barge_in_min_speech_ms` (200) is how long Silero has to hear speech during
a reply before it counts. Frames are 32 ms, so the default trips on the
frame that crosses 200 ms (seven frames, 224 ms). A shorter noise is
ignored and is not sent to the brain. `barge_playback_tail_ms` (400) keeps
the reply "still playing" for that long after the WAV bytes have been sent,
so speech over the end of the audio still interrupts. `cancel_topic`
(`/voice/cancel`) is how `voice_node` tells `brain_node` to stop.

The brain cancels the in-flight model stream (`AgentRun.cancel()`) and does
not read the rest of it. Sentences already published stay spoken. History
stores those sentences, plus any tool call that had already finished, and
drops the unspoken tail. If nothing was spoken, the user line stays and
there is no assistant line. A non-streaming reply cannot be cut off
mid-call; if a barge-in is already waiting when that call returns, the
unspoken reply is dropped the same way. A tool that is already running
finishes; its side effect stands. The next turn runs as usual. The
interrupted turn does not publish a `[latency]` line, so its stamps cannot
land on the next turn.

Text frames on the audio WebSocket, beside the binary mic and WAV frames:

| Direction | Message | Meaning |
| --- | --- | --- |
| server → client | `{"type": "reply_start"}` | before the first WAV of a reply |
| server → client | `{"type": "reply_end"}` | after the last WAV of that reply has been sent |
| server → client | `{"type": "stop"}` | barge-in accepted; stop playback and drop queued WAVs |
| client → server | `{"type": "barge_in"}` | the client heard sustained speech over the reply |

An old client ignores text frames, so these messages stay compatible. The
server also treats the mic audio itself as a barge-in once Silero has heard
`barge_in_min_speech_ms` of speech during the reply.

The Mac client lives at `tools/deskbot_audio_client.py`. It is a standalone
script (sounddevice, numpy, websockets). The client reads the server URL
from `DESKBOT_SERVER_URL` (for example `ws://<gaming-pc-host>:8765`) or
`--url`.

```bash
# run on the Mac
DESKBOT_SERVER_URL=ws://<gaming-pc-host>:8765 python tools/deskbot_audio_client.py
DESKBOT_SERVER_URL=ws://<gaming-pc-host>:8765 python tools/deskbot_audio_client.py --no-barge-in
DESKBOT_BARGE_IN=0 DESKBOT_SERVER_URL=ws://<gaming-pc-host>:8765 python tools/deskbot_audio_client.py
DESKBOT_SERVER_URL=ws://<gaming-pc-host>:8765 python tools/deskbot_audio_client.py --barge-threshold 0.12
DESKBOT_SERVER_URL=ws://<gaming-pc-host>:8765 python tools/deskbot_audio_client.py --barge-threshold -18dB
```

Barge-in is on unless `--no-barge-in` is set or `DESKBOT_BARGE_IN` is
`0`, `false`, `no`, or `off`. `--barge-threshold` (default `0.08`, or
`DESKBOT_BARGE_THRESHOLD`) is a linear RMS, or a negative dBFS value.
While Jerry is playing, and for a short tail after, quieter frames are not
forwarded. The gate also tracks the mic level from just before playback and
uses `echo floor * --barge-margin` (default 2.5) when that is higher than
the threshold, so the threshold sits above the echo. `--barge-ms` (default
192) consecutive loud frames are required. The frames that crossed it are
forwarded, including a short pre-roll, and `{"type": "barge_in"}` is sent.

`--no-barge-in` is the old half-duplex client: the mic is dropped while a
WAV plays, then the queue is drained after 0.25 s.

The Mac's built-in speakers and built-in mic can echo. If Jerry's own voice
is loud enough to look like speech, the client will barge in on itself.
Raise `--barge-threshold`, or turn barge-in off on both the client and
`voice_node`.

## Tests

Unit tests use PydanticAI `TestModel` and `FunctionModel`. They do not need
API keys.

```bash
source .venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
# colcon test uses the system pytest. Keep the venv packages visible:
export PYTHONPATH="$VIRTUAL_ENV/lib/python3.12/site-packages:${PYTHONPATH}"
colcon test --packages-select deskbot_chat deskbot_memory
colcon test-result --verbose
# The Mac client has no ROS dependency:
python -m pytest -q tools/test_deskbot_audio_client.py
```
