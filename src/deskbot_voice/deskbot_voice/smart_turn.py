"""Pipecat Smart Turn v3.2 on CPU.

The weights are BSD-2-Clause and are not part of this repo. Download
``smart-turn-v3.2-cpu.onnx`` to ``~/.deskbot/models/`` (see the README).
If that file is missing, ``SmartTurnModel`` downloads it once.

Inference matches the upstream ``predict_endpoint`` path: the last 8 s of
16 kHz audio (pad on the left), Whisper log-mel ``input_features`` from
``WhisperFeatureExtractor(chunk_length=8)``, then the int8 ONNX model.
The model output is the completion probability (already passed through
sigmoid). This module does not import ROS.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import urllib.request

import numpy as np

MODEL_URL = (
    'https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/'
    'smart-turn-v3.2-cpu.onnx'
)
DEFAULT_MODEL_PATH = os.path.expanduser(
    '~/.deskbot/models/smart-turn-v3.2-cpu.onnx')
SAMPLE_RATE = 16000
MAX_SECONDS = 8
# The published int8 file is about 8 MB. Anything smaller is not the model.
_MIN_MODEL_BYTES = 1_000_000


class SmartTurnError(Exception):
    """The Smart Turn model could not be downloaded or loaded."""


def truncate_audio_to_last_n_seconds(audio, n_seconds=MAX_SECONDS,
                                     sample_rate=SAMPLE_RATE):
    """Keep the last n seconds. Shorter audio is padded with zeros on the left."""
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    max_samples = int(n_seconds * sample_rate)
    if samples.shape[0] > max_samples:
        return samples[-max_samples:]
    if samples.shape[0] < max_samples:
        pad = max_samples - samples.shape[0]
        return np.pad(samples, (pad, 0), mode='constant', constant_values=0)
    return samples


def ensure_model_file(path: str) -> str:
    """Return ``path``, downloading the v3.2 CPU model if the file is absent."""
    dest = os.path.expanduser(path)
    if os.path.isfile(dest) and os.path.getsize(dest) >= _MIN_MODEL_BYTES:
        return dest
    directory = os.path.dirname(dest) or '.'
    os.makedirs(directory, exist_ok=True)
    partial = dest + '.partial'
    try:
        request = urllib.request.Request(
            MODEL_URL, headers={'User-Agent': 'deskbot-voice'})
        with urllib.request.urlopen(request, timeout=60) as response:
            with open(partial, 'wb') as handle:
                shutil.copyfileobj(response, handle)
        if os.path.getsize(partial) < _MIN_MODEL_BYTES:
            raise SmartTurnError(
                f'downloaded Smart Turn file is too small ({dest})')
        os.replace(partial, dest)
    except SmartTurnError:
        _drop(partial)
        raise
    except Exception as exc:
        _drop(partial)
        raise SmartTurnError(f'could not download Smart Turn model: {exc}') from exc
    return dest


def _drop(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


class SmartTurnModel:
    """CPU ONNX scorer. ``predict(audio)`` returns a completion probability."""

    def __init__(self, path: str = DEFAULT_MODEL_PATH):
        self.path = ensure_model_file(path)
        try:
            import onnxruntime as ort
            from transformers import WhisperFeatureExtractor
        except ImportError as exc:
            raise SmartTurnError(
                'Smart Turn needs onnxruntime and transformers '
                f'({exc})') from exc
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            self.path, sess_options=options, providers=['CPUExecutionProvider'])
        self._input_name = self._session.get_inputs()[0].name
        self._extractor = WhisperFeatureExtractor(chunk_length=MAX_SECONDS)
        self._lock = threading.Lock()
        started = time.perf_counter()
        self.predict(np.zeros(SAMPLE_RATE, dtype=np.float32))
        self.warmup_ms = (time.perf_counter() - started) * 1000.0

    def predict(self, audio) -> float:
        """Completion probability in ``[0, 1]`` for one 16 kHz mono clip."""
        samples = truncate_audio_to_last_n_seconds(audio)
        features = self._extractor(
            samples,
            sampling_rate=SAMPLE_RATE,
            return_tensors='np',
            padding='max_length',
            max_length=MAX_SECONDS * SAMPLE_RATE,
            truncation=True,
            do_normalize=True,
            device='cpu',
        )
        array = np.asarray(features['input_features']
                           if not hasattr(features, 'input_features')
                           else features.input_features)
        array = np.squeeze(array, axis=0) if array.ndim == 3 else array
        array = np.expand_dims(array.astype(np.float32), axis=0)
        with self._lock:
            outputs = self._session.run(None, {self._input_name: array})
        # Upstream documents this tensor as a sigmoid probability. The graph
        # names it "logits", but Pipecat reads it directly as the probability.
        value = float(np.asarray(outputs[0]).reshape(-1)[0])
        if value < 0.0 or value > 1.0:
            value = 1.0 / (1.0 + np.exp(-value))
        return float(value)
