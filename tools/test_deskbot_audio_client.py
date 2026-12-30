"""Echo gate and playback decisions. No sounddevice and no network."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pytest

from deskbot_audio_client import (
    CHUNK_SAMPLES,
    ClientLogic,
    barge_enabled_from_env,
    build_parser,
    chunks_for_ms,
    main,
    parse_level,
    pcm_rms,
    resolve_server_url,
)


def _pcm(rms: float) -> bytes:
    value = int(max(-32767, min(32767, round(rms * 32767))))
    return np.full(CHUNK_SAMPLES, value, dtype=np.int16).tobytes()


def test_parse_level_accepts_rms_and_dbfs():
    assert parse_level('0.08') == pytest_approx(0.08)
    assert parse_level(-20) == pytest_approx(0.1)
    assert parse_level('-20dB') == pytest_approx(0.1)
    assert parse_level('-20dbfs') == pytest_approx(0.1)


def pytest_approx(value):
    class _Approx:
        def __eq__(self, other):
            return abs(other - value) < 1e-6
    return _Approx()


def test_quiet_echo_during_playback_is_not_forwarded_and_does_not_interrupt():
    logic = ClientLogic(barge_in=True, threshold=0.08, margin=2.5, barge_ms=192)
    assert logic.on_server_text('reply_start', now=0.0) == []
    quiet = _pcm(0.01)
    assert pcm_rms(quiet) < 0.02
    for index in range(8):
        action = logic.on_mic(quiet, now=index * 0.032)
        assert action.forward == []
        assert action.barge is False
    # One loud frame is not enough.
    action = logic.on_mic(_pcm(0.3), now=1.0)
    assert action.barge is False
    assert action.forward == []


def test_loud_sustained_speech_barges_and_forwards_the_pre_roll():
    logic = ClientLogic(
        barge_in=True, threshold=0.08, margin=1.0, barge_ms=128, pre_roll=6)
    need = chunks_for_ms(128)
    logic.on_server_text('reply_start', now=0.0)
    assert logic.on_wav(0.0) == 'play'
    quiet = _pcm(0.01)
    for index in range(4):
        logic.on_mic(quiet, now=index * 0.032)
    loud = _pcm(0.4)
    forwarded = []
    barged = False
    for index in range(need):
        action = logic.on_mic(loud, now=1.0 + index * 0.032)
        forwarded.extend(action.forward)
        barged = barged or action.barge
    assert barged is True
    assert logic.stop_playback is True
    assert len(forwarded) >= need
    assert forwarded[-need:] == [loud] * need
    # The rest of the utterance is forwarded, and it does not barge again.
    follow = logic.on_mic(loud, now=2.0)
    assert follow.barge is False
    assert follow.forward == [loud]
    # Queued reply audio is dropped until the reply ends.
    assert logic.on_wav(2.1) == 'drop'
    logic.on_server_text('reply_end', now=2.2)
    assert logic.on_wav(3.0) == 'play'


def test_disabled_restores_half_duplex():
    logic = ClientLogic(barge_in=False)
    chunk = _pcm(0.4)
    assert logic.on_wav(0.0) == 'play'
    assert logic.on_mic(chunk, 0.0).forward == []
    assert logic.on_mic(chunk, 0.1).barge is False
    actions = logic.on_playback_finished(0.5)
    assert actions == ['drain_mic']
    assert logic.on_mic(chunk, 0.6).forward == []
    logic.end_drain()
    assert logic.on_mic(chunk, 0.9).forward == [chunk]
    assert barge_enabled_from_env(True) is False


def test_server_url_from_env(monkeypatch):
    monkeypatch.setenv('DESKBOT_SERVER_URL', 'ws://env.test:8765')
    args = build_parser().parse_args([])
    assert resolve_server_url(args.url_option, args.url) == 'ws://env.test:8765'


def test_url_option_overrides_env(monkeypatch):
    monkeypatch.setenv('DESKBOT_SERVER_URL', 'ws://env.test:8765')
    args = build_parser().parse_args(['--url', 'ws://flag.test:8765'])
    assert resolve_server_url(args.url_option, args.url) == 'ws://flag.test:8765'


def test_positional_url_overrides_env(monkeypatch):
    monkeypatch.setenv('DESKBOT_SERVER_URL', 'ws://env.test:8765')
    args = build_parser().parse_args(['ws://pos.test:8765'])
    assert resolve_server_url(args.url_option, args.url) == 'ws://pos.test:8765'


def test_url_option_overrides_positional(monkeypatch):
    monkeypatch.setenv('DESKBOT_SERVER_URL', 'ws://env.test:8765')
    args = build_parser().parse_args(['--url', 'ws://flag.test:8765', 'ws://pos.test:8765'])
    assert resolve_server_url(args.url_option, args.url) == 'ws://flag.test:8765'


def test_missing_server_url_exits(monkeypatch, capsys):
    monkeypatch.delenv('DESKBOT_SERVER_URL', raising=False)
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code not in (0, None)
    captured = capsys.readouterr()
    assert 'DESKBOT_SERVER_URL' in captured.err
