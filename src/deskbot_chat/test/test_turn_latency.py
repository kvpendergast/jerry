"""Plain /text_in still gets a plain /text_out. Turn ids are optional.

ROS_DOMAIN_ID is whatever the process already has (the voice tools tests
pin 94). This file does not open ~/.deskbot/people.db and does not call
a provider.
"""

import json
import os
import threading
import time

os.environ.setdefault('ROS_DOMAIN_ID', '77')
os.environ.setdefault('ROS_LOCALHOST_ONLY', '1')

import pytest
import rclpy
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String

from deskbot_chat import brain_node
from deskbot_chat.brain_node import BrainNode
from deskbot_voice.latency import TURN_OUT_TOPIC, encode_turn_in

models.ALLOW_MODEL_REQUESTS = False


def _pong(messages, info):
    return ModelResponse(parts=[TextPart('pong')])


class _Brain:
    def __init__(self) -> None:
        rclpy.init()
        self.brain = BrainNode()
        self.brain.use_model(FunctionModel(_pong))
        self.text_out = []
        self.turn_out = []
        self.brain.create_subscription(
            String, '/text_out', lambda msg: self.text_out.append(msg.data), 10)
        self.brain.create_subscription(
            String, TURN_OUT_TOPIC, lambda msg: self.turn_out.append(msg.data), 10)
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.brain)
        self._thread = threading.Thread(target=self.executor.spin, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            reply_n = self.brain._reply_pub.get_subscription_count()
            turn_n = self.brain._turn_out_pub.get_subscription_count()
            if reply_n > 0 and turn_n > 0:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError('text_out / turn_out subscriptions did not connect')

    def shutdown(self) -> None:
        self.executor.shutdown()
        self._thread.join(timeout=2.0)
        self.brain.llm.close()
        self.brain.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def wait_for(self, text: str, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if text in self.text_out:
                return
            time.sleep(0.05)
        raise AssertionError(f'timed out waiting for {text!r} in {self.text_out!r}')


@pytest.fixture
def brain():
    world = _Brain()
    try:
        yield world
    finally:
        world.shutdown()


def _string(text: str) -> String:
    msg = String()
    msg.data = text
    return msg


def test_latency_parameter_defaults_on():
    source = open(brain_node.__file__, encoding='utf-8').read()
    assert "declare_parameter('latency_logging', True)" in source


def test_plain_text_in_without_an_id_replies_as_before(brain):
    # Direct dispatch, the path unit tests already use, ignores envelopes.
    assert brain.brain._dispatch(('text', 'hello')) == 'pong'

    brain.brain.on_turn_in(_string('this is not json'))
    brain.brain.on_text_in(_string('hello from the terminal'))
    brain.wait_for('pong')
    assert brain.text_out[0] == 'pong'

    envs = [json.loads(raw) for raw in brain.turn_out]
    assert envs[0]['text'] == 'pong'
    assert envs[0]['turn_id'] == ''
    assert 'llm_first_token' not in envs[0]['timing']
    assert 'llm_done' in envs[0]['timing']
    assert 'brain_received' in envs[0]['timing']

    # A reply the brain publishes on its own has no voice turn.
    brain.brain._publish("There's Sam")
    brain.wait_for("There's Sam")
    assert "There's Sam" in brain.text_out
    status = next(
        json.loads(raw) for raw in brain.turn_out
        if json.loads(raw)['text'] == "There's Sam"
    )
    assert status['turn_id'] == ''
    assert status['timing'] == {}


def test_turn_in_id_comes_back_on_turn_out_and_text_out_stays_plain(brain):
    started = threading.Event()
    release = threading.Event()
    original = brain.brain.llm.complete_turn

    def slow(text, history):
        started.set()
        assert release.wait(timeout=5)
        return original(text, history)

    brain.brain.llm.complete_turn = slow
    brain.brain.on_text_in(_string('What time is it?'))
    assert started.wait(timeout=5)
    # Envelope shows up while the model call is still running.
    brain.brain.on_turn_in(_string(encode_turn_in('3f9a00ab', 'What time is it?')))
    release.set()
    brain.wait_for('pong')
    assert brain.text_out[-1] == 'pong'
    env = json.loads(brain.turn_out[-1])
    assert env['turn_id'] == '3f9a00ab'
    assert env['text'] == 'pong'
    assert 'llm_done' in env['timing']
    assert 'brain_received' in env['timing']
    assert env['timing']['llm_done'] >= env['timing']['brain_received']
