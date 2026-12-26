"""Cancelling a streamed reply. No API keys. One ROS test, no people.db."""

import os
import threading
import time

os.environ.setdefault('ROS_DOMAIN_ID', '77')
os.environ.setdefault('ROS_LOCALHOST_ONLY', '1')

import pytest
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from deskbot_chat.llm import history_after_cancel

models.ALLOW_MODEL_REQUESTS = False
os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llm import _llm  # noqa: E402


def _texts(history) -> list[str]:
    found = []
    for message in history:
        for part in message.parts:
            content = getattr(part, 'content', None)
            if isinstance(content, str):
                found.append(content)
    return found


def test_cancel_suppresses_the_rest_keeps_history_and_the_next_turn_works():
    stop = threading.Event()
    pulled = []
    spoken = []

    def function(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('unused')])

    async def stream(messages, info: AgentInfo):
        user = ''
        for message in reversed(messages):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    user = part.content
                    break
            if user:
                break
        if user == 'again':
            yield 'Ready now.'
            return
        pulled.append('a')
        yield 'Hi Kyle. '
        pulled.append('b')
        yield 'How are you? '
        pulled.append('c')
        yield 'I am Jerry.'

    def on_sentence(sentence: str) -> None:
        spoken.append(sentence)
        stop.set()

    llm = _llm(FunctionModel(function, stream_function=stream))
    text, history = llm.stream_turn('hello', [], on_sentence, should_stop=stop.is_set)
    assert spoken == ['Hi Kyle.']
    assert text == 'Hi Kyle.'
    # The stream is closed before the later chunks are pulled.
    assert pulled == ['a']
    assert _texts(history) == ['hello', 'Hi Kyle.']

    stop.clear()
    spoken.clear()
    text2, history2 = llm.stream_turn('again', history, spoken.append, should_stop=stop.is_set)
    assert text2 == 'Ready now.'
    assert spoken == ['Ready now.']
    assert _texts(history2) == ['hello', 'Hi Kyle.', 'again', 'Ready now.']
    llm.close()


def test_history_after_cancel_without_a_tool_omits_an_unspoken_reply():
    text, history = history_after_cancel([], 'hello', [])
    assert text == ''
    assert _texts(history) == ['hello']
    text, history = history_after_cancel([], 'hello', ['Hi Kyle.'])
    assert text == 'Hi Kyle.'
    assert _texts(history) == ['hello', 'Hi Kyle.']


def test_brain_cancel_suppresses_later_sentences_and_the_next_turn_works():
    pytest.importorskip('rclpy')
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import String

    from deskbot_chat.brain_node import BrainNode
    from deskbot_voice.latency import REPLY_STREAM_TOPIC

    rclpy.init()
    node = BrainNode()
    events = []
    text_out = []
    node.create_subscription(String, REPLY_STREAM_TOPIC, lambda msg: events.append(msg.data), 20)
    node.create_subscription(String, '/text_out', lambda msg: text_out.append(msg.data), 10)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    extra = []

    def function(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('unused')])

    async def stream(messages, info: AgentInfo):
        user = ''
        for message in reversed(messages):
            for part in message.parts:
                if isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    user = part.content
                    break
            if user:
                break
        if user == 'again':
            yield 'Ready now.'
            return
        yield 'Hi Kyle. '
        for _ in range(500):
            if node._cancel.is_set():
                break
            await __import__('asyncio').sleep(0.01)
        else:
            return
        yield 'Nope.'
        extra.append('pulled-after-cancel')
        yield 'Still going.'

    try:
        node.use_model(FunctionModel(function, stream_function=stream))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and node._stream_pub.get_subscription_count() < 1:
            time.sleep(0.05)
        incoming = String()
        incoming.data = 'hello'
        node.on_text_in(incoming)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not any('Hi Kyle.' in raw for raw in events):
            time.sleep(0.05)
        assert any('Hi Kyle.' in raw for raw in events)
        reply_id = ''
        for raw in events:
            if 'Hi Kyle.' in raw:
                reply_id = __import__('json').loads(raw)['reply_id']
                break
        assert node.request_cancel('', reply_id)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and 'Hi Kyle.' not in text_out:
            time.sleep(0.05)
        assert 'Hi Kyle.' in text_out
        assert not any('Nope.' in raw for raw in events)
        assert not any('Still going.' in raw for raw in events)
        assert extra == []
        assert 'Hi Kyle.' in _texts(node._history)
        assert 'Nope.' not in _texts(node._history)

        incoming = String()
        incoming.data = 'again'
        node.on_text_in(incoming)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and 'Ready now.' not in text_out:
            time.sleep(0.05)
        assert 'Ready now.' in text_out
        assert _texts(node._history)[-4:] == ['hello', 'Hi Kyle.', 'again', 'Ready now.']
    finally:
        executor.shutdown()
        thread.join(timeout=2.0)
        node.llm.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
