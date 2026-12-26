"""Streamed sentences, tool short-circuit, and history. No API keys."""

import os
import sys
from pathlib import Path

import pytest
from pydantic_ai import models
from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from deskbot_chat.llm import PartialReplyError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llm import _llm  # noqa: E402

models.ALLOW_MODEL_REQUESTS = False
os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')


def _shape(history) -> list:
    """Message shape. Tool args compare as dicts whether streamed as JSON or not."""
    rows = []
    for message in history:
        for part in message.parts:
            content = getattr(part, 'content', None)
            args = None
            if isinstance(part, ToolCallPart):
                args = part.args_as_dict()
            rows.append((
                type(message).__name__,
                type(part).__name__,
                getattr(part, 'tool_name', None),
                getattr(part, 'tool_call_id', None),
                content,
                args,
            ))
    return rows


def test_streamed_text_sentences_match_the_non_streaming_history():
    reply = 'Hi Kyle. How are you? I am Jerry.'

    def function(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(reply)])

    async def stream(messages, info: AgentInfo):
        yield 'Hi Kyle. '
        yield 'How are you? '
        yield 'I am Jerry.'

    spoken: list[str] = []
    deltas: list[str] = []
    streaming = _llm(FunctionModel(function, stream_function=stream))
    blocking = _llm(FunctionModel(function, stream_function=stream))
    text, history = streaming.stream_turn(
        'hello', [], spoken.append, deltas.append)
    plain, plain_history = blocking.complete_turn('hello', [])
    assert text == reply
    assert plain == reply
    assert spoken == ['Hi Kyle.', 'How are you?', 'I am Jerry.']
    assert deltas[0] == 'Hi Kyle. '
    assert ''.join(deltas) == reply
    assert _shape(history) == _shape(plain_history)


def test_streamed_tool_say_is_one_sentence_and_history_matches():
    calls = {'n': 0}

    def function(messages, info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] == 1:
            return ModelResponse(parts=[ToolCallPart(
                'focus_on', {'name': 'Alex'}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('should not run')])

    entered = {'n': 0}

    async def stream(messages, info: AgentInfo):
        entered['n'] += 1
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            yield 'should not run'
            return
        yield {0: DeltaToolCall(
            name='focus_on', json_args='{"name": "Alex"}', tool_call_id='c1')}

    spoken: list[str] = []
    streaming = _llm(FunctionModel(function, stream_function=stream))
    text, history = streaming.stream_turn('focus on Alex', [], spoken.append)
    assert text == 'Looking for Alex'
    assert spoken == ['Looking for Alex']
    # The tool sentence short-circuits. The model is not asked for another line.
    assert entered['n'] == 1
    returns = [
        part for message in history for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert returns[-1].content == {'say': 'Looking for Alex'}
    assert history[-1].parts[0].content == 'Looking for Alex'

    blocking = _llm(FunctionModel(function))
    _text, plain_history = blocking.complete_turn('focus on Alex', [])
    assert _shape(history) == _shape(plain_history)


def test_tool_without_say_streams_the_following_text():
    def function(messages, info: AgentInfo) -> ModelResponse:
        if any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'bind_name'
            for message in messages for part in message.parts
        ):
            return ModelResponse(parts=[TextPart('Saved that name.')])
        return ModelResponse(parts=[ToolCallPart(
            'bind_name', {'track_id': 't1', 'name': 'Alex'}, tool_call_id='c1')])

    async def stream(messages, info: AgentInfo):
        if any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'bind_name'
            for message in messages for part in message.parts
        ):
            yield 'Saved '
            yield 'that name.'
            return
        yield {0: DeltaToolCall(
            name='bind_name',
            json_args='{"track_id": "t1", "name": "Alex"}',
            tool_call_id='c1',
        )}

    spoken: list[str] = []
    streaming = _llm(FunctionModel(function, stream_function=stream))
    blocking = _llm(FunctionModel(function, stream_function=stream))
    text, history = streaming.stream_turn('that is Alex', [], spoken.append)
    plain, plain_history = blocking.complete_turn('that is Alex', [])
    assert text == 'Saved that name.'
    assert plain == text
    assert spoken == ['Saved that name.']
    assert _shape(history) == _shape(plain_history)


def test_stream_failure_after_a_sentence_does_not_repeat_it():
    async def stream(messages, info: AgentInfo):
        yield 'Hi Kyle. '
        yield 'How'
        raise RuntimeError('provider down')

    def function(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('unused')])

    spoken: list[str] = []
    llm = _llm(FunctionModel(function, stream_function=stream))
    history = []
    with pytest.raises(PartialReplyError) as caught:
        llm.stream_turn('hi', history, spoken.append)
    assert spoken == ['Hi Kyle.']
    assert caught.value.spoken == 'Hi Kyle.'
    assert 'provider down' in str(caught.value)
    assert history == []


def test_stream_failure_before_a_sentence_raises_without_a_partial():
    async def stream(messages, info: AgentInfo):
        raise RuntimeError('provider down')
        yield 'nope'  # pragma: no cover

    def function(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('unused')])

    spoken: list[str] = []
    llm = _llm(FunctionModel(function, stream_function=stream))
    with pytest.raises(Exception, match='provider down') as caught:
        llm.stream_turn('hi', [], spoken.append)
    assert not isinstance(caught.value, PartialReplyError)
    assert spoken == []


def test_model_without_a_stream_still_emits_sentences_after_the_reply():
    def function(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Hi Kyle. How are you?')])

    spoken: list[str] = []
    deltas: list[str] = []
    llm = _llm(FunctionModel(function))
    text, _history = llm.stream_turn('hi', [], spoken.append, deltas.append)
    assert text == 'Hi Kyle. How are you?'
    assert spoken == ['Hi Kyle.', 'How are you?']
    # No token boundary was visible, so the caller is not told about deltas.
    assert deltas == []
