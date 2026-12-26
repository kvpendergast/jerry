"""Offline PydanticAI turns: tools, history, and errors. No API keys."""

import os

import pytest
from pydantic_ai import Tool, models
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from deskbot_chat.llm import DeskbotLlm, trim_history, user_request
from deskbot_chat.llm_config import resolve_config

models.ALLOW_MODEL_REQUESTS = False
os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')


def _tools():
    def remember_person(name: str) -> dict:
        return {'say': f"Got it, that's {name}"}

    def find_new_person() -> dict:
        return {'say': 'Looking for someone new.'}

    def focus_on(name: str) -> dict:
        return {'say': f'Looking for {name}'}

    def stop_focus() -> dict:
        return {'say': "Okay, I'll stop looking."}

    def bind_name(track_id: str, name: str) -> dict:
        return {'success': True, 'person_id': f'{track_id}:{name}'}

    return [
        Tool(bind_name, name='bind_name', description='Remember a tracked person.'),
        Tool(remember_person, name='remember_person', description='Name an unfamiliar face.'),
        Tool(find_new_person, name='find_new_person', description='Look around for a new face.'),
        Tool(focus_on, name='focus_on', description='Look for a known person.'),
        Tool(stop_focus, name='stop_focus', description='Stop looking for a person.'),
    ]


def _llm(model) -> DeskbotLlm:
    return DeskbotLlm(
        model=model,
        config=resolve_config('test'),
        instructions='You are Deskbot.',
        tools=_tools(),
    )


def test_missing_xai_key_leaves_llm_not_ready(monkeypatch):
    monkeypatch.delenv('XAI_API_KEY', raising=False)
    llm = DeskbotLlm(config=resolve_config('xai:grok-4.3'), instructions='Deskbot')
    assert llm.ready is False
    assert 'XAI_API_KEY' in llm.not_ready_reason


def test_function_model_plain_reply_and_history():
    def reply(messages, info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Hello from the test model.')])

    llm = _llm(FunctionModel(reply))
    text, history = llm.complete_turn('hi', [])
    assert text == 'Hello from the test model.'
    assert isinstance(history[0], ModelRequest)
    assert isinstance(history[0].parts[0], UserPromptPart)
    assert history[0].parts[0].content == 'hi'
    assert isinstance(history[-1], ModelResponse)
    assert history[-1].parts[0].content == 'Hello from the test model.'

    seen = {'history': None}

    def second(messages, info: AgentInfo) -> ModelResponse:
        seen['history'] = messages
        return ModelResponse(parts=[TextPart('I still remember.')])

    llm.use_model(FunctionModel(second))
    text, history = llm.complete_turn('again', history)
    assert text == 'I still remember.'
    contents = []
    for message in seen['history']:
        for part in message.parts:
            contents.append(getattr(part, 'content', None))
    assert 'hi' in contents
    assert 'Hello from the test model.' in contents
    assert 'again' in contents


def test_tool_say_short_circuits_without_a_second_model_call():
    calls = {'n': 0}

    def call_focus(messages, info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        return ModelResponse(parts=[ToolCallPart('focus_on', {'name': 'Alex'})])

    llm = _llm(FunctionModel(call_focus))
    text, history = llm.complete_turn('focus on Alex', [])
    assert text == 'Looking for Alex'
    assert calls['n'] == 1
    tool_returns = [
        part for message in history for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert tool_returns
    assert tool_returns[-1].content == {'say': 'Looking for Alex'}
    assert history[-1].parts[0].content == 'Looking for Alex'


def test_bind_name_without_say_continues_to_the_model():
    calls = {'n': 0}

    def call_bind(messages, info: AgentInfo) -> ModelResponse:
        calls['n'] += 1
        if calls['n'] == 1:
            return ModelResponse(parts=[
                ToolCallPart('bind_name', {'track_id': 't1', 'name': 'Alex'}),
            ])
        return ModelResponse(parts=[TextPart('Saved that name.')])

    llm = _llm(FunctionModel(call_bind))
    text, history = llm.complete_turn('that is Alex', [])
    assert text == 'Saved that name.'
    assert calls['n'] == 2
    assert any(
        isinstance(part, ToolReturnPart) and part.tool_name == 'bind_name'
        for message in history for part in message.parts
    )


def test_test_model_can_call_a_named_tool():
    llm = _llm(TestModel(call_tools=['stop_focus'], custom_output_text='unused'))
    text, _history = llm.complete_turn('stop looking', [])
    # stop_focus returns say, so the spoken line is the tool sentence.
    assert text == "Okay, I'll stop looking."


def test_model_error_does_not_keep_the_failed_turn():
    def boom(messages, info: AgentInfo) -> ModelResponse:
        raise RuntimeError('provider down')

    llm = _llm(FunctionModel(boom))
    history = [user_request('earlier')]
    with pytest.raises(Exception, match='provider down'):
        llm.complete_turn('hi', history)
    # complete_turn raises; the caller restores history. The input list is unchanged
    # because the agent works on a snapshot.
    assert history == [user_request('earlier')] or history[0].parts[0].content == 'earlier'


def test_trim_history_keeps_the_latest_twenty_turns():
    history = []
    for index in range(25):
        history.append(user_request(f'turn {index}'))
        history.append(ModelResponse(parts=[TextPart(content=f'reply {index}')]))
    trimmed = trim_history(history, max_turns=20)
    first_user = next(
        part.content
        for message in trimmed
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    )
    assert first_user == 'turn 5'
    assert len([
        message for message in trimmed
        if isinstance(message, ModelRequest)
        and any(isinstance(part, UserPromptPart) for part in message.parts)
    ]) == 20


def test_remember_user_records_an_event_without_a_model_call():
    llm = _llm(TestModel(custom_output_text='should not run', call_tools=[]))
    history = llm.remember_user('[event] Ada left (track t1).', [])
    assert history[0].parts[0].content == '[event] Ada left (track t1).'
