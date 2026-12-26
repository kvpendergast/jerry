"""PydanticAI chat layer for brain_node.

complete_turn() runs one worker-thread call: tool loop, conversation history
in, spoken string out. stream_turn() is the same turn, but model text is
read from the streamed model request and each finished sentence is handed to
the caller while the rest is still generating.

Tools that already chose a sentence return {"say": "..."}. After those
tools run, this layer speaks that sentence and does not wait on another
model round. History stored for a streamed turn matches the non-streaming
turn: the same tool calls, tool returns, and assistant text.
"""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable, Sequence
from typing import Any

from pydantic_ai import Agent, Tool
from pydantic_ai.exceptions import RunCancelled
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    ToolCallPartDelta,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import UsageLimitExceeded, UsageLimits
from pydantic_graph import End

from deskbot_chat.llm_config import (
    LlmConfig,
    compatible_api_key,
    credentials_ready,
    missing_credentials_message,
    missing_extra_message,
    redact_secrets,
    resolve_config,
)
from deskbot_chat.sentences import SentenceBuffer, split_sentences

# Keep the robot process quiet and offline-friendly.
os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')

HTTP_TIMEOUT = 30
MAX_TOOL_ROUNDS = 5
MAX_TURNS = 20
TEMPERATURE = 0.2
TOOL_LIMIT_REPLY = 'I hit the tool-call limit before I could finish.'


class LlmError(RuntimeError):
    """A model or provider failure safe to log after redaction."""


class PartialReplyError(LlmError):
    """The stream failed after one or more sentences were already spoken.

    spoken is those sentences joined. The caller publishes that text once
    and does not emit the sentences again. History is left unchanged.
    """

    def __init__(self, spoken: str, detail: str = '') -> None:
        super().__init__(detail or 'stream failed after a partial reply')
        self.spoken = spoken


def user_request(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text)])


def assistant_text(text: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=text)])


def _is_user_turn_start(message: ModelMessage) -> bool:
    if not isinstance(message, ModelRequest):
        return False
    return any(isinstance(part, UserPromptPart) for part in message.parts)


def trim_history(history: Sequence[ModelMessage], max_turns: int = MAX_TURNS) -> list[ModelMessage]:
    """Keep the latest max_turns user turns, matching the previous brain."""
    turns: list[list[ModelMessage]] = []
    current: list[ModelMessage] = []
    for message in history:
        if _is_user_turn_start(message) and current:
            turns.append(current)
            current = [message]
        else:
            current.append(message)
    if current:
        turns.append(current)
    if len(turns) > max_turns:
        turns = turns[-max_turns:]
    trimmed: list[ModelMessage] = []
    for turn in turns:
        trimmed.extend(turn)
    return trimmed


def _short_circuit(agent_run: Any, node: Any, said: str) -> tuple[str, list[ModelMessage]]:
    """Speak the tool sentence and store it the same way complete_turn does."""
    new_history = list(agent_run.all_messages())
    new_history.append(node.request)
    new_history.append(assistant_text(said))
    return said, new_history


def _emit_block(text: str, on_sentence: Callable[[str], None]) -> None:
    for sentence in split_sentences(text):
        on_sentence(sentence)


def _has_tool_return(messages: Sequence[ModelMessage]) -> bool:
    for message in messages:
        for part in getattr(message, 'parts', ()):
            if isinstance(part, ToolReturnPart):
                return True
    return False


def history_after_cancel(
    snapshot: Sequence[ModelMessage],
    user_text: str,
    spoken: Sequence[str],
    run_messages: Sequence[ModelMessage] | None = None,
) -> tuple[str, list[ModelMessage]]:
    """History after a barge-in.

    The assistant text is only the sentences that were published. A tool call
    that already finished stays in the run's messages, with that spoken text
    in place of any partial model response the cancel cut off. When nothing
    was spoken and no tool finished, the user line is kept and there is no
    assistant message.
    """
    spoken_text = ' '.join(part.strip() for part in spoken if part and part.strip()).strip()
    if run_messages and _has_tool_return(run_messages):
        history = list(run_messages)
        if spoken_text:
            if history and isinstance(history[-1], ModelResponse) and not any(
                isinstance(part, ToolCallPart) for part in history[-1].parts
            ):
                history[-1] = assistant_text(spoken_text)
            else:
                history.append(assistant_text(spoken_text))
        return spoken_text, trim_history(history)
    history = list(snapshot)
    history.append(user_request(user_text))
    if spoken_text:
        history.append(assistant_text(spoken_text))
    return spoken_text, trim_history(history)


def say_from_parts(parts: Sequence[Any]) -> str | None:
    said = []
    for part in parts:
        if not isinstance(part, ToolReturnPart):
            continue
        content = part.content
        if isinstance(content, dict) and content.get('say'):
            said.append(str(content['say']))
    return said[-1] if said else None


def build_model(config: LlmConfig):
    """Build a PydanticAI model from config. Raises ImportError if an extra is missing."""
    if config.provider == 'test':
        from pydantic_ai.models.test import TestModel
        return TestModel(custom_output_text='', call_tools=[])

    if config.provider == 'ollama':
        from pydantic_ai.models.ollama import OllamaModel
        from pydantic_ai.providers.ollama import OllamaProvider
        api_key = compatible_api_key() if config.base_url else None
        provider = OllamaProvider(base_url=config.base_url or None, api_key=api_key)
        return OllamaModel(config.model_name, provider=provider)

    if config.provider == 'openai-compatible':
        if not config.base_url:
            raise LlmError(
                'openai-compatible models need DESKBOT_LLM_BASE_URL or the base_url ROS parameter')
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
        provider = OpenAICompatibleProvider(
            'deskbot',
            base_url=config.base_url,
            api_key=compatible_api_key(),
        )
        return OpenAIChatModel(config.model_name, provider=provider)

    from pydantic_ai.models import infer_model
    return infer_model(config.model_id)


class DeskbotLlm:
    """One agent bound to a model, prompt, and brain tools."""

    def __init__(
        self,
        *,
        model: Any = None,
        config: LlmConfig | None = None,
        instructions: str = '',
        tools: Sequence[Tool | Any] = (),
        deps: Any = None,
    ) -> None:
        self.config = config or resolve_config()
        self.instructions = instructions
        self.tools = list(tools)
        self.deps = deps
        self._loop: asyncio.AbstractEventLoop | None = None
        self._model = model
        self._run_lock = threading.Lock()
        self._active_run: Any = None
        self.agent: Agent | None = None
        self.ready = False
        self.not_ready_reason = ''
        if model is not None:
            self._build_agent(model)
            return
        if not credentials_ready(self.config):
            self.not_ready_reason = missing_credentials_message(self.config)
            return
        try:
            built = build_model(self.config)
        except ImportError:
            self.not_ready_reason = missing_extra_message(self.config)
            return
        except Exception as exc:  # noqa: BLE001 — stay up and speak a safe error
            self.not_ready_reason = redact_secrets(str(exc))
            return
        self._build_agent(built)

    def _build_agent(self, model: Any) -> None:
        self._model = model
        self.agent = Agent(
            model,
            instructions=self.instructions,
            tools=self.tools,
            model_settings={'temperature': TEMPERATURE, 'timeout': HTTP_TIMEOUT},
        )
        self.ready = True
        self.not_ready_reason = ''

    def use_model(self, model: Any) -> None:
        """Swap in TestModel or FunctionModel. Used by unit tests."""
        self._build_agent(model)

    def close(self) -> None:
        """Close the worker-thread event loop, if one was created."""
        if self._loop is not None and not self._loop.is_closed():
            self._loop.close()
        self._loop = None

    def remember_user(self, text: str, history: list[ModelMessage]) -> list[ModelMessage]:
        history = list(history)
        history.append(user_request(text))
        return trim_history(history)

    def complete_turn(self, text: str, history: list[ModelMessage]) -> tuple[str, list[ModelMessage]]:
        """Run one non-streaming turn on the brain worker thread."""
        return self._run(self._complete_turn(text, history))

    def cancel_active(self) -> None:
        """Stop the model stream for the turn running on the worker, if any.

        Safe from another thread. A no-op when nothing is streaming.
        """
        with self._run_lock:
            run = self._active_run
        if run is not None:
            run.cancel()

    def _set_active_run(self, run: Any) -> None:
        with self._run_lock:
            self._active_run = run

    def stream_turn(
        self,
        text: str,
        history: list[ModelMessage],
        on_sentence: Callable[[str], None],
        on_text: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[str, list[ModelMessage]]:
        """Run one turn and call on_sentence as each sentence completes.

        on_text receives each streamed text fragment so the caller can stamp
        the first token. A model with no stream implementation falls back to
        complete_turn and then splits the finished reply. History matches
        complete_turn for the same tool calls and spoken text.

        should_stop, when it returns true, cancels the in-flight model stream
        and returns only the sentences already handed to on_sentence. A model
        with no stream is allowed to finish, and any sentence not yet handed
        over is dropped.

        Raises PartialReplyError when some sentences were already delivered
        and the stream then fails. Raises LlmError when it fails first.
        """
        if not self._supports_streaming():
            reply, new_history = self.complete_turn(text, history)
            spoken: list[str] = []
            for sentence in split_sentences(reply):
                if should_stop is not None and should_stop():
                    return history_after_cancel(history, text, spoken)
                spoken.append(sentence)
                on_sentence(sentence)
            if should_stop is not None and should_stop():
                return history_after_cancel(history, text, spoken)
            return reply, new_history
        return self._run(self._stream_turn(text, history, on_sentence, on_text, should_stop))

    def _supports_streaming(self) -> bool:
        """FunctionModel can stream only when a stream_function was given."""
        model = self._model
        if model is None:
            return False
        if 'stream_function' in getattr(model, '__dict__', {}) and model.stream_function is None:
            return False
        return True

    def _run(self, coro):
        loop = self._ensure_loop()
        return loop.run_until_complete(coro)

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    async def _complete_turn(
        self,
        text: str,
        history: list[ModelMessage],
    ) -> tuple[str, list[ModelMessage]]:
        if self.agent is None or not self.ready:
            raise LlmError(self.not_ready_reason or 'LLM is not ready')
        snapshot = list(history)
        try:
            reply, new_history = await self._run_agent(text, snapshot)
        except UsageLimitExceeded:
            history = list(snapshot)
            history.append(user_request(text))
            history.append(assistant_text(TOOL_LIMIT_REPLY))
            return TOOL_LIMIT_REPLY, trim_history(history)
        except Exception as exc:
            raise LlmError(redact_secrets(str(exc))) from None
        return reply, trim_history(new_history)

    async def _stream_turn(
        self,
        text: str,
        history: list[ModelMessage],
        on_sentence: Callable[[str], None],
        on_text: Callable[[str], None] | None,
        should_stop: Callable[[], bool] | None = None,
    ) -> tuple[str, list[ModelMessage]]:
        if self.agent is None or not self.ready:
            raise LlmError(self.not_ready_reason or 'LLM is not ready')
        snapshot = list(history)
        spoken: list[str] = []

        def deliver(sentence: str) -> None:
            if should_stop is not None and should_stop():
                return
            spoken.append(sentence)
            on_sentence(sentence)

        try:
            reply, new_history = await self._run_agent_stream(
                text, snapshot, deliver, on_text, should_stop, spoken)
        except RunCancelled as exc:
            run_messages = exc.all_messages()
            return history_after_cancel(snapshot, text, spoken, run_messages)
        except asyncio.CancelledError as exc:
            if should_stop is None or not should_stop():
                raise
            cancelled = RunCancelled.from_cancellation(exc)
            run_messages = None if cancelled is None else cancelled.all_messages()
            return history_after_cancel(snapshot, text, spoken, run_messages)
        except Exception as exc:
            # Cancelling the run can surface as a stream error while the
            # context tears down. The caller asked to stop, so keep the
            # sentences already published instead of failing the turn.
            if should_stop is not None and should_stop():
                run_messages = None
                cancelled = RunCancelled.from_cancellation(exc)
                if cancelled is not None:
                    run_messages = cancelled.all_messages()
                return history_after_cancel(snapshot, text, spoken, run_messages)
            if isinstance(exc, UsageLimitExceeded):
                kept = list(snapshot)
                kept.append(user_request(text))
                kept.append(assistant_text(TOOL_LIMIT_REPLY))
                if TOOL_LIMIT_REPLY not in spoken:
                    _emit_block(TOOL_LIMIT_REPLY, deliver)
                return TOOL_LIMIT_REPLY, trim_history(kept)
            detail = str(exc) if isinstance(exc, LlmError) else redact_secrets(str(exc))
            if spoken:
                raise PartialReplyError(' '.join(spoken), detail) from None
            raise LlmError(detail) from None
        return reply, trim_history(new_history)

    async def _run_agent(
        self,
        text: str,
        history: list[ModelMessage],
    ) -> tuple[str, list[ModelMessage]]:
        assert self.agent is not None
        async with self.agent.iter(
            text,
            deps=self.deps,
            message_history=history,
            usage_limits=UsageLimits(request_limit=MAX_TOOL_ROUNDS),
        ) as agent_run:
            node = agent_run.next_node
            while not isinstance(node, End):
                if Agent.is_model_request_node(node):
                    said = say_from_parts(node.request.parts)
                    if said:
                        return _short_circuit(agent_run, node, said)
                node = await agent_run.next(node)
            result = agent_run.result
            output = '' if result is None else str(result.output or '').strip()
            return output, list(agent_run.all_messages())

    async def _run_agent_stream(
        self,
        text: str,
        history: list[ModelMessage],
        on_sentence: Callable[[str], None],
        on_text: Callable[[str], None] | None,
        should_stop: Callable[[], bool] | None = None,
        spoken: list[str] | None = None,
    ) -> tuple[str, list[ModelMessage]]:
        """Same graph as _run_agent, streaming each model request.

        When should_stop is set, the model stream is cancelled and this
        returns only what on_sentence already accepted. spoken is that list,
        kept so a RunCancelled raised while leaving the run still has it.
        """
        assert self.agent is not None
        cancelled = False
        async with self.agent.iter(
            text,
            deps=self.deps,
            message_history=history,
            usage_limits=UsageLimits(request_limit=MAX_TOOL_ROUNDS),
        ) as agent_run:
            self._set_active_run(agent_run)
            try:
                async for node in agent_run:
                    if should_stop is not None and should_stop():
                        agent_run.cancel()
                        cancelled = True
                        break
                    if not Agent.is_model_request_node(node):
                        continue
                    said = say_from_parts(node.request.parts)
                    if said:
                        if should_stop is not None and should_stop():
                            agent_run.cancel()
                            cancelled = True
                            break
                        _emit_block(said, on_sentence)
                        return _short_circuit(agent_run, node, said)
                    stopped = await self._stream_model_text(
                        node, agent_run, on_sentence, on_text, should_stop)
                    if stopped:
                        agent_run.cancel()
                        cancelled = True
                        break
                if cancelled:
                    # Let a same-thread cancel() land before we build a result.
                    await asyncio.sleep(0)
            finally:
                self._set_active_run(None)
        if cancelled:
            return history_after_cancel(history, text, spoken or [])
        result = agent_run.result
        output = '' if result is None else str(result.output or '').strip()
        return output, list(agent_run.all_messages())

    async def _stream_model_text(
        self,
        node: Any,
        agent_run: Any,
        on_sentence: Callable[[str], None],
        on_text: Callable[[str], None] | None,
        should_stop: Callable[[], bool] | None = None,
    ) -> bool:
        """Read one model stream. Text is spoken; a tool call is not.

        Returns true when the caller asked to stop. The next event is not
        pulled after that, so the model stream is closed instead of drained.
        """
        splitter = SentenceBuffer()
        speak = True
        stopped = False
        async with node.stream(agent_run.ctx) as handle:
            iterator = handle.__aiter__()
            while True:
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                try:
                    event = await iterator.__anext__()
                except StopAsyncIteration:
                    break
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                kind, fragment = _stream_fragment(event)
                if kind == 'tool':
                    # This response is a tool call. Drop any unfinished
                    # preamble. Sentences already spoken stay spoken.
                    speak = False
                    splitter = SentenceBuffer()
                    continue
                if kind != 'text' or not speak or not fragment:
                    continue
                if on_text is not None:
                    on_text(fragment)
                for sentence in splitter.push(fragment):
                    on_sentence(sentence)
                    if should_stop is not None and should_stop():
                        stopped = True
                        break
                if stopped:
                    break
        if speak and not stopped:
            for sentence in splitter.flush():
                on_sentence(sentence)
        return stopped


def _stream_fragment(event: Any) -> tuple[str, str]:
    """Classify one model stream event as text, a tool call, or neither."""
    if isinstance(event, PartStartEvent):
        part = event.part
        if isinstance(part, TextPart) and part.content:
            return 'text', part.content
        if isinstance(part, ToolCallPart):
            return 'tool', ''
        return '', ''
    if isinstance(event, PartDeltaEvent):
        delta = event.delta
        if isinstance(delta, TextPartDelta) and delta.content_delta:
            return 'text', delta.content_delta
        if isinstance(delta, ToolCallPartDelta):
            return 'tool', ''
    return '', ''
