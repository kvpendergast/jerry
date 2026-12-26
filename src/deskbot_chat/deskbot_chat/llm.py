"""PydanticAI chat layer for brain_node.

complete_turn() is the path brain_node uses today: one worker-thread call,
tool loop, conversation history in, spoken string out. stream_turn() is the
hook for a later TTS PR; it uses the same agent, history, and tool
short-circuit so token or sentence streaming can be wired without changing
the ROS node boundary.

Tools that already chose a sentence return {"say": "..."}. After those
tools run, this layer speaks that sentence and does not wait on another
model round.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Sequence
from typing import Any

from pydantic_ai import Agent, Tool
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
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

    async def stream_turn(
        self,
        text: str,
        history: list[ModelMessage],
    ) -> AsyncIterator[str]:
        """Yield spoken text for a future TTS node.

        Tool-chosen sentences are yielded as soon as the tool returns. Other
        replies currently yield the finished turn; a later change can stream
        tokens from Agent.run_stream / run_stream_events without touching
        brain_node tools or attention.
        """
        reply, _history = await self._complete_turn(text, history)
        if reply:
            yield reply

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

    async def _run_agent(
        self,
        text: str,
        history: list[ModelMessage],
    ) -> tuple[str, list[ModelMessage]]:
        assert self.agent is not None
        said = None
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
                        new_history = list(agent_run.all_messages())
                        new_history.append(node.request)
                        new_history.append(assistant_text(said))
                        return said, new_history
                node = await agent_run.next(node)
            result = agent_run.result
            output = '' if result is None else str(result.output or '').strip()
            return output, list(agent_run.all_messages())
