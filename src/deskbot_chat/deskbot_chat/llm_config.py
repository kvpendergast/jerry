"""Model-string and credential configuration for the Deskbot brain.

The brain stays on xAI/Grok unless a provider:model string says otherwise.
Bare names such as grok-4.3 keep working as xAI ids. google-gla: is accepted
as an alias for google:. API keys are read from the process environment and
are never logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MODEL = 'xai:grok-4.3'
DEFAULT_OLLAMA_BASE_URL = 'http://localhost:11434/v1'
OPENAI_COMPATIBLE_PREFIXES = ('openai-compatible', 'openai-compat')

# Extra names match pydantic-ai-slim optional groups.
PROVIDER_EXTRAS = {
    'xai': 'xai',
    'openai': 'openai',
    'openai-chat': 'openai',
    'openai-responses': 'openai',
    'anthropic': 'anthropic',
    'google': 'google',
    'google-gla': 'google',
    'google-cloud': 'google',
    'openrouter': 'openrouter',
    'ollama': 'openai',
    'openai-compatible': 'openai',
    'openai-compat': 'openai',
}

PROVIDER_KEY_ENVS = {
    'xai': ('XAI_API_KEY',),
    'openai': ('OPENAI_API_KEY',),
    'openai-chat': ('OPENAI_API_KEY',),
    'openai-responses': ('OPENAI_API_KEY',),
    'anthropic': ('ANTHROPIC_API_KEY',),
    'google': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
    'google-gla': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
    'google-cloud': ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
    'openrouter': ('OPENROUTER_API_KEY',),
    'ollama': ('OLLAMA_API_KEY',),
    'openai-compatible': ('DESKBOT_LLM_API_KEY', 'OPENAI_API_KEY'),
    'openai-compat': ('DESKBOT_LLM_API_KEY', 'OPENAI_API_KEY'),
}

# Local servers often ignore the key, but the OpenAI client still wants a value.
OPTIONAL_KEY_PROVIDERS = frozenset({
    'ollama',
    'openai-compatible',
    'openai-compat',
})

SECRET_ENV_NAMES = (
    'XAI_API_KEY',
    'OPENAI_API_KEY',
    'ANTHROPIC_API_KEY',
    'GOOGLE_API_KEY',
    'GEMINI_API_KEY',
    'OPENROUTER_API_KEY',
    'OLLAMA_API_KEY',
    'DESKBOT_LLM_API_KEY',
)


@dataclass(frozen=True)
class LlmConfig:
    """Resolved model selection. key_envs lists names only, never values."""

    model_id: str
    provider: str
    model_name: str
    base_url: str
    key_envs: tuple[str, ...]
    extra: str
    requires_key: bool


def env_value(name: str) -> str:
    return os.environ.get(name, '').strip()


def first_env(names: tuple[str, ...]) -> str:
    for name in names:
        value = env_value(name)
        if value:
            return value
    return ''


def normalize_model_id(raw: str) -> str:
    """Return a PydanticAI provider:model string.

    grok-4.3 stays an xAI model so existing ROS params keep working.
    google-gla: is rewritten to google: for current PydanticAI releases.
    """
    text = (raw or '').strip()
    if not text:
        return DEFAULT_MODEL
    if text == 'test' or text.startswith('test:'):
        return text
    if ':' not in text:
        # The previous brain treated `model` as a Grok id such as grok-4.3.
        return f'xai:{text}'
    provider, model_name = text.split(':', 1)
    provider = provider.strip().lower()
    model_name = model_name.strip()
    if provider in ('google-gla', 'gemini'):
        provider = 'google'
    if provider == 'grok':
        provider = 'xai'
    if provider in OPENAI_COMPATIBLE_PREFIXES:
        provider = 'openai-compatible'
    if not model_name:
        raise ValueError(f'model id {raw!r} is missing a model name')
    return f'{provider}:{model_name}'


def split_model_id(model_id: str) -> tuple[str, str]:
    normalized = normalize_model_id(model_id)
    if normalized == 'test' or normalized.startswith('test:'):
        return 'test', normalized.split(':', 1)[-1]
    provider, model_name = normalized.split(':', 1)
    return provider, model_name


def default_model_from_env() -> str:
    return env_value('DESKBOT_MODEL') or DEFAULT_MODEL


def default_base_url_from_env() -> str:
    return env_value('DESKBOT_LLM_BASE_URL') or env_value('OPENAI_BASE_URL')


def resolve_config(model: str = '', base_url: str = '') -> LlmConfig:
    model_id = normalize_model_id(model or default_model_from_env())
    provider, model_name = split_model_id(model_id)
    url = (base_url or '').strip() or default_base_url_from_env()
    if provider == 'ollama' and not url:
        url = env_value('OLLAMA_BASE_URL') or DEFAULT_OLLAMA_BASE_URL
    if url and provider in ('openai', 'openai-chat', 'openai-responses'):
        # A custom base URL is treated as an OpenAI-compatible endpoint.
        provider = 'openai-compatible'
        model_id = f'openai-compatible:{model_name}'
    extra = PROVIDER_EXTRAS.get(provider, '')
    key_envs = PROVIDER_KEY_ENVS.get(provider, ())
    requires_key = provider not in OPTIONAL_KEY_PROVIDERS and provider != 'test'
    return LlmConfig(
        model_id=model_id,
        provider=provider,
        model_name=model_name,
        base_url=url,
        key_envs=key_envs,
        extra=extra,
        requires_key=requires_key,
    )


def credentials_ready(config: LlmConfig) -> bool:
    if not config.requires_key:
        return True
    return bool(first_env(config.key_envs))


def missing_credentials_message(config: LlmConfig) -> str:
    if config.provider == 'xai':
        return "Brain is running but XAI_API_KEY is not set, so I can't answer."
    names = ' or '.join(config.key_envs) if config.key_envs else 'an API key'
    return f"Brain is running but {names} is not set, so I can't answer."


def missing_extra_message(config: LlmConfig) -> str:
    extra = config.extra or config.provider
    return (
        f'PydanticAI extra {extra!r} is not installed. '
        f'Install it with: pip install "pydantic-ai-slim[{extra}]"'
    )


def redact_secrets(text: str) -> str:
    """Replace any configured API key values in text. Never logs the keys."""
    redacted = str(text)
    for name in SECRET_ENV_NAMES:
        value = env_value(name)
        if value:
            redacted = redacted.replace(value, '***')
    return redacted


def compatible_api_key() -> str:
    return first_env(('DESKBOT_LLM_API_KEY', 'OPENAI_API_KEY', 'OLLAMA_API_KEY')) or 'ollama'
