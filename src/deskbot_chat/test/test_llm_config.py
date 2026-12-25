"""Model string, provider extras, and credential names. No network calls."""

import os

import pytest

from deskbot_chat.llm_config import (
    DEFAULT_MODEL,
    credentials_ready,
    missing_credentials_message,
    normalize_model_id,
    redact_secrets,
    resolve_config,
)


@pytest.fixture(autouse=True)
def _clean_llm_env(monkeypatch):
    for name in (
        'DESKBOT_MODEL',
        'DESKBOT_LLM_BASE_URL',
        'DESKBOT_LLM_API_KEY',
        'OPENAI_BASE_URL',
        'OPENAI_API_KEY',
        'XAI_API_KEY',
        'ANTHROPIC_API_KEY',
        'GOOGLE_API_KEY',
        'GEMINI_API_KEY',
        'OPENROUTER_API_KEY',
        'OLLAMA_BASE_URL',
        'OLLAMA_API_KEY',
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_model_is_xai_grok():
    config = resolve_config()
    assert config.model_id == DEFAULT_MODEL
    assert config.provider == 'xai'
    assert config.model_name == 'grok-4.3'
    assert config.extra == 'xai'
    assert config.key_envs == ('XAI_API_KEY',)
    assert config.requires_key is True


def test_bare_grok_id_stays_on_xai():
    assert normalize_model_id('grok-4.3') == 'xai:grok-4.3'
    config = resolve_config('grok-4.3')
    assert config.provider == 'xai'
    assert config.model_name == 'grok-4.3'


@pytest.mark.parametrize(
    ('raw', 'model_id', 'provider', 'extra', 'key_envs'),
    [
        ('openai:gpt-4.1', 'openai:gpt-4.1', 'openai', 'openai', ('OPENAI_API_KEY',)),
        (
            'anthropic:claude-sonnet-4-5',
            'anthropic:claude-sonnet-4-5',
            'anthropic',
            'anthropic',
            ('ANTHROPIC_API_KEY',),
        ),
        (
            'google:gemini-2.5-flash',
            'google:gemini-2.5-flash',
            'google',
            'google',
            ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
        ),
        (
            'google-gla:gemini-2.5-flash',
            'google:gemini-2.5-flash',
            'google',
            'google',
            ('GOOGLE_API_KEY', 'GEMINI_API_KEY'),
        ),
        (
            'openrouter:openai/gpt-4.1',
            'openrouter:openai/gpt-4.1',
            'openrouter',
            'openrouter',
            ('OPENROUTER_API_KEY',),
        ),
        ('ollama:llama3.2', 'ollama:llama3.2', 'ollama', 'openai', ('OLLAMA_API_KEY',)),
    ],
)
def test_provider_model_strings(raw, model_id, provider, extra, key_envs):
    config = resolve_config(raw)
    assert config.model_id == model_id
    assert config.provider == provider
    assert config.extra == extra
    assert config.key_envs == key_envs


def test_deskbot_model_env_overrides_default(monkeypatch):
    monkeypatch.setenv('DESKBOT_MODEL', 'openai:gpt-4.1')
    config = resolve_config()
    assert config.model_id == 'openai:gpt-4.1'


def test_custom_base_url_uses_openai_compatible_provider():
    config = resolve_config('openai:local-model', 'http://localhost:8000/v1')
    assert config.provider == 'openai-compatible'
    assert config.model_id == 'openai-compatible:local-model'
    assert config.base_url == 'http://localhost:8000/v1'
    assert config.requires_key is False
    assert config.extra == 'openai'


def test_ollama_defaults_to_local_base_url():
    config = resolve_config('ollama:llama3.2')
    assert config.base_url == 'http://localhost:11434/v1'
    assert config.requires_key is False
    assert credentials_ready(config) is True


def test_xai_credentials_use_existing_env_name(monkeypatch):
    config = resolve_config('xai:grok-4.3')
    assert credentials_ready(config) is False
    assert missing_credentials_message(config) == (
        "Brain is running but XAI_API_KEY is not set, so I can't answer."
    )
    monkeypatch.setenv('XAI_API_KEY', 'secret-xai-key')
    assert credentials_ready(config) is True


def test_gemini_accepts_google_or_gemini_key(monkeypatch):
    config = resolve_config('google:gemini-2.5-flash')
    assert credentials_ready(config) is False
    monkeypatch.setenv('GEMINI_API_KEY', 'secret-gemini-key')
    assert credentials_ready(config) is True


def test_redact_secrets_never_leaves_the_key(monkeypatch):
    monkeypatch.setenv('XAI_API_KEY', 'secret-xai-key')
    text = redact_secrets('Authorization failed for secret-xai-key')
    assert 'secret-xai-key' not in text
    assert '***' in text
    assert os.environ['XAI_API_KEY'] == 'secret-xai-key'
