# SPDX-License-Identifier: Apache-2.0
"""LLM clients with structured (JSON-schema) output, shared by answer generation, reranking and judging.

Credentials are read by the provider SDKs: for Anthropic an ``ANTHROPIC_API_KEY`` or a profile written by
``ant auth login``; for OpenAI ``OPENAI_API_KEY``. ``base_url`` points the OpenAI client at any compatible
server (vLLM, Ollama, LM Studio), so answers can be generated without data leaving the machine.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEFAULT_ANTHROPIC_MODEL = 'claude-haiku-5-5'
# USD per million tokens (input, output); used only for cost estimates printed by the benchmarks.
PRICES = {'claude-haiku-5-5': (0.10, 0.50)}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    provider: str
    model: str

    def structured(self, system: str, user: str, schema: dict) -> tuple[dict, Usage]: ...


class AnthropicClient:
    """Anthropic Messages API with structured output.

    Uses native structured outputs (``output_config.format`` = JSON schema) when the installed SDK supports it,
    otherwise a forced tool call whose ``input_schema`` is the response schema. ``temperature`` is sent only if
    set explicitly, because current SDKs and models no longer accept it.
    """
    provider = 'anthropic'

    def __init__(self, model: str | None = None, *, api_key: str | None = None, max_tokens: int = 4096,
                 temperature: float | None = None, mode: str = 'auto', client: Any = None):
        self.model = model or os.environ.get('ESEARCH_ANTHROPIC_MODEL', DEFAULT_ANTHROPIC_MODEL)
        self.max_tokens, self.temperature = max_tokens, temperature
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
        self._client = client
        if mode == 'auto':
            import inspect
            try:
                params = inspect.signature(client.messages.create).parameters
            except (TypeError, ValueError):
                params = {}
            mode = 'native' if 'output_config' in params else 'tool'
        if mode not in ('native', 'tool'):
            raise ValueError("mode must be 'auto', 'native' or 'tool'")
        self.mode = mode

    def structured(self, system, user, schema):
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=system,
                      messages=[{'role': 'user', 'content': user}])
        if self.mode == 'native':
            kwargs['output_config'] = {'format': {'type': 'json_schema', 'schema': schema}}
        else:
            kwargs['tools'] = [{'name': 'record_output', 'description': 'Record the structured result.',
                                'input_schema': schema}]
            kwargs['tool_choice'] = {'type': 'tool', 'name': 'record_output'}
        if self.temperature is not None:
            kwargs['temperature'] = self.temperature
        resp = self._client.messages.create(**kwargs)
        if resp.stop_reason == 'max_tokens':
            raise ValueError('Model output truncated (max_tokens); raise max_tokens')
        if resp.stop_reason == 'refusal':
            raise ValueError('Model refused the request')
        usage = Usage(resp.usage.input_tokens, resp.usage.output_tokens)
        if self.mode == 'native':
            text = ''.join(getattr(b, 'text', '') for b in resp.content if getattr(b, 'type', None) == 'text')
            if not text:
                raise ValueError('Model returned no structured output')
            return json.loads(text), usage
        block = next((b for b in resp.content if getattr(b, 'type', None) == 'tool_use'), None)
        if block is None:
            raise ValueError('Model did not return the structured tool call')
        return dict(block.input), usage


class OpenAIClient:
    """OpenAI Chat Completions with strict json_schema; ``base_url`` covers vLLM, Ollama, LM Studio, etc."""
    provider = 'openai'

    def __init__(self, model: str | None = None, *, api_key: str | None = None, base_url: str | None = None,
                 max_tokens: int = 4096, temperature: float | None = 0.0, client: Any = None):
        self.model = model or os.environ.get('ESEARCH_OPENAI_MODEL')
        if not self.model:
            raise ValueError('Set --model (or ESEARCH_OPENAI_MODEL) for the openai backend')
        self.max_tokens, self.temperature = max_tokens, temperature
        # Self-hosted OpenAI-compatible servers generally still expect the older max_tokens name.
        self._token_param = 'max_tokens' if base_url else 'max_completion_tokens'
        if client is None:
            import openai
            client = openai.OpenAI(api_key=api_key or ('not-needed' if base_url else None), base_url=base_url)
        self._client = client

    def structured(self, system, user, schema):
        kwargs = dict(model=self.model, **{self._token_param: self.max_tokens},
                      messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                      response_format={'type': 'json_schema',
                                       'json_schema': {'name': 'structured_output', 'strict': True, 'schema': schema}})
        if self.temperature is not None:
            kwargs['temperature'] = self.temperature
        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        if choice.finish_reason != 'stop' or getattr(choice.message, 'refusal', None):
            raise ValueError(f'Incomplete or refused model response ({choice.finish_reason})')
        usage = getattr(resp, 'usage', None)
        return json.loads(choice.message.content), Usage(getattr(usage, 'prompt_tokens', 0) or 0,
                                                          getattr(usage, 'completion_tokens', 0) or 0)



def anthropic_credentials_available() -> bool:
    """True if the Anthropic SDK can find credentials: an API key or token in the environment, a named or
    active profile written by ``ant auth login``, or workload identity federation variables."""
    env = os.environ
    if env.get('ANTHROPIC_API_KEY') or env.get('ANTHROPIC_AUTH_TOKEN') or env.get('ANTHROPIC_PROFILE'):
        return True
    if (env.get('ANTHROPIC_IDENTITY_TOKEN') or env.get('ANTHROPIC_IDENTITY_TOKEN_FILE')) and env.get('ANTHROPIC_FEDERATION_RULE_ID'):
        return True
    config_dir = Path(env.get('ANTHROPIC_CONFIG_DIR') or Path.home() / '.config' / 'anthropic')
    active = config_dir / 'active_config'
    profile = active.read_text().strip() if active.is_file() else 'default'
    return (config_dir / 'configs' / f'{profile or "default"}.json').is_file()


def make_client(backend: str = 'auto', model: str | None = None, base_url: str | None = None) -> LLMClient | None:
    """``anthropic``, ``openai`` (also any OpenAI-compatible ``base_url``), ``none``, or ``auto``:
    Anthropic if credentials are present, otherwise no LLM (extractive answers)."""
    if backend == 'none':
        return None
    if backend == 'auto':
        if base_url or os.environ.get('ESEARCH_OPENAI_MODEL'):
            backend = 'openai'
        elif anthropic_credentials_available():
            backend = 'anthropic'
        else:
            return None
    if backend == 'anthropic':
        if not anthropic_credentials_available():
            raise RuntimeError('No Anthropic credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.')
        return AnthropicClient(model)
    if backend == 'openai':
        return OpenAIClient(model, base_url=base_url)
    raise ValueError(f'Unknown LLM backend {backend!r}')


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = PRICES.get(model)
    return None if price is None else (input_tokens * price[0] + output_tokens * price[1]) / 1e6
