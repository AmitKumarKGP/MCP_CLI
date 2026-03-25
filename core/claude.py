import sys

from anthropic import Anthropic
from anthropic.types import Message
from openai import OpenAI

from core.openrouter_chat import (
    NormalizedMessage,
    chat_openrouter,
)

OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DEFAULT_MODEL = "anthropic/claude-3.5-sonnet"
OPENROUTER_MAX_TOKENS = 4096


class Claude:
    """Anthropic Messages API, with OpenRouter via OpenAI chat completions as fallback."""

    def __init__(
        self,
        *,
        primary_model: str | None = None,
        primary_api_key: str | None = None,
        fallback_model: str | None = None,
        fallback_api_key: str | None = None,
        fallback_base_url: str | None = None,
    ):
        self._primary_client: Anthropic | None = None
        self._openrouter_client: OpenAI | None = None
        self._primary_model = primary_model
        self._fallback_model = fallback_model
        self._using_fallback = False

        if primary_api_key:
            self._primary_client = Anthropic(api_key=primary_api_key)

        if fallback_api_key:
            base = (fallback_base_url or OPENROUTER_DEFAULT_BASE_URL).rstrip("/")
            self._openrouter_client = OpenAI(
                api_key=fallback_api_key,
                base_url=base,
            )

        if not self._primary_client and self._openrouter_client:
            self._using_fallback = True

        if not self._primary_client and not self._openrouter_client:
            raise ValueError(
                "At least one of primary_api_key (Anthropic) or "
                "fallback_api_key (OpenRouter) must be set"
            )

        if self._primary_client and not self._primary_model:
            raise ValueError("primary_model is required when using Anthropic")

        if self._openrouter_client and not self._fallback_model:
            raise ValueError("fallback_model is required when using OpenRouter")

    def _active_openrouter(self) -> bool:
        return bool(self._using_fallback and self._openrouter_client)

    def add_user_message(self, messages: list, message):
        content = (
            message.content
            if isinstance(message, (Message, NormalizedMessage))
            else message
        )
        messages.append({"role": "user", "content": content})

    def add_assistant_message(self, messages: list, message):
        content = (
            message.content
            if isinstance(message, (Message, NormalizedMessage))
            else message
        )
        messages.append({"role": "assistant", "content": content})

    def text_from_message(self, message: Message | NormalizedMessage) -> str:
        if isinstance(message, NormalizedMessage):
            parts = []
            for block in message.content:
                if isinstance(block, dict) and block.get("type") == "text":
                    t = block.get("text")
                    if t:
                        parts.append(str(t))
            return "\n".join(parts)
        return "\n".join(
            [block.text for block in message.content if block.type == "text"]
        )

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ) -> Message | NormalizedMessage:
        if stop_sequences is None:
            stop_sequences = []

        can_retry_with_openrouter = bool(
            self._primary_client and self._openrouter_client and not self._using_fallback
        )
        max_attempts = 2 if can_retry_with_openrouter else 1

        for attempt in range(max_attempts):
            try:
                if self._active_openrouter():
                    assert self._openrouter_client is not None and self._fallback_model
                    return chat_openrouter(
                        self._openrouter_client,
                        model=self._fallback_model,
                        messages=messages,
                        system=system,
                        temperature=temperature,
                        stop_sequences=stop_sequences,
                        tools=tools,
                        max_tokens=OPENROUTER_MAX_TOKENS,
                    )

                params: dict = {
                    "model": self._primary_model,
                    "max_tokens": 8000,
                    "messages": messages,
                    "temperature": temperature,
                    "stop_sequences": stop_sequences,
                }

                if thinking:
                    params["thinking"] = {
                        "type": "enabled",
                        "budget_tokens": thinking_budget,
                    }

                if tools:
                    params["tools"] = tools

                if system:
                    params["system"] = system

                assert self._primary_client is not None
                return self._primary_client.messages.create(**params)
            except Exception as e:
                if can_retry_with_openrouter and attempt == 0:
                    self._using_fallback = True
                    print(
                        "Warning: Anthropic request failed "
                        f"({e!r}); retrying with OpenRouter (chat completions).",
                        file=sys.stderr,
                    )
                    continue
                raise
