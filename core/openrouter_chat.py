"""Map Anthropic-style message/tool shapes to OpenRouter (OpenAI chat completions)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, List, Optional

from openai import APIError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletion


def _is_openrouter_rate_limit(err: Exception) -> bool:
    if isinstance(err, RateLimitError):
        return True
    if isinstance(err, APIError) and getattr(err, "status_code", None) == 429:
        return True
    return False


OPENROUTER_RATE_LIMIT_RETRIES = 4
OPENROUTER_RATE_LIMIT_BASE_DELAY_S = 1.5


def _get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _block_type(block: Any) -> Optional[str]:
    return _get(block, "type")


def _concat_text_from_blocks(blocks: List[Any]) -> str:
    parts: list[str] = []
    for b in blocks:
        if _block_type(b) == "text":
            t = _get(b, "text")
            if t:
                parts.append(str(t))
    return "\n".join(parts)


def anthropic_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t in tools:
        schema = t.get("input_schema") or {"type": "object", "properties": {}}
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description") or "",
                    "parameters": schema,
                },
            }
        )
    return out


def anthropic_history_to_openai_messages(
    messages: list[dict[str, Any]],
    system: Optional[str],
) -> list[dict[str, Any]]:
    """Convert Anthropic MessageParam-style history to OpenAI chat messages."""
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})

    for m in messages:
        role = m.get("role")
        content = m.get("content")

        if role == "user":
            if isinstance(content, list):
                if any(_block_type(b) == "tool_result" for b in content):
                    for block in content:
                        if _block_type(block) == "tool_result":
                            tid = _get(block, "tool_use_id")
                            body = _get(block, "content")
                            out.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": str(tid),
                                    "content": body
                                    if isinstance(body, str)
                                    else json.dumps(body),
                                }
                            )
                else:
                    text = _concat_text_from_blocks(content)
                    out.append({"role": "user", "content": text})
            else:
                out.append({"role": "user", "content": str(content)})

        elif role == "assistant":
            if isinstance(content, list):
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                for block in content:
                    bt = _block_type(block)
                    if bt == "text":
                        t = _get(block, "text")
                        if t:
                            text_parts.append(str(t))
                    elif bt == "tool_use":
                        tid = _get(block, "id")
                        name = _get(block, "name")
                        inp = _get(block, "input")
                        if inp is not None and not isinstance(inp, str):
                            args = json.dumps(inp)
                        else:
                            args = str(inp or "{}")
                        tool_calls.append(
                            {
                                "id": str(tid),
                                "type": "function",
                                "function": {
                                    "name": str(name),
                                    "arguments": args,
                                },
                            }
                        )
                msg: dict[str, Any] = {"role": "assistant"}
                joined = "\n".join(text_parts)
                msg["content"] = joined if joined else None
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                out.append(msg)
            else:
                out.append(
                    {"role": "assistant", "content": str(content) if content else None}
                )

    return out


@dataclass
class NormalizedMessage:
    """Anthropic-like message built from OpenAI chat completion (for tools + chat loop)."""

    content: list[Any]
    stop_reason: str


def openai_completion_to_normalized(completion: ChatCompletion) -> NormalizedMessage:
    choice = completion.choices[0]
    msg = choice.message
    blocks: list[dict[str, Any]] = []

    if msg.content:
        blocks.append({"type": "text", "text": msg.content})

    if msg.tool_calls:
        for tc in msg.tool_calls:
            fn = tc.function
            raw = fn.arguments or "{}"
            try:
                parsed: Any = json.loads(raw)
            except json.JSONDecodeError:
                parsed = {"raw": raw}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc.id,
                    "name": fn.name,
                    "input": parsed,
                }
            )

    finish = (choice.finish_reason or "").lower()
    if finish == "tool_calls" or any(
        _get(b, "type") == "tool_use" for b in blocks
    ):
        stop = "tool_use"
    else:
        stop = "end_turn"

    return NormalizedMessage(content=blocks, stop_reason=stop)


def chat_openrouter(
    client: OpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    system: Optional[str],
    temperature: float,
    stop_sequences: list[str],
    tools: Optional[list[dict[str, Any]]],
    max_tokens: int,
) -> NormalizedMessage:
    oa_messages = anthropic_history_to_openai_messages(messages, system)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": oa_messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if stop_sequences:
        kwargs["stop"] = stop_sequences[:4]

    if tools:
        kwargs["tools"] = anthropic_tools_to_openai(tools)
        kwargs["tool_choice"] = "auto"

    last_err: Exception | None = None
    for attempt in range(OPENROUTER_RATE_LIMIT_RETRIES):
        try:
            completion = client.chat.completions.create(**kwargs)
            return openai_completion_to_normalized(completion)
        except (RateLimitError, APIError) as e:
            last_err = e
            if not _is_openrouter_rate_limit(e):
                raise
            if attempt + 1 >= OPENROUTER_RATE_LIMIT_RETRIES:
                break
            delay = OPENROUTER_RATE_LIMIT_BASE_DELAY_S * (2**attempt)
            time.sleep(delay)

    msg = (
        "OpenRouter returned HTTP 429 (rate limited). Free models are often throttled "
        "upstream; wait a few minutes, try another model, use a non-:free variant, or "
        "add a provider key under https://openrouter.ai/settings/integrations"
    )
    raise RuntimeError(msg) from last_err
