"""Assemble a Chat Completions response from its SSE deltas."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from ..errors import ModelError

if TYPE_CHECKING:
    from httpx import Response


async def read_chat_stream(response: Response) -> dict:
    """Require a finished choice and a terminal event before returning a response."""
    import httpx

    content: list[str] = []
    # Keys are provider indexes. Preserve their order for await_input.wait_for.
    calls: dict[int, dict[str, list[str]]] = {}
    usage: dict = {}
    model_info: dict = {}
    finish_reason = None
    data: list[str] = []
    event_type = ""
    try:
        async for line in response.aiter_lines():
            line = line.removeprefix("\ufeff")
            if line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
            elif line.startswith("event:"):
                event_type = line[6:].removeprefix(" ")
            elif not line:
                if event_type == "error":
                    raise ValueError("error event")
                event_type = ""
                if not data:
                    continue
                frame = "\n".join(data)
                data.clear()
                if frame == "[DONE]":
                    if finish_reason is None or sorted(calls) != list(range(len(calls))):
                        raise ValueError("incomplete choice")
                    if finish_reason == "tool_calls" and not calls:
                        raise ValueError("missing tool call")
                    tool_calls = [{"function": {key: "".join(parts) for key, parts in call.items()}}
                                  for _, call in sorted(calls.items())]
                    message = {"content": "".join(content), "tool_calls": tool_calls}
                    return {**model_info,
                            "choices": [{"finish_reason": finish_reason, "message": message}],
                            "usage": usage}

                chunk = json.loads(frame)
                if not isinstance(chunk, dict):
                    raise ValueError("invalid chunk")
                for key in ("id", "model"):
                    if isinstance(chunk.get(key), str):
                        model_info[key] = chunk[key]
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                if "error" in chunk:
                    raise ValueError("error chunk")
                for choice in chunk.get("choices") or []:
                    index = choice.get("index")
                    if type(index) is not int or index != 0 or finish_reason is not None:
                        raise ValueError("unexpected choice")
                    delta = choice.get("delta") or {}
                    text = delta.get("content")
                    if text is not None:
                        if not isinstance(text, str):
                            raise ValueError("invalid text delta")
                        content.append(text)
                    for part in delta.get("tool_calls") or []:
                        index = part["index"]
                        if type(index) is not int or index < 0:
                            raise ValueError("invalid tool index")
                        function = part.get("function") or {}
                        call = calls.setdefault(index, {"name": [], "arguments": []})
                        for key in call:
                            value = function.get(key)
                            if value is not None:
                                if key == "arguments" and isinstance(value, dict):
                                    value = json.dumps(value, ensure_ascii=False)
                                if not isinstance(value, str):
                                    raise ValueError("invalid tool delta")
                                call[key].append(value)
                    finish_reason = choice.get("finish_reason")
                    if finish_reason is not None and not isinstance(finish_reason, str):
                        raise ValueError("invalid finish reason")
    except httpx.HTTPError as exc:
        raise ModelError(f"model transport {type(exc).__name__}", kind="transient",
                         usage=usage) from None
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ModelError("invalid model response stream", kind="invalid_response",
                         usage=usage) from None
    raise ModelError("model response stream ended before completion", kind="invalid_response",
                     usage=usage)
