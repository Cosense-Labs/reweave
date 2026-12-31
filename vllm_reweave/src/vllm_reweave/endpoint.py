# SPDX-License-Identifier: Apache-2.0
"""Endpoint plugin exposing Reweave's ``memory_layer`` over HTTP.

vLLM's OpenAI-compatible chat/completions API cannot carry custom
modalities, so this plugin adds ``POST /v1/reweave/chat/completions`` which
accepts an OpenAI-style ``messages`` array plus a ``memory_layer`` string.
The handler applies the model's chat template, builds a dict prompt with
``multi_modal_data={"memory_layer": ...}`` and submits it through
``engine_client.generate`` — the same path the offline ``LLM.generate`` API
uses.

Enable by allowlisting the plugin at server start::

    VLLM_PLUGINS=vllm_reweave vllm serve ...
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

_TOOL_CALL_PATTERN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_THINK_TAGS = ("<think>", "</think>")
_STREAM_TAGS = ("<tool_call>", "</tool_call>", *_THINK_TAGS)


def _tool_call(payload: str) -> dict[str, Any] | None:
    try:
        call = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(call, dict) or not isinstance(call.get("name"), str):
        return None
    arguments = call.get("arguments", {})
    if isinstance(arguments, str):
        arguments_json = arguments
    else:
        arguments_json = json.dumps(arguments, separators=(",", ":"))
    return {
        "id": f"call_{uuid.uuid4().hex}",
        "type": "function",
        "function": {"name": call["name"], "arguments": arguments_json},
    }


def _chat_message(
    text: str, initially_reasoning: bool = False
) -> tuple[str | None, str, list[dict[str, Any]]]:
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    cursor = 0
    in_reasoning = initially_reasoning
    while cursor < len(text):
        open_tag = text.find("<think>", cursor)
        close_tag = text.find("</think>", cursor)
        if open_tag >= 0 and (close_tag < 0 or open_tag < close_tag):
            position, tag = open_tag, "<think>"
        elif close_tag >= 0:
            position, tag = close_tag, "</think>"
        else:
            position, tag = -1, ""
        if position < 0:
            (reasoning_parts if in_reasoning else content_parts).append(
                text[cursor:]
            )
            break
        if position > cursor:
            (reasoning_parts if in_reasoning else content_parts).append(
                text[cursor:position]
            )
        cursor = position + len(tag)
        in_reasoning = tag == "<think>"
    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)

    calls = []

    def replace_tool(match: re.Match[str]) -> str:
        tool = _tool_call(match.group(1))
        if tool is None:
            return match.group(0)
        calls.append(tool)
        return ""

    content = _TOOL_CALL_PATTERN.sub(replace_tool, content).strip()
    return (None if calls and not content else content, reasoning, calls)


def _prompt_starts_in_reasoning(tokenizer, prompt_token_ids: list[int]) -> bool:
    if not prompt_token_ids:
        return False
    tail = tokenizer.decode(prompt_token_ids[-32:], skip_special_tokens=False)
    return tail.rfind("<think>") > tail.rfind("</think>")


class _ChatStreamParser:
    """Split generated text into reasoning, content, and OpenAI tool deltas."""

    def __init__(self, initially_reasoning: bool = False) -> None:
        self.pending = ""
        self.in_reasoning = initially_reasoning
        self.tool_payload: str | None = None
        self.tool_calls: list[dict[str, Any]] = []

    def feed(self, text: str) -> list[dict[str, Any]]:
        self.pending += text
        emitted: list[dict[str, Any]] = []
        while self.pending:
            if self.tool_payload is not None:
                end = self.pending.find("</tool_call>")
                if end < 0:
                    return emitted
                payload = self.pending[:end]
                self.pending = self.pending[end + len("</tool_call>") :]
                tool = _tool_call(payload)
                if tool is None:
                    emitted.append(
                        {
                            "content": f"<tool_call>{payload}</tool_call>",
                        }
                    )
                else:
                    index = len(self.tool_calls)
                    self.tool_calls.append(tool)
                    emitted.append(
                        {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "id": tool["id"],
                                    "type": "function",
                                    "function": tool["function"],
                                }
                            ]
                        }
                    )
                self.tool_payload = None
                continue

            next_tag = min(
                (
                    (self.pending.find(tag), tag)
                    for tag in _STREAM_TAGS
                    if self.pending.find(tag) >= 0
                ),
                default=(-1, ""),
            )
            if next_tag[0] < 0:
                safe_len = len(self.pending) - max(map(len, _STREAM_TAGS)) + 1
                if safe_len <= 0:
                    break
                text_part, self.pending = self.pending[:safe_len], self.pending[safe_len:]
                emitted.append(
                    {"reasoning_content" if self.in_reasoning else "content": text_part}
                )
                continue

            position, tag = next_tag
            if position:
                text_part, self.pending = self.pending[:position], self.pending[position:]
                emitted.append(
                    {"reasoning_content" if self.in_reasoning else "content": text_part}
                )
                continue
            self.pending = self.pending[len(tag) :]
            if tag == "<think>":
                self.in_reasoning = True
            elif tag == "</think>":
                self.in_reasoning = False
            else:
                self.tool_payload = ""
        return emitted

    def finish(self) -> list[dict[str, Any]]:
        if self.tool_payload is not None:
            text = f"<tool_call>{self.tool_payload}{self.pending}"
            self.pending = ""
            self.tool_payload = None
            return [{"content": text}]
        if not self.pending:
            return []
        text, self.pending = self.pending, ""
        return [{"reasoning_content" if self.in_reasoning else "content": text}]


class ReweaveEndpointPlugin:
    name = "vllm_reweave"
    required_tasks = ("generate",)

    def __init__(self) -> None:
        self._engine_client = None

    async def init_state(self, engine_client, state, args) -> None:
        self._engine_client = engine_client

    def attach_router(self, app: FastAPI) -> None:
        @app.post("/v1/reweave/chat/completions")
        async def reweave_chat_completions(request: Request):
            return await self._handle_chat_completions(request)

        @app.post("/v1/reweave/generate")
        async def reweave_generate(request: Request):
            return await self._handle_generate(request)

    # ------------------------------------------------------------------
    def _sampling_params(self, body: dict[str, Any]):
        from vllm.sampling_params import SamplingParams

        return SamplingParams(
            temperature=body.get("temperature", 0.9),
            top_k=body.get("top_k", 50),
            top_p=body.get("top_p", 0.8),
            max_tokens=body.get("max_tokens", body.get("max_completion_tokens", 256)),
            stop=body.get("stop") or None,
            stop_token_ids=body.get("stop_token_ids") or None,
            seed=body.get("seed"),
            logprobs=body.get("logprobs"),
            presence_penalty=body.get("presence_penalty", 0.0),
            frequency_penalty=body.get("frequency_penalty", 0.0),
            repetition_penalty=body.get("repetition_penalty", 1.01),
        )

    def _build_prompt(self, body: dict[str, Any]) -> dict[str, Any]:
        """Return a TokensPrompt dict with prompt_token_ids + mm data."""
        memory = body.get("memory_layer")
        if memory is None:
            memory = ""
        prompt_ids = body.get("prompt_token_ids")
        if prompt_ids is None:
            messages = body.get("messages")
            if not messages:
                raise ValueError("provide 'messages' or 'prompt_token_ids'")
            tokenizer = self._engine_client.renderer.get_tokenizer()
            template_kwargs = body.get("chat_template_kwargs", {})
            if not isinstance(template_kwargs, dict):
                raise ValueError("'chat_template_kwargs' must be an object")
            template_kwargs = dict(template_kwargs)
            if "preserve_thinking" in body:
                if not isinstance(body["preserve_thinking"], bool):
                    raise ValueError("'preserve_thinking' must be a boolean")
                template_kwargs["preserve_thinking"] = body["preserve_thinking"]
            # Preserve thinking by default; pass preserve_thinking=false for
            # stock Qwen3 behavior (drop reasoning from earlier turns).
            template_kwargs.setdefault("preserve_thinking", True)
            preserve_thinking = template_kwargs["preserve_thinking"]
            if not isinstance(preserve_thinking, bool):
                raise ValueError("'preserve_thinking' must be a boolean")
            # The converted chat template natively supports the
            # ``preserve_thinking`` Jinja variable; it is passed through
            # template_kwargs to apply_chat_template.
            if "tools" in body:
                template_kwargs["tools"] = body["tools"]
            try:
                out = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=body.get("add_generation_prompt", True),
                    **template_kwargs,
                )
            except (TypeError, ValueError) as e:
                raise ValueError(f"chat template rendering failed: {e}") from e
            if isinstance(out, str):
                # Tokenizer wrapper ignored tokenize=True; encode the text.
                prompt_ids = tokenizer.encode(out)
            elif isinstance(out, dict) or hasattr(out, "keys"):
                # BatchEncoding / dict with input_ids.
                try:
                    prompt_ids = out["input_ids"]
                except Exception:
                    prompt_ids = out.get("prompt_token_ids")
            else:
                prompt_ids = out
            if prompt_ids and isinstance(prompt_ids[0], (list, tuple)):
                prompt_ids = prompt_ids[0]
            prompt_ids = [int(t) for t in prompt_ids]
        prompt = {"prompt_token_ids": list(prompt_ids)}
        prompt["multi_modal_data"] = {"memory_layer": memory}
        return prompt

    async def _prepare(self, body: dict[str, Any]):
        prompt = self._build_prompt(body)
        tokenizer = self._engine_client.renderer.get_tokenizer()
        initially_reasoning = _prompt_starts_in_reasoning(
            tokenizer, prompt["prompt_token_ids"]
        )
        # Serving requires rendered EngineInput (mm_kwargs/mm_hashes/
        # mm_placeholders), not a raw dict prompt.
        eng_inputs = await self._engine_client.renderer.render_cmpl_async([prompt])
        sampling = self._sampling_params(body)
        request_id = f"reweave-{uuid.uuid4().hex}"
        return eng_inputs[0], sampling, request_id, initially_reasoning

    async def _collect(self, body: dict[str, Any]):
        eng_input, sampling, request_id, initially_reasoning = await self._prepare(
            body
        )
        final = None
        async for out in self._engine_client.generate(
            prompt=eng_input,
            sampling_params=sampling,
            request_id=request_id,
        ):
            final = out
        return final, initially_reasoning

    async def _handle_chat_completions(self, request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse(
                {"error": "JSON body must be an object"}, status_code=400
            )
        if self._engine_client is None:
            return JSONResponse({"error": "engine not available"}, status_code=503)
        if body.get("stream") is True:
            try:
                eng_input, sampling, request_id, initially_reasoning = (
                    await self._prepare(body)
                )
            except ValueError as e:
                return JSONResponse({"error": str(e)}, status_code=400)
            except Exception:
                import traceback

                traceback.print_exc()
                return JSONResponse({"error": "internal error"}, status_code=500)
            return StreamingResponse(
                self._stream_chat(
                    eng_input,
                    sampling,
                    request_id,
                    body.get("model", "reweave"),
                    initially_reasoning,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            final, initially_reasoning = await self._collect(body)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except Exception:
            import traceback

            traceback.print_exc()
            return JSONResponse({"error": "internal error"}, status_code=500)
        if final is None:
            return JSONResponse({"error": "no output"}, status_code=500)

        choice = final.outputs[0]
        content, reasoning_content, tool_calls = _chat_message(
            choice.text, initially_reasoning
        )
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content,
            "reasoning_content": reasoning_content,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        resp = {
            "id": final.request_id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "reweave"),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else choice.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": len(final.prompt_token_ids or []),
                "completion_tokens": len(choice.token_ids),
                "total_tokens": len(final.prompt_token_ids or [])
                + len(choice.token_ids),
            },
        }
        return JSONResponse(resp)

    async def _stream_chat(
        self,
        prompt,
        sampling,
        request_id: str,
        model: str,
        initially_reasoning: bool,
    ):
        created = int(time.time())

        def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
            return (
                "data: "
                + json.dumps(
                    {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                )
                + "\n\n"
            )

        yield chunk({"role": "assistant"})
        parser = _ChatStreamParser(initially_reasoning)
        previous_text = ""
        final = None
        try:
            async for output in self._engine_client.generate(
                prompt=prompt,
                sampling_params=sampling,
                request_id=request_id,
            ):
                final = output
                current_text = output.outputs[0].text
                if current_text.startswith(previous_text):
                    delta_text = current_text[len(previous_text) :]
                    previous_text = current_text
                else:
                    delta_text = current_text
                    previous_text += delta_text
                for delta in parser.feed(delta_text):
                    yield chunk(delta)
            for delta in parser.finish():
                yield chunk(delta)
            if final is None:
                yield f'data: {json.dumps({"error": "no output"})}\n\n'
            else:
                finish_reason = (
                    "tool_calls"
                    if parser.tool_calls
                    else final.outputs[0].finish_reason
                )
                yield chunk({}, finish_reason)
        except Exception:
            import traceback

            traceback.print_exc()
            yield f'data: {json.dumps({"error": "internal error"})}\n\n'
        yield "data: [DONE]\n\n"

    async def _handle_generate(self, request: Request):
        """Token-in/token-out variant: accepts prompt_token_ids directly."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse(
                {"error": "JSON body must be an object"}, status_code=400
            )
        if self._engine_client is None:
            return JSONResponse({"error": "engine not available"}, status_code=503)
        try:
            final, _ = await self._collect(body)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        except Exception:
            import traceback

            traceback.print_exc()
            return JSONResponse({"error": "internal error"}, status_code=500)
        if final is None:
            return JSONResponse({"error": "no output"}, status_code=500)
        out = final.outputs[0]
        logprobs = None
        if out.logprobs:
            logprobs = [
                {tok: lp.logprob for tok, lp in step.items()}
                for step in out.logprobs
            ]
        return JSONResponse(
            {
                "text": out.text,
                "token_ids": out.token_ids,
                "finish_reason": out.finish_reason,
                "prompt_token_ids": final.prompt_token_ids,
                "logprobs": logprobs,
            }
        )


def load_endpoint_plugin() -> ReweaveEndpointPlugin:
    return ReweaveEndpointPlugin()
