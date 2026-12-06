"""Model adapter that bounds prompt growth."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from minisweagent.exceptions import FormatError
from minisweagent.models.litellm_model import LitellmModel, LitellmModelConfig
from minisweagent.models.utils.actions_toolcall import parse_toolcall_actions

logger = logging.getLogger(__name__)

REASONING_FIELDS = ("reasoning_content", "reasoning")
IMAGE_PLACEHOLDER = "[image omitted to bound context]"
# The system prompt documents this fallback for replies that carry no native
# tool call (some checkpoints emit a text-based action instead).
FENCED_ACTION = re.compile(r"```mswea_bash_command[ \t]*\r?\n(.*?)```", re.S)
MALFORMED_REPLY_CHARS = 4000


def fenced_action(content: Any) -> str | None:
    """Return the command of exactly one ``mswea_bash_command`` fence, else ``None``."""
    if not isinstance(content, str):
        return None
    matches = FENCED_ACTION.findall(content)
    if len(matches) != 1:
        return None
    command = matches[0].strip()
    return command or None


def malformed_reply(message: Any) -> str:
    """Preserve the assistant reply that failed to parse so the model can see it."""
    content = str(getattr(message, "content", "") or "").strip()
    if not content:
        reasoning = str(getattr(message, "reasoning_content", "") or "").strip()
        content = f"[reasoning only]\n{reasoning}" if reasoning else "(empty reply)"
    if len(content) > MALFORMED_REPLY_CHARS:
        half = MALFORMED_REPLY_CHARS // 2
        content = content[:half] + "\n... [truncated] ...\n" + content[-half:]
    return content


def count_images(messages: list[dict[str, Any]]) -> int:
    """Count OpenAI-style ``image_url`` content parts across all messages."""
    total = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            total += sum(1 for part in content if isinstance(part, dict) and part.get("type") == "image_url")
    return total


def limit_images(messages: list[dict[str, Any]], keep: int) -> list[dict[str, Any]]:
    """Keep only the most recent ``keep`` images, replacing older ones with a text note.

    Tool-call pairing and all surrounding text are preserved; only ``image_url``
    parts beyond the budget become ``{"type": "text", ...}``. The stored history is
    not mutated (new lists/dicts are created only where an image is replaced).
    """
    if keep < 0:
        return messages
    positions = [
        (mi, pi)
        for mi, message in enumerate(messages)
        if isinstance(message.get("content"), list)
        for pi, part in enumerate(message["content"])
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    if len(positions) <= keep:
        return messages
    drop = set(positions[: len(positions) - keep])
    projected = []
    for mi, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list) or not any((mi, pi) in drop for pi in range(len(content))):
            projected.append(message)
            continue
        message = {
            **message,
            "content": [
                {"type": "text", "text": IMAGE_PLACEHOLDER} if (mi, pi) in drop else part
                for pi, part in enumerate(content)
            ],
        }
        projected.append(message)
    return projected


def strip_reasoning(messages: list[dict[str, Any]], keep_turns: int = 0) -> list[dict[str, Any]]:
    """Return a projection of ``messages`` with assistant reasoning removed.

    ``keep_turns`` keeps the reasoning of the most recent N assistant messages
    that carry it (0 strips all, negative keeps everything).
    """
    if keep_turns < 0:
        return messages
    reasoned = [
        index
        for index, message in enumerate(messages)
        if message.get("role") == "assistant" and any(field in message for field in REASONING_FIELDS)
    ]
    kept = set(reasoned[-keep_turns:]) if keep_turns else set()
    projected = []
    for index, message in enumerate(messages):
        if index in kept:
            projected.append(message)
            continue
        if message.get("role") == "assistant" and any(field in message for field in REASONING_FIELDS):
            message = {k: v for k, v in message.items() if k not in REASONING_FIELDS}
        projected.append(message)
    return projected


def render_prompt_text(messages: list[dict[str, Any]], tools: list[dict]) -> str:
    """Render messages/tools to plain text for robust token counting.

    Images become a short placeholder (their cost is added separately). Tool calls
    are rendered like the server's template so the estimate tracks the real prompt.
    """
    lines: list[str] = [json.dumps(tool, ensure_ascii=False) for tool in tools]
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(
                IMAGE_PLACEHOLDER
                if isinstance(part, dict) and part.get("type") == "image_url"
                else (part.get("text", "") if isinstance(part, dict) else str(part))
                for part in content
            )
        lines.append(f"{message.get('role')}: {content if content is not None else ''}")
        for call in message.get("tool_calls") or []:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            lines.append(f"tool_call {function.get('name', '')} {function.get('arguments', '')}")
    return "\n".join(lines)


class BudgetedLitellmModelConfig(LitellmModelConfig):
    max_model_len: int = int(os.getenv("REVIEW_MAX_MODEL_LEN", "262144"))
    target_prompt_tokens: int = int(os.getenv("REVIEW_TARGET_PROMPT_TOKENS", "190000"))
    safety_margin_tokens: int = int(os.getenv("REVIEW_SAFETY_MARGIN", "4096"))
    min_output_tokens: int = int(os.getenv("REVIEW_MIN_OUTPUT_TOKENS", "2048"))
    tokenizer_path: str | None = os.getenv("REVIEW_TOKENIZER_PATH") or None
    keep_images: int = int(os.getenv("REVIEW_KEEP_IMAGES", "4"))
    image_token_cost: int = int(os.getenv("REVIEW_IMAGE_TOKENS", "3000"))
    keep_reasoning_turns: int = int(os.getenv("REVIEW_KEEP_REASONING_TURNS", "-1"))
    reasoning_budget_tokens: int = int(os.getenv("REVIEW_REASONING_BUDGET_TOKENS", "0"))


class BudgetedLitellmModel(LitellmModel):
    def __init__(self, **kwargs):
        super().__init__(config_class=BudgetedLitellmModelConfig, **kwargs)
        self._tokenizer = None
        self._tokenizer_failed = False
        self._format_errors = 0

    def _parse_actions(self, response) -> list[dict]:
        """Parse native tool calls, falling back to one fenced bash action.

        On a format error the counter is incremented and the reply is attached to
        the error template, so the model sees both the attempt count and exactly
        what it sent instead of a tool call.
        """
        message = response.choices[0].message
        tool_calls = message.tool_calls or []
        if not tool_calls:
            command = fenced_action(message.content)
            if command is not None:
                self._format_errors = 0
                return [{"command": command}]
        try:
            actions = parse_toolcall_actions(
                tool_calls,
                format_error_template=self.config.format_error_template,
                template_kwargs={
                    "finish_reason": response.choices[0].finish_reason,
                    "attempt": self._format_errors + 1,
                    "reply": malformed_reply(message),
                },
            )
        except FormatError:
            self._format_errors += 1
            raise
        self._format_errors = 0
        return actions

    def _get_tokenizer(self):
        if self._tokenizer is None and not self._tokenizer_failed and self.config.tokenizer_path:
            try:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_path)
            except Exception as exc:  # pragma: no cover - depends on runtime env
                self._tokenizer_failed = True  # try once; fall back for the whole run
                logger.warning("Tokenizer unavailable (%s); using character estimate", exc)
        return self._tokenizer

    def _count_prompt_tokens(self, messages: list[dict], tools: list[dict]) -> int:
        # Count tokens of a plain-text rendering (never apply_chat_template: it
        # crashes on tool-call argument strings and on multimodal content, then
        # degrades to a character estimate that grossly overstates the prompt).
        image_cost = count_images(messages) * self.config.image_token_cost
        text = render_prompt_text(messages, tools)
        tokenizer = self._get_tokenizer()
        if tokenizer is not None:
            try:
                return len(tokenizer(text)["input_ids"]) + image_cost
            except Exception as exc:  # pragma: no cover
                logger.warning("tokenizer failed (%s); using character estimate", exc)
        return int(len(text) / 4) + 200 + image_cost

    def _reasoning_tokens(self, text: str) -> int:
        tokenizer = self._get_tokenizer()
        if tokenizer is not None:
            try:
                return len(tokenizer(text)["input_ids"])
            except Exception as exc:  # pragma: no cover - depends on runtime env
                logger.warning("tokenizer failed on reasoning (%s); using character estimate", exc)
        return max(1, len(text) // 4)

    def _project_reasoning(self, messages: list[dict]) -> list[dict]:
        """Keep the newest reasoning turns that fit the context, evict oldest first.

        ``keep_reasoning_turns``: 0 strips all, N caps the count, negative means
        no count cap. The token budget defaults to the space left after the
        reasoning-free prompt and the output reserve; ``reasoning_budget_tokens``
        overrides it.
        """
        from minisweagent.models.utils.actions_toolcall import BASH_TOOL

        cap = self.config.keep_reasoning_turns
        if cap == 0:
            return strip_reasoning(messages, 0)
        base = strip_reasoning(messages, 0)
        base_tokens = self._count_prompt_tokens(base, [BASH_TOOL])
        desired = int(self.config.model_kwargs.get("max_tokens", 16384))
        reserve = desired + self.config.safety_margin_tokens
        budget = self.config.reasoning_budget_tokens or max(0, self.config.max_model_len - base_tokens - reserve)
        kept: set[int] = set()
        used = 0
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.get("role") != "assistant":
                continue
            text = next((message[field] for field in REASONING_FIELDS if field in message), None)
            if text is None:
                continue
            if cap > 0 and len(kept) >= cap:
                break
            tokens = self._reasoning_tokens(str(text))
            if used + tokens > budget:
                break
            kept.add(index)
            used += tokens
        projected = []
        for index, message in enumerate(messages):
            if index in kept:
                projected.append(message)
            elif message.get("role") == "assistant" and any(f in message for f in REASONING_FIELDS):
                projected.append({k: v for k, v in message.items() if k not in REASONING_FIELDS})
            else:
                projected.append(message)
        return projected

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        projected = limit_images(self._project_reasoning(messages), self.config.keep_images)
        return super()._prepare_messages_for_api(projected)

    def _query(self, messages: list[dict], **kwargs):
        from minisweagent.models.utils.actions_toolcall import BASH_TOOL

        prompt_tokens = self._count_prompt_tokens(messages, [BASH_TOOL])
        desired = int(self.config.model_kwargs.get("max_tokens", 16384))
        available = self.config.max_model_len - prompt_tokens - self.config.safety_margin_tokens
        budget = max(1, min(desired, available))
        logger.debug(
            "request_budget prompt_tokens=%d output_tokens=%d images=%d available=%d",
            prompt_tokens,
            budget,
            count_images(messages),
            available,
        )
        if prompt_tokens > self.config.target_prompt_tokens:
            logger.warning(
                "Prompt ~%d tokens exceeds target %d (output budget %d)",
                prompt_tokens,
                self.config.target_prompt_tokens,
                budget,
            )
        if budget < self.config.min_output_tokens:
            logger.warning("Only %d output tokens available; prompt ~%d tokens", budget, prompt_tokens)
        return super()._query(messages, max_tokens=budget, **kwargs)
