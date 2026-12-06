from types import SimpleNamespace

import pytest
from minisweagent.exceptions import FormatError

from openauditowl.models import (
    BudgetedLitellmModel,
    BudgetedLitellmModelConfig,
    count_images,
    fenced_action,
    limit_images,
    malformed_reply,
    render_prompt_text,
    strip_reasoning,
)


def _image() -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


class _CallableTokenizer:
    """Mimics a HF tokenizer: callable on text, no apply_chat_template."""

    def __init__(self, n: int = 500) -> None:
        self.n = n

    def __call__(self, text: str) -> dict:
        assert isinstance(text, str)
        return {"input_ids": list(range(self.n))}


def test_strip_reasoning_removes_only_assistant_reasoning_without_mutating_history():
    messages = [
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "content": "answer",
            "reasoning_content": "secret",
            "reasoning": "r",
            "tool_calls": [{"id": "call_1"}],
        },
        {"role": "tool", "content": "observation"},
    ]
    projected = strip_reasoning(messages)
    assert not any("reasoning_content" in m or "reasoning" in m for m in projected)
    assert projected[1]["content"] == "answer"
    assert projected[1]["tool_calls"] == [{"id": "call_1"}]
    assert projected[0] == messages[0] and projected[2] == messages[2]
    # the stored history keeps the reasoning for debugging
    assert messages[1]["reasoning_content"] == "secret"


def test_strip_reasoning_keeps_only_the_most_recent_turns():
    messages = [
        {"role": "assistant", "content": "a1", "reasoning_content": "r1", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "content": "o1"},
        {"role": "assistant", "content": "a2", "reasoning_content": "r2", "tool_calls": [{"id": "c2"}]},
        {"role": "tool", "content": "o2"},
        {"role": "assistant", "content": "a3", "reasoning_content": "r3", "tool_calls": [{"id": "c3"}]},
    ]
    projected = strip_reasoning(messages, keep_turns=2)
    assert "reasoning_content" not in projected[0]
    assert projected[2]["reasoning_content"] == "r2"
    assert projected[4]["reasoning_content"] == "r3"
    assert projected[1] == messages[1] and projected[3] == messages[3]
    # the stored history is untouched
    assert all("reasoning_content" in messages[i] for i in (0, 2, 4))


def test_strip_reasoning_negative_keeps_everything():
    messages = [{"role": "assistant", "content": "a", "reasoning_content": "r"}]
    assert strip_reasoning(messages, keep_turns=-1) is messages


def test_budgeted_config_defaults_leave_room_for_thinking_and_output():
    config = BudgetedLitellmModelConfig(model_name="openai/qwen3.8-27b")
    assert config.max_model_len == 262144
    assert config.target_prompt_tokens < config.max_model_len
    assert config.safety_margin_tokens > 0
    assert config.min_output_tokens > 0


def test_count_images_counts_parts_across_messages():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}, _image()]},
        {"role": "tool", "content": [_image(), _image()], "tool_call_id": "c1"},
        {"role": "assistant", "content": "plain"},
    ]
    assert count_images(messages) == 3


def test_limit_images_keeps_most_recent_and_preserves_structure():
    messages = [
        {"role": "tool", "content": [{"type": "text", "text": "p1"}, _image()], "tool_call_id": "c1"},
        {"role": "tool", "content": [_image()], "tool_call_id": "c2"},
        {"role": "tool", "content": [_image()], "tool_call_id": "c3"},
    ]
    projected = limit_images(messages, keep=1)
    assert count_images(projected) == 1
    assert projected[2]["content"][0]["type"] == "image_url"  # newest kept
    assert projected[0]["content"][1]["type"] == "text"  # oldest dropped
    assert projected[0]["tool_call_id"] == "c1"
    assert projected[0]["content"][0]["text"] == "p1"  # surrounding text preserved
    assert count_images(messages) == 3  # stored history not mutated


def test_budgeted_config_defines_image_bounds():
    config = BudgetedLitellmModelConfig(model_name="openai/qwen3.8-27b")
    assert config.keep_images >= 1
    assert config.image_token_cost > 0


def test_prepare_messages_for_api_drops_old_images():
    model = BudgetedLitellmModel(model_name="openai/qwen3.8-27b", keep_images=1)
    messages = [
        {"role": "tool", "content": [_image()], "tool_call_id": "c1"},
        {"role": "tool", "content": [_image()], "tool_call_id": "c2"},
    ]
    prepared = model._prepare_messages_for_api(messages)
    assert count_images(prepared) == 1
    assert count_images(messages) == 2


def test_render_prompt_text_includes_tool_calls_and_image_placeholder():
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
            ],
        },
        {"role": "tool", "content": [_image()], "tool_call_id": "c1"},
    ]
    text = render_prompt_text(messages, [{"type": "function"}])
    assert "tool_call bash" in text and '"command": "ls"' in text
    assert "image omitted" in text


def test_count_prompt_tokens_tokenizes_text_and_adds_image_cost():
    model = BudgetedLitellmModel(model_name="openai/qwen3.8-27b")
    model._tokenizer = _CallableTokenizer(500)
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
            ],
        },
        {"role": "tool", "content": [_image()], "tool_call_id": "c1"},
    ]
    tokens = model._count_prompt_tokens(messages, [{"type": "function"}])
    assert tokens == 500 + 1 * model.config.image_token_cost


def _reasoned(text: str) -> dict:
    return {
        "role": "assistant",
        "content": "action",
        "reasoning_content": text,
        "tool_calls": [{"id": "c"}],
    }


def _three_turns() -> list[dict]:
    return [
        _reasoned("r1"),
        {"role": "tool", "content": "o1"},
        _reasoned("r2"),
        {"role": "tool", "content": "o2"},
        _reasoned("r3"),
    ]


def test_reasoning_budget_keeps_as_many_as_fit():
    model = BudgetedLitellmModel(model_name="x", keep_reasoning_turns=-1, reasoning_budget_tokens=1000)
    model._tokenizer = _CallableTokenizer(500)
    projected = model._project_reasoning(_three_turns())
    assert "reasoning_content" not in projected[0]
    assert projected[2]["reasoning_content"] == "r2"
    assert projected[4]["reasoning_content"] == "r3"


def test_reasoning_budget_default_keeps_all_when_context_allows():
    model = BudgetedLitellmModel(model_name="x", keep_reasoning_turns=-1)
    model._tokenizer = _CallableTokenizer(10)
    projected = model._project_reasoning(_three_turns())
    assert all("reasoning_content" in projected[i] for i in (0, 2, 4))


def test_reasoning_count_cap_still_works():
    model = BudgetedLitellmModel(model_name="x", keep_reasoning_turns=1)
    model._tokenizer = _CallableTokenizer(10)
    projected = model._project_reasoning(_three_turns())
    assert "reasoning_content" not in projected[0]
    assert "reasoning_content" not in projected[2]
    assert projected[4]["reasoning_content"] == "r3"


def test_reasoning_turn_zero_strips_all():
    model = BudgetedLitellmModel(model_name="x", keep_reasoning_turns=0)
    projected = model._project_reasoning(_three_turns())
    assert not any("reasoning_content" in message for message in projected)


def _response(*, content=None, tool_calls=None, reasoning=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    if reasoning is not None:
        message.reasoning_content = reasoning
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def _tool_call(command="ls"):
    return SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="bash", arguments=f'{{"command": "{command}"}}'),
    )


def test_fenced_action_accepts_exactly_one_block():
    assert fenced_action("```mswea_bash_command\nls -l\n```") == "ls -l"
    assert fenced_action("```mswea_bash_command\nls\n```\n```mswea_bash_command\npwd\n```") is None
    assert fenced_action("plain prose") is None


def test_parse_actions_falls_back_to_a_fenced_command():
    model = BudgetedLitellmModel(model_name="x")
    actions = model._parse_actions(_response(content="```mswea_bash_command\npwd\n```"))
    assert actions == [{"command": "pwd"}]


def test_parse_actions_reports_attempt_and_preserves_the_malformed_reply():
    from openauditowl.runtime import FORMAT_ERROR

    model = BudgetedLitellmModel(model_name="x", format_error_template=FORMAT_ERROR)
    for attempt in (1, 2):
        with pytest.raises(FormatError) as exc:
            model._parse_actions(_response(content=f"I am done ({attempt})."))
        message = exc.value.messages[0]["content"]
        assert f"Consecutive format error: {attempt}" in message
        assert f"I am done ({attempt})." in message
    # A clean tool call resets the counter.
    assert model._parse_actions(_response(tool_calls=[_tool_call()]))[0]["command"] == "ls"
    with pytest.raises(FormatError) as exc:
        model._parse_actions(_response(content="still prose"))
    assert "Consecutive format error: 1" in exc.value.messages[0]["content"]


def test_malformed_reply_falls_back_to_reasoning_and_is_bounded():
    assert malformed_reply(SimpleNamespace(content="", reasoning_content="thinking")) == ("[reasoning only]\nthinking")
    assert malformed_reply(SimpleNamespace(content="")) == "(empty reply)"
    long = malformed_reply(SimpleNamespace(content="x" * 10000))
    assert len(long) < 4100 and "[truncated]" in long


def test_litellm_pin_stays_below_the_broken_mcp_import():
    """Guard the pin in pyproject.toml.

    litellm 1.105+ lazily imports ``litellm.responses.mcp.*`` inside
    ``completion()``, which needs the ``mcp`` extra. Without it every live model
    call raises ModuleNotFoundError before reaching the server. The unit tests
    never notice, because they replay responses.
    """
    from importlib.metadata import version

    major, minor = (int(part) for part in version("litellm").split(".")[:2])
    assert (major, minor) <= (1, 104), (
        f"litellm {version('litellm')} needs a live smoke test before use: "
        "confirm the completion path no longer imports the MCP proxy stack"
    )


def test_query_sizes_the_output_budget_from_the_prompt(monkeypatch):
    from minisweagent.models.litellm_model import LitellmModel

    captured: dict = {}
    monkeypatch.setattr(LitellmModel, "_query", lambda self, messages, **kwargs: captured.update(kwargs))

    def budget(max_model_len: int, prompt_tokens: int, desired: int) -> int:
        model = BudgetedLitellmModel(
            model_name="x",
            max_model_len=max_model_len,
            safety_margin_tokens=100,
            model_kwargs={"max_tokens": desired},
        )
        model._tokenizer = _CallableTokenizer(prompt_tokens)
        model._query([])
        return captured["max_tokens"]

    assert budget(1000, 100, 400) == 400  # room left: the requested budget wins
    assert budget(400, 250, 1000) == 50  # tight context: clamp to what is left
    assert budget(200, 250, 1000) == 1  # over budget: never ask for <= 0 tokens
