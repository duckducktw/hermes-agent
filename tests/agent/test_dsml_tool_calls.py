"""Regression tests for DeepSeek DSML tool-call recovery.

DeepSeek V3.2+/V4-family models (and relays proxying them, e.g. sub2api)
sometimes return tool calls as DSML markup in ``content`` with
``finish_reason="stop"`` instead of the structured ``tool_calls`` field.  Left
unhandled those turned into raw ``<invoke>``/``<parameter>`` scaffolding posted
to the user.  See ``agent/dsml_tool_calls.py``.
"""

from __future__ import annotations

import json

import pytest

from agent.dsml_tool_calls import (
    extract_dsml_tool_calls,
    looks_like_dsml_tool_markup,
    recover_dsml_tool_calls,
    strip_dsml_markup,
)

BAR = "\uff5c"  # full-width vertical bar that brackets the DSML token
BAR2 = BAR + BAR


def _wellformed() -> str:
    """Documented DSML shape: invoke/parameter tags with the DSML token."""
    return (
        "Let me look.\n"
        f"<{BAR}DSML{BAR}tool_calls>\n"
        f'<{BAR}DSML{BAR}invoke name="terminal">\n'
        f'<{BAR}DSML{BAR}parameter name="command" string="true">ls -la /tmp</{BAR}DSML{BAR}parameter>\n'
        f'<{BAR}DSML{BAR}parameter name="timeout" string="false">45</{BAR}DSML{BAR}parameter>\n'
        f"</{BAR}DSML{BAR}invoke>\n"
        f'<{BAR}DSML{BAR}invoke name="read_file">\n'
        f'<{BAR}DSML{BAR}parameter name="path" string="true">/etc/hostname</{BAR}DSML{BAR}parameter>\n'
        f'<{BAR}DSML{BAR}parameter name="limit" string="false">40</{BAR}DSML{BAR}parameter>\n'
        f"</{BAR}DSML{BAR}invoke>\n"
        f"</{BAR}DSML{BAR}tool_calls>"
    )


def _mangled() -> str:
    """Relay-mangled shape: DSML token stripped from most tags.

    Reproduces a real payload observed in the live session DB, where the
    opening tags lost their token and only some closers kept a doubled it.
    """
    return (
        "<terminal>"
        '<parameter name="command">ls -la /tmp</parameter>\n'
        "</invoke>\n"
        f"</{BAR2}DSML{BAR2} parameter>\n"
        f"</{BAR2}DSML{BAR2} invoke>\n"
        f"</{BAR2}DSML{BAR2} calls>"
    )


@pytest.mark.parametrize("builder", [_wellformed, _mangled])
def test_looks_like_dsml_gate(builder):
    assert looks_like_dsml_tool_markup(builder())
    assert not looks_like_dsml_tool_markup("plain reply, nothing to see")
    assert not looks_like_dsml_tool_markup("")


def test_wellformed_extracts_two_calls_with_typed_args():
    calls, cleaned = extract_dsml_tool_calls(_wellformed())
    assert [c["function"]["name"] for c in calls] == ["terminal", "read_file"]
    assert calls[0]["function"]["arguments"] == '{"command": "ls -la /tmp", "timeout": 45}'
    assert calls[1]["function"]["arguments"] == '{"path": "/etc/hostname", "limit": 40}'
    # Prose survives; all scaffolding and parameter bodies are gone.
    assert cleaned == "Let me look."


def test_mangled_extracts_call_and_drops_all_scaffolding():
    calls, cleaned = extract_dsml_tool_calls(_mangled())
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "terminal"
    assert calls[0]["function"]["arguments"] == '{"command": "ls -la /tmp"}'
    assert cleaned == ""


def test_truncated_payload_reports_empty_not_stray_path():
    """A stream cut before the invoke opener has no call and no prose."""
    text = (
        '<parameter name="path">/home/user/docs/plan.md'
        f"</{BAR2}DSML{BAR2} parameter>\n"
        f"</{BAR2}DSML{BAR2} invoke>\n"
        f"</{BAR2}DSML{BAR2} calls>"
    )
    calls, cleaned = extract_dsml_tool_calls(text)
    assert calls == []
    assert cleaned == ""


def test_strip_dsml_markup_is_identity_on_ordinary_text():
    for plain in ("Hello there.", "", "Use <function> in JavaScript", "a < b > c"):
        assert strip_dsml_markup(plain) == plain


def test_strip_dsml_markup_removes_scaffolding():
    out = strip_dsml_markup("before " + _mangled() + " after")
    assert "DSML" not in out
    assert "<parameter" not in out
    assert "before" in out and "after" in out


class _Msg:
    """Stand-in for an OpenAI ChatCompletionMessage (mutable attributes)."""

    def __init__(self, content, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


def test_recover_assigns_real_tool_call_objects():
    msg = _Msg(_wellformed())
    assert recover_dsml_tool_calls(msg) == 2
    # The conversation loop accesses tc.function.name / .arguments / .id.
    assert msg.tool_calls[0].id
    assert msg.tool_calls[0].function.name == "terminal"
    assert msg.tool_calls[0].function.arguments == '{"command": "ls -la /tmp", "timeout": 45}'
    assert msg.content == "Let me look."


def test_recover_is_noop_when_calls_already_structured():
    sentinel = [object()]
    msg = _Msg(_wellformed(), tool_calls=sentinel)
    assert recover_dsml_tool_calls(msg) == 0
    assert msg.tool_calls is sentinel
    assert msg.content == _wellformed()  # untouched


def test_recover_is_noop_on_plain_text():
    msg = _Msg("just a normal answer")
    assert recover_dsml_tool_calls(msg) == 0
    assert msg.tool_calls is None
    assert msg.content == "just a normal answer"


def test_recover_never_raises_on_garbage():
    class _Boom:
        @property
        def tool_calls(self):
            raise RuntimeError("nope")

    assert recover_dsml_tool_calls(_Boom()) == 0


def test_sanitizer_strips_dsml_fragments_from_arguments():
    """Sibling symptom: DSML tokens spliced into the *structured* arguments."""
    from agent.message_sanitization import _repair_tool_call_arguments

    raw = '{"limit": 428, "path": "/tmp/x" ' + BAR2 + "DSML" + BAR2 + "}"
    assert json.loads(_repair_tool_call_arguments(raw, "read_file")) == {
        "limit": 428,
        "path": "/tmp/x",
    }


def test_sanitizer_leaves_valid_payload_mentioning_dsml_alone():
    """A clean payload that merely *mentions* DSML must survive untouched."""
    from agent.message_sanitization import _repair_tool_call_arguments

    raw = '{"path": "/tmp/DSML notes.md", "content": "about DSML"}'
    out = _repair_tool_call_arguments(raw, "write_file")
    assert json.loads(out) == {"path": "/tmp/DSML notes.md", "content": "about DSML"}


def test_conversation_loop_hook_exists_on_agent():
    """The loop calls ``agent._recover_dsml_tool_calls`` — keep it bound.

    Deliberately asserts the *wiring* (method present, mutates in place, no
    ``self`` use) so a future refactor that renames or drops the forwarder fails
    here instead of silently regressing to raw markup in the user's chat.
    """
    from run_agent import AIAgent

    assert hasattr(AIAgent, "_recover_dsml_tool_calls")

    msg = _Msg(_mangled())
    recovered = AIAgent._recover_dsml_tool_calls(msg)

    assert recovered == 1
    assert msg.tool_calls and msg.tool_calls[0].function.name == "terminal"
    assert json.loads(msg.tool_calls[0].function.arguments) == {"command": "ls -la /tmp"}
    assert msg.content == ""


def _spliced_arguments() -> str:
    """Arguments JSON that switched to DSML mid-payload (observed 2026-12-15).

    The call opens as OpenAI argument JSON, then the model switches to DSML for
    the remaining parameter and closes with DSML scaffolding + thinking debris.
    """
    return (
        '{"command": "ssh user@host bash -s < /tmp/umq.sh'
        f"</{BAR}DSML{BAR} parameter>\n"
        f'<{BAR}DSML{BAR} parameter name="timeout" string="false">120</{BAR}DSML{BAR} parameter>\n'
        f"</{BAR}DSML{BAR} invoke>\n"
        f"</{BAR}DSML{BAR} calls></thinking>\n(empty)</thinking>\n(empty)"
    )


def test_sanitizer_recovers_dsml_params_spliced_into_json_arguments():
    from agent.message_sanitization import _repair_tool_call_arguments

    out = _repair_tool_call_arguments(_spliced_arguments(), "terminal")
    assert json.loads(out) == {
        "command": "ssh user@host bash -s < /tmp/umq.sh",
        "timeout": 120,
    }


def test_repair_dsml_arguments_pure_dsml_payload():
    from agent.dsml_tool_calls import repair_dsml_arguments

    raw = (
        f"<{BAR}DSML{BAR}function_calls>\n"
        f'<{BAR}DSML{BAR}invoke name="read_file">\n'
        f'<{BAR}DSML{BAR}parameter name="path" string="true">/etc/hostname</{BAR}DSML{BAR}parameter>\n'
        f'<{BAR}DSML{BAR}parameter name="limit" string="false">40</{BAR}DSML{BAR}parameter>\n'
        f"</{BAR}DSML{BAR}invoke>\n"
        f"</{BAR}DSML{BAR}function_calls>"
    )
    out = repair_dsml_arguments(raw)
    assert out is not None
    assert json.loads(out) == {"path": "/etc/hostname", "limit": 40}


def test_repair_dsml_arguments_ignores_plain_json():
    from agent.dsml_tool_calls import repair_dsml_arguments

    assert repair_dsml_arguments('{"a": 1}') is None


def _reasoning_block(name: str, command: str) -> str:
    return (
        f"<{BAR}DSML{BAR} calls>\n"
        f'<{BAR}DSML{BAR} invoke name="{name}">\n'
        f'<{BAR}DSML{BAR} parameter name="command" string="true">{{command}}</{BAR}DSML{BAR} parameter>\n'
        f"</{BAR}DSML{BAR} invoke>\n"
        f"</{BAR}DSML{BAR} calls>"
    ).replace("{command}", command)


class _ReasoningMsg:
    """Message stand-in carrying a reasoning field (streaming transport shape)."""

    def __init__(self, content="", reasoning_content=None, tool_calls=None, **extra):
        self.content = content
        self.reasoning_content = reasoning_content
        self.tool_calls = tool_calls
        self.model_extra = extra or None


def test_recover_from_reasoning_when_no_structured_calls():
    """Observed 2026-12-26: the model emits the DSML call inside its thinking."""
    reasoning = (
        "The tools look dead. Let me probe once more.\n\n"
        + _reasoning_block("terminal", "echo ok")
        + "\n\nEnough, write the final reply."
    )
    msg = _ReasoningMsg(content="tools returned nothing, stopping", reasoning_content=reasoning)
    assert recover_dsml_tool_calls(msg) == 1
    assert msg.tool_calls[0].function.name == "terminal"
    assert json.loads(msg.tool_calls[0].function.arguments) == {"command": "echo ok"}
    # markup gone from reasoning (every block), prose kept
    assert "DSML" not in msg.reasoning_content
    assert "Enough, write the final reply." in msg.reasoning_content
    assert msg.content == "tools returned nothing, stopping"


def test_recover_from_reasoning_takes_only_the_last_block():
    reasoning = (
        "First attempt:\n\n" + _reasoning_block("terminal", "echo first")
        + "\n\nRetry:\n\n" + _reasoning_block("terminal", "echo second")
        + "\n\nDone thinking."
    )
    msg = _ReasoningMsg(reasoning_content=reasoning)
    assert recover_dsml_tool_calls(msg) == 1
    assert json.loads(msg.tool_calls[0].function.arguments) == {"command": "echo second"}


def test_recover_from_reasoning_skips_buried_block():
    reasoning = (
        _reasoning_block("terminal", "echo old") + "\n\n"
        + "then a long stretch of unrelated thought. " * 80
    )
    msg = _ReasoningMsg(reasoning_content=reasoning)
    assert recover_dsml_tool_calls(msg) == 0
    assert msg.tool_calls is None


def test_recover_scrubs_reasoning_markup_when_calls_already_structured():
    sentinel = [object()]
    msg = _ReasoningMsg(
        reasoning_content="Let me look.\n" + _wellformed(),
        tool_calls=sentinel,
    )
    assert recover_dsml_tool_calls(msg) == 0
    assert msg.tool_calls is sentinel
    assert "DSML" not in msg.reasoning_content
    assert msg.reasoning_content.startswith("Let me look.")


def test_recover_from_reasoning_model_extra_carrier():
    msg = _ReasoningMsg(content="", reasoning_content=None,
                        reasoning="thinking...\n" + _reasoning_block("terminal", "echo ok"))
    assert recover_dsml_tool_calls(msg) == 1
    assert msg.tool_calls[0].function.name == "terminal"


def test_repair_dsml_arguments_returns_json_for_dsml():
    from agent.dsml_tool_calls import repair_dsml_arguments

    raw = (
        f"<{BAR}DSML{BAR}function_calls>\n"
        f'<{BAR}DSML{BAR}invoke name="read_file">\n'
        f'<{BAR}DSML{BAR}parameter name="path" string="true">/etc/hostname</{BAR}DSML{BAR}parameter>\n'
        f"</{BAR}DSML{BAR}invoke>\n"
        f"</{BAR}DSML{BAR}function_calls>"
    )
    out = repair_dsml_arguments(raw)
    assert out is not None
    assert json.loads(out) == {"path": "/etc/hostname"}
