"""Handoff-summary final recovery (LOCAL PATCH handoff-summary-answer).

Provider behaviour measured 2026-11-13 on model `hermes` (relay ai.gdtw.qzz.io): a long turn
(17–22 min, 60–145 API calls) can end with ``finish_reason=stop`` and an ENTIRE visible answer
that is an internal handoff summary — ``<analysis>…</analysis><summary>…</summary>`` with
numbered sections ("Completed Actions", "Optional Next Step"). Five such finals in one evening
across two threads; every one of them was the turn's only visible output.

Delivered, that block is an internal dump; suppressed at the gateway boundary it becomes
silence, which is what the user saw as "做到一半停下來". The loop now treats it as a stall:
same bounded continuation counter as the degenerate-final guard, one durable interim row plus
a nudge that asks for the actual answer.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agent.agent_runtime_helpers import looks_like_handoff_summary
from agent.conversation_loop import (
    _HANDOFF_MAX_CONTINUATIONS, _HANDOFF_SUMMARY_HARD_NUDGE, _HANDOFF_SUMMARY_NUDGE,
)
from agent.turn_final_response import _HANDOFF_SUMMARY_STUB

HANDOFF = (
    "<analysis>\nLet me chronologically work through this conversation.\n\n"
    "**Message 1 (user):** build the workbook.\n</analysis>\n<summary>\n"
    "1. Completed Actions\n   1. BUILT workbook.xlsx — 3 sheets [tool: terminal]\n"
    "2. Active State\n9. Optional Next Step:\n   Re-capture the screenshot, then report.\n</summary>"
)


@pytest.fixture()
def loop_agent():
    from run_agent import AIAgent
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
        agent.client = MagicMock()
        agent._cached_system_prompt = "You are helpful."
        agent._use_prompt_caching = False
        agent.tool_delay = 0
        agent.compression_enabled = False
        agent.save_trajectories = False
        agent._intent_ack_continuation = True
        return agent


def _run(agent, stages):
    agent.client.chat.completions.create.side_effect = stages
    with (
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch("model_tools.handle_function_call", return_value="ok"),
    ):
        return agent.run_conversation("build the workbook")


def _tool_round(call_id):
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call
    return _mock_response(
        content="", finish_reason="tool_calls",
        tool_calls=[_mock_tool_call(name="web_search", arguments="{}", call_id=call_id)],
    )


def _final(text):
    from tests.agent.test_run_agent import _mock_response
    return _mock_response(content=text, finish_reason="stop")


def _last_user_row(agent, call_index):
    kwargs = agent.client.chat.completions.create.call_args_list[call_index].kwargs
    return [m["content"] for m in kwargs["messages"] if m.get("role") == "user"][-1]


class TestHandoffSummaryFinal:
    def test_handoff_summary_after_tool_work_reprompts_for_the_answer(self, loop_agent):
        result = _run(loop_agent, [_tool_round("call_1"), _final(HANDOFF), _final("工作簿建好了，3 個工作表。")])

        assert result["final_response"] == "工作簿建好了，3 個工作表。"
        assert loop_agent.client.chat.completions.create.call_count == 3
        assert _last_user_row(loop_agent, 2) == _HANDOFF_SUMMARY_NUDGE
        contents = [m.get("content") for m in result["messages"]]
        assert contents.index(HANDOFF) + 1 == contents.index(_HANDOFF_SUMMARY_NUDGE)

    def test_handoff_summary_keeps_being_reprompted_past_two(self, loop_agent):
        """The budget is five, not two: a model stuck in summary-mode must be pushed until it
        either acts or the cap is reached — the user should never have to type 繼續."""
        result = _run(loop_agent, [
            _tool_round("call_1"), _final(HANDOFF), _final(HANDOFF), _final(HANDOFF),
            _final("掃描結果拿到了，SSID 3 個。"),
        ])

        assert result["final_response"] == "掃描結果拿到了，SSID 3 個。"
        assert loop_agent.client.chat.completions.create.call_count == 5
        # Third re-prompt onward switches to the hard nudge (call 4 sees it).
        assert _last_user_row(loop_agent, 4) == _HANDOFF_SUMMARY_HARD_NUDGE

    def test_handoff_summary_is_reprompted_without_a_cap(self, loop_agent):
        """LOCAL PATCH (handoff-silent-retry): there is NO retry cap. A model stuck in
        summary-mode is pushed until it actually answers — 25 rounds is far past the old
        five-round budget — and the block never becomes the stored assistant row."""
        rounds = 25
        result = _run(
            loop_agent,
            [_tool_round("call_1")] + [_final(HANDOFF)] * rounds + [_final("工作簿建好了，3 個工作表。")],
        )

        assert result["final_response"] == "工作簿建好了，3 個工作表。"
        assert loop_agent.client.chat.completions.create.call_count == 2 + rounds
        assert _last_user_row(loop_agent, 1 + rounds) == _HANDOFF_SUMMARY_HARD_NUDGE
        assert HANDOFF not in [m.get("content") for m in result["messages"]]

    def test_handoff_summary_without_tool_work_is_not_reprompted(self, loop_agent):
        result = _run(loop_agent, [_final(HANDOFF)])

        assert loop_agent.client.chat.completions.create.call_count == 1
        assert result["final_response"] == _HANDOFF_SUMMARY_STUB


class TestLooksLikeHandoffSummary:
    @pytest.mark.parametrize("text", [HANDOFF, "<analysis>short", "  \n<analysis>\nx"])
    def test_handoff_shapes(self, text):
        assert looks_like_handoff_summary(text)

    @pytest.mark.parametrize("text", [
        "", "   ", "搞定了，commit 21082bd。", "**Done** — 3 sheets built.",
        "<summary>not a handoff</summary>",
        "前面有段落提到 <analysis> 這個標籤但它不是開頭。",
        "x" * 30000 + "\n<analysis> later",
    ])
    def test_answers_are_not_handoffs(self, text):
        assert not looks_like_handoff_summary(text)
