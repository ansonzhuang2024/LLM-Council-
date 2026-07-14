"""Unit tests for conversation history formatting and injection.

Run: uv run pytest test_council.py
"""

import asyncio

from backend import council
from backend.council import format_conversation_history, stage1_collect_responses


def make_turn(question: str, answer: str):
    """Build a persisted (user, assistant) message pair."""
    return [
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "stage1": [{"model": "m1", "response": "raw1"}],
            "stage2": [{"model": "m1", "ranking": "FINAL RANKING:\n1. Response A"}],
            "stage3": {"model": "chairman", "response": answer},
        },
    ]


def test_empty_messages_returns_empty_string():
    assert format_conversation_history([]) == ""


def test_single_turn_formats_question_and_stage3_only():
    messages = make_turn("What is MLCC?", "MLCC is a multilayer ceramic capacitor.")
    result = format_conversation_history(messages)
    assert result == (
        "User: What is MLCC?\n"
        "Assistant (final council answer): MLCC is a multilayer ceramic capacitor."
    )
    # Stage 1/2 raw outputs must never leak into history (anonymization)
    assert "raw1" not in result
    assert "FINAL RANKING" not in result
    assert "m1" not in result


def test_truncates_to_max_turns_keeping_most_recent():
    messages = []
    for i in range(5):
        messages += make_turn(f"Q{i}", f"A{i}")
    result = format_conversation_history(messages, max_turns=3)
    assert "Q0" not in result and "Q1" not in result
    for i in (2, 3, 4):
        assert f"Q{i}" in result and f"A{i}" in result
    # Order preserved: oldest kept turn first
    assert result.index("Q2") < result.index("Q3") < result.index("Q4")


def test_orphaned_user_message_is_skipped():
    # A failed council run persists the user message with no assistant reply
    messages = (
        make_turn("Q1", "A1")
        + [{"role": "user", "content": "orphaned question"}]
        + make_turn("Q2", "A2")
    )
    result = format_conversation_history(messages)
    assert "orphaned question" not in result
    assert "Q1" in result and "A1" in result
    assert "Q2" in result and "A2" in result


def test_error_stage3_turn_is_skipped():
    messages = make_turn("Q1", "A1") + make_turn(
        "Q2", "Error: Chairman model timed out after 150s"
    )
    result = format_conversation_history(messages)
    assert "Q1" in result
    assert "Q2" not in result
    assert "Error:" not in result


def test_missing_or_empty_stage3_is_skipped_without_crash():
    messages = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "stage1": [], "stage2": []},  # no stage3 key
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "stage3": {"model": "chairman", "response": ""}},
        {"role": "user", "content": "Q3"},
        {"role": "assistant", "stage3": None},
    ]
    assert format_conversation_history(messages) == ""


def test_stage1_injects_history_into_prompt(monkeypatch):
    captured = {}

    async def fake_query_models_parallel(models, messages):
        captured["content"] = messages[0]["content"]
        return {m: {"content": "ok"} for m in models}

    monkeypatch.setattr(council, "query_models_parallel", fake_query_models_parallel)

    history = format_conversation_history(make_turn("Q1", "A1"))
    asyncio.run(stage1_collect_responses("follow-up question", history))
    assert "Q1" in captured["content"]
    assert "A1" in captured["content"]
    assert "follow-up question" in captured["content"]
    # History comes before the new question
    assert captured["content"].index("A1") < captured["content"].index("follow-up question")


def test_stage1_without_history_sends_query_unchanged(monkeypatch):
    captured = {}

    async def fake_query_models_parallel(models, messages):
        captured["content"] = messages[0]["content"]
        return {m: {"content": "ok"} for m in models}

    monkeypatch.setattr(council, "query_models_parallel", fake_query_models_parallel)

    asyncio.run(stage1_collect_responses("first question"))
    assert captured["content"] == "first question"
