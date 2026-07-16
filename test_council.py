"""Unit tests for council orchestration: history injection, Stage 2 debiasing,
ranking aggregation, and JSON parsing/validation.

Run: uv run pytest test_council.py
"""

import asyncio
import json
import random

from backend import council
from backend.council import (
    aggregate_rankings,
    build_evaluator_packets,
    build_stage2_prompt,
    format_conversation_history,
    parse_stage2_json,
    stage1_collect_responses,
    validate_stage2_payload,
    _run_evaluator,
)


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


# ---------------------------------------------------------------------------
# R1: Stage 2 debiasing (self-exclusion, independent shuffle, label mapping)
# ---------------------------------------------------------------------------

MODELS = ["m/alpha", "m/beta", "m/gamma", "m/delta"]


def make_stage1(models=MODELS):
    return [{"model": m, "response": f"answer from {m}"} for m in models]


def test_packet_excludes_evaluators_own_response():
    packets = build_evaluator_packets(make_stage1(), evaluators=MODELS)
    assert len(packets) == len(MODELS)
    for packet in packets:
        evaluator = packet["evaluator"]
        assert evaluator not in packet["label_to_model"].values()
        assert f"answer from {evaluator}" not in packet["responses_text"]
        # All peers present exactly once
        assert sorted(packet["label_to_model"].values()) == sorted(
            m for m in MODELS if m != evaluator
        )


def test_evaluator_orders_are_independent():
    # Two evaluators outside the candidate set see the same 4 responses, so
    # their orders are directly comparable. Across 20 seeds at least one run
    # must produce different orders — a shared shuffle would never differ.
    found_difference = False
    for seed in range(20):
        packets = build_evaluator_packets(
            make_stage1(),
            evaluators=["ext/eval1", "ext/eval2"],
            rng=random.Random(seed),
        )
        orders = [
            [p["label_to_model"][label] for label in p["labels"]]
            for p in packets
        ]
        if orders[0] != orders[1]:
            found_difference = True
            break
    assert found_difference


def test_label_mapping_roundtrip():
    packets = build_evaluator_packets(
        make_stage1(), evaluators=MODELS, rng=random.Random(7)
    )
    for packet in packets:
        assert packet["labels"] == [
            f"Response {chr(65 + i)}" for i in range(len(MODELS) - 1)
        ]
        # Each labeled block in responses_text must contain exactly the
        # mapped model's answer
        for label, model in packet["label_to_model"].items():
            assert f"{label}:\nanswer from {model}" in packet["responses_text"]


def test_single_response_only_author_gets_no_packet():
    stage1 = make_stage1(["m/alpha"])
    packets = build_evaluator_packets(stage1, evaluators=["m/alpha", "m/beta"])
    assert [p["evaluator"] for p in packets] == ["m/beta"]


# ---------------------------------------------------------------------------
# R2: programmatic aggregation (Borda, average rank, disputed)
# ---------------------------------------------------------------------------

def test_aggregate_rankings_matches_hand_computation():
    stage2_results = [
        {
            "model": "e1",
            "parsed_ranking": ["Response A", "Response B", "Response C"],
            "label_to_model": {
                "Response A": "mX", "Response B": "mY", "Response C": "mZ"
            },
        },
        {
            "model": "e2",
            "parsed_ranking": ["Response B", "Response C", "Response A"],
            "label_to_model": {
                "Response A": "mY", "Response B": "mX", "Response C": "mZ"
            },
        },
        {
            "model": "e3",
            "parsed_ranking": ["Response B", "Response A", "Response C"],
            "label_to_model": {
                "Response A": "mZ", "Response B": "mY", "Response C": "mX"
            },
        },
    ]
    result = aggregate_rankings(stage2_results)

    # Hand computation:
    # mX positions [1, 1, 3] -> borda 2+2+0=4, avg 1.67, disputed (3-1>=2)
    # mY positions [2, 3, 1] -> borda 1+0+2=3, avg 2.0,  disputed
    # mZ positions [3, 2, 2] -> borda 0+1+1=2, avg 2.33, not disputed
    assert result["order"] == ["mX", "mY", "mZ"]
    assert result["models"]["mX"] == {
        "average_rank": 1.67, "borda": 4, "rankings_count": 3,
        "positions": [1, 1, 3], "disputed": True,
    }
    assert result["models"]["mY"]["borda"] == 3
    assert result["models"]["mY"]["disputed"] is True
    assert result["models"]["mZ"]["average_rank"] == 2.33
    assert result["models"]["mZ"]["disputed"] is False


def test_aggregate_handles_missing_ballots():
    # A dropped evaluator simply means fewer ballots — no crash, N-1 semantics
    result = aggregate_rankings([
        {
            "model": "e1",
            "parsed_ranking": ["Response A"],
            "label_to_model": {"Response A": "mX"},
        }
    ])
    assert result["models"]["mX"]["rankings_count"] == 1
    assert result["models"]["mX"]["borda"] == 0  # sole candidate, k - p = 0


# ---------------------------------------------------------------------------
# R3: JSON output parsing, validation, retry, degradation
# ---------------------------------------------------------------------------

VALID_PAYLOAD = {
    "evaluations": [
        {"label": "Response A", "strengths": "s", "weaknesses": "w"},
        {"label": "Response B", "strengths": "s", "weaknesses": "w"},
    ],
    "ranking": ["Response B", "Response A"],
}
LABELS = ["Response A", "Response B"]


def test_parse_stage2_json_plain_and_fenced_and_prose():
    raw = json.dumps(VALID_PAYLOAD)
    assert parse_stage2_json(raw) == VALID_PAYLOAD
    assert parse_stage2_json(f"```json\n{raw}\n```") == VALID_PAYLOAD
    assert parse_stage2_json(f"Here is my evaluation:\n{raw}") == VALID_PAYLOAD
    assert parse_stage2_json("not json at all") is None


def test_validate_rejects_missing_duplicate_hallucinated():
    ok = dict(VALID_PAYLOAD)
    assert validate_stage2_payload(ok, LABELS) is None

    missing = {**VALID_PAYLOAD, "ranking": ["Response A"]}
    assert "missing" in validate_stage2_payload(missing, LABELS)

    duplicate = {**VALID_PAYLOAD, "ranking": ["Response A", "Response A"]}
    assert "duplicate" in validate_stage2_payload(duplicate, LABELS)

    hallucinated = {**VALID_PAYLOAD, "ranking": ["Response A", "Response D"]}
    assert "unknown" in validate_stage2_payload(hallucinated, LABELS)

    assert validate_stage2_payload("a string", LABELS) is not None


def make_packet():
    return {
        "evaluator": "m/eval",
        "labels": LABELS,
        "label_to_model": {"Response A": "m/alpha", "Response B": "m/beta"},
        "responses_text": "Response A:\na\n\nResponse B:\nb",
    }


def run_evaluator_with(outputs):
    """Drive _run_evaluator with a scripted sequence of model outputs."""
    calls = []

    async def fake_query(model, messages):
        calls.append(messages[0]["content"])
        output = outputs[min(len(calls) - 1, len(outputs) - 1)]
        return None if output is None else {"content": output}

    result = asyncio.run(
        _run_evaluator("q", make_packet(), query_fn=fake_query)
    )
    return result, calls


def test_evaluator_retry_then_success():
    good = json.dumps(VALID_PAYLOAD)
    result, calls = run_evaluator_with(["garbage output", good])
    assert result is not None
    assert result["parsed_ranking"] == ["Response B", "Response A"]
    assert result["label_to_model"] == make_packet()["label_to_model"]
    assert len(calls) == 2
    assert "rejected" in calls[1]  # retry prompt carries the error note


def test_evaluator_dropped_after_two_failures():
    bad = json.dumps({**VALID_PAYLOAD, "ranking": ["Response A", "Response D"]})
    result, calls = run_evaluator_with([bad, "still not json"])
    assert result is None
    assert len(calls) == 2


def test_evaluator_dropped_on_transport_failure():
    result, calls = run_evaluator_with([None, None])
    assert result is None
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# R4/R5: rubric dimensions in prompt, profile prefix in Stage 1
# ---------------------------------------------------------------------------

def test_stage2_prompt_contains_rubric_and_length_notice():
    prompt = build_stage2_prompt("q", make_packet())
    for name, _ in council.EVAL_DIMENSIONS:
        assert name in prompt
    assert "Response length is NOT a quality indicator" in prompt


def test_stage1_critique_profile_prefixes_all_models(monkeypatch):
    captured = {}

    async def fake_query_models_parallel(models, messages):
        captured["content"] = messages[0]["content"]
        return {m: {"content": "ok"} for m in models}

    monkeypatch.setattr(council, "query_models_parallel", fake_query_models_parallel)

    asyncio.run(stage1_collect_responses("my plan is X", profile="critique"))
    assert captured["content"].startswith(council.PROMPT_PROFILES["critique"])
    assert "my plan is X" in captured["content"]

    asyncio.run(stage1_collect_responses("my plan is X", profile="default"))
    assert captured["content"] == "my plan is X"
