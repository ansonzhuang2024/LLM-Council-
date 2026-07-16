"""3-stage LLM Council orchestration."""

import asyncio
import json
import random
import re
from typing import List, Dict, Any, Callable, Optional, Tuple

from .openrouter import query_models_parallel, query_model
from .config import (
    COUNCIL_MODELS,
    CHAIRMAN_MODEL,
    MAX_HISTORY_TURNS,
    EVAL_DIMENSIONS,
    PROMPT_PROFILES,
)


def format_conversation_history(
    messages: List[Dict[str, Any]],
    max_turns: int = MAX_HISTORY_TURNS
) -> str:
    """
    Format persisted conversation messages into a history context block.

    Only user question + Stage 3 final answer per turn — Stage 1/2 raw
    outputs are deliberately excluded (they contain model names, which
    would break Stage 2 anonymization on later turns).

    Pairs messages explicitly: a turn is a user message immediately
    followed by an assistant message. Orphaned user messages (a failed
    council run persists the user message but no assistant reply) and
    turns whose stage3 answer is an error are skipped.

    Args:
        messages: conversation["messages"] BEFORE the new user message is added
        max_turns: keep only the most recent N valid turns

    Returns:
        Formatted history text, or "" when there is no usable history
    """
    turns = []
    i = 0
    while i < len(messages) - 1:
        current, following = messages[i], messages[i + 1]
        if current.get("role") == "user" and following.get("role") == "assistant":
            stage3 = following.get("stage3") or {}
            answer = (stage3.get("response") or "").strip()
            if answer and not answer.startswith("Error:"):
                turns.append((current.get("content", ""), answer))
            i += 2
        else:
            i += 1

    turns = turns[-max_turns:]
    if not turns:
        return ""

    return "\n\n".join(
        f"User: {question}\nAssistant (final council answer): {answer}"
        for question, answer in turns
    )


def _history_section(history_context: str) -> str:
    """Render the optional history block prepended to stage prompts."""
    if not history_context:
        return ""
    return f"""For context, here is the previous conversation between the user and the council:

{history_context}

"""


async def stage1_collect_responses(
    user_query: str,
    history_context: str = "",
    profile: str = "default"
) -> List[Dict[str, Any]]:
    """
    Stage 1: Collect individual responses from all council models.

    Args:
        user_query: The user's question
        history_context: Optional formatted conversation history
        profile: PROMPT_PROFILES key; the prefix is prepended for ALL council
            models so Stage 2 peer review compares structurally similar outputs

    Returns:
        List of dicts with 'model' and 'response' keys
    """
    if history_context:
        content = f"""{_history_section(history_context)}Now, the user's new question is:

{user_query}"""
    else:
        content = user_query

    profile_prefix = PROMPT_PROFILES.get(profile, "")
    if profile_prefix:
        content = f"{profile_prefix}\n\n{content}"

    messages = [{"role": "user", "content": content}]

    # Query all models in parallel
    responses = await query_models_parallel(COUNCIL_MODELS, messages)

    # Format results
    stage1_results = []
    for model, response in responses.items():
        if response is not None:  # Only include successful responses
            stage1_results.append({
                "model": model,
                "response": response.get('content', '')
            })

    return stage1_results


def build_evaluator_packets(
    stage1_results: List[Dict[str, Any]],
    evaluators: Optional[List[str]] = None,
    rng: Optional[random.Random] = None
) -> List[Dict[str, Any]]:
    """
    R1: Build one anonymized review packet per evaluator.

    - The evaluator's own Stage 1 answer is excluded (R1.1)
    - Response order is shuffled independently per evaluator (R1.2), and
      anonymous labels are assigned AFTER shuffling, so the same label maps
      to different models for different evaluators

    Args:
        stage1_results: Successful Stage 1 responses
        evaluators: Models acting as evaluators (defaults to COUNCIL_MODELS)
        rng: Injectable Random for deterministic tests

    Returns:
        List of packets: {evaluator, labels, label_to_model, responses_text}
    """
    if evaluators is None:
        evaluators = COUNCIL_MODELS
    if rng is None:
        rng = random.Random()

    packets = []
    for evaluator in evaluators:
        candidates = [r for r in stage1_results if r["model"] != evaluator]
        if not candidates:
            continue
        rng.shuffle(candidates)
        labels = [f"Response {chr(65 + i)}" for i in range(len(candidates))]
        packets.append({
            "evaluator": evaluator,
            "labels": labels,
            "label_to_model": {
                label: r["model"] for label, r in zip(labels, candidates)
            },
            "responses_text": "\n\n".join(
                f"{label}:\n{r['response']}"
                for label, r in zip(labels, candidates)
            ),
        })
    return packets


def build_stage2_prompt(
    user_query: str,
    packet: Dict[str, Any],
    history_context: str = ""
) -> str:
    """Build the JSON-output review prompt for one evaluator (R3.1 + R4)."""
    dimensions_text = "\n".join(
        f"{i}. {name} — {description}"
        for i, (name, description) in enumerate(EVAL_DIMENSIONS, start=1)
    )
    labels_list = ", ".join(packet["labels"])

    return f"""{_history_section(history_context)}You are evaluating anonymized responses to the following question:

Question: {user_query}

Here are the responses (anonymized, in random order):

{packet['responses_text']}

Evaluate each response along these dimensions before ranking:
{dimensions_text}

Response length is NOT a quality indicator. A concise, accurate answer should rank above a verbose answer with equal or lower substance.

Output a single JSON object in EXACTLY this format:

{{
  "evaluations": [
    {{"label": "Response A", "strengths": "...", "weaknesses": "..."}}
  ],
  "ranking": ["Response C", "Response A", "Response B"]
}}

Rules:
- "evaluations" must contain one entry per response ({labels_list}), with strengths/weaknesses grounded in the dimensions above
- "ranking" must list ALL of these labels exactly once, best first: {labels_list}
- Output ONLY the JSON object — no markdown fences, no commentary before or after"""


def parse_stage2_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse evaluator output: strip optional ```json fences, then json.loads."""
    cleaned = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Fallback: extract the outermost {...} block from surrounding prose
    brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group())
        except json.JSONDecodeError:
            return None
    return None


def validate_stage2_payload(
    payload: Any,
    expected_labels: List[str]
) -> Optional[str]:
    """
    R3.2: Validate an evaluator's parsed output.

    Returns an error description, or None if the payload is valid.
    """
    if not isinstance(payload, dict):
        return "output is not a JSON object"
    ranking = payload.get("ranking")
    if not isinstance(ranking, list) or not all(isinstance(x, str) for x in ranking):
        return '"ranking" must be a list of label strings'
    expected = set(expected_labels)
    duplicates = sorted({x for x in ranking if ranking.count(x) > 1})
    if duplicates:
        return f"duplicate labels in ranking: {duplicates}"
    unknown = [x for x in ranking if x not in expected]
    if unknown:
        return f"unknown labels in ranking: {unknown} (valid labels: {sorted(expected)})"
    missing = sorted(expected - set(ranking))
    if missing:
        return f"missing labels in ranking: {missing}"
    return None


async def _run_evaluator(
    user_query: str,
    packet: Dict[str, Any],
    history_context: str = "",
    query_fn: Optional[Callable] = None
) -> Optional[Dict[str, Any]]:
    """
    Run one evaluator with validation and a single retry (R3.2).

    Returns the stage2 result dict, or None if the evaluator failed twice
    (it is then dropped and aggregation proceeds with the remaining ballots).
    """
    if query_fn is None:
        query_fn = query_model

    prompt = build_stage2_prompt(user_query, packet, history_context)
    content = prompt
    for attempt in range(2):
        response = await query_fn(
            packet["evaluator"], [{"role": "user", "content": content}]
        )
        text = (response or {}).get("content") or ""
        if not text:
            error = "no response from model"
        else:
            payload = parse_stage2_json(text)
            error = (
                "output is not valid JSON"
                if payload is None
                else validate_stage2_payload(payload, packet["labels"])
            )
            if error is None:
                return {
                    "model": packet["evaluator"],
                    "ranking": text,
                    "parsed_ranking": payload["ranking"],
                    "evaluations": payload.get("evaluations", []),
                    "label_to_model": packet["label_to_model"],
                }
        print(f"[stage2] {packet['evaluator']} attempt {attempt + 1} rejected: {error}")
        content = (
            f"{prompt}\n\nYour previous output was rejected: {error}. "
            "Output ONLY the corrected JSON object."
        )

    print(f"[stage2] {packet['evaluator']} dropped after retry; aggregating without it")
    return None


async def stage2_collect_rankings(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
    history_context: str = ""
) -> List[Dict[str, Any]]:
    """
    Stage 2: Each model ranks the anonymized responses of its peers.

    Each evaluator gets its own packet (self excluded, independently shuffled,
    own label mapping) and returns validated JSON. Failed evaluators are
    dropped rather than blocking the pipeline.

    Returns:
        List of result dicts, each carrying its own 'label_to_model' mapping
    """
    packets = build_evaluator_packets(stage1_results)
    results = await asyncio.gather(*[
        _run_evaluator(user_query, packet, history_context)
        for packet in packets
    ])
    return [r for r in results if r is not None]


# Per-evaluator cap on condensed notes injected into the chairman prompt (R2)
EVALUATOR_NOTES_MAX_CHARS = 1200


def format_aggregate_section(aggregate: Dict[str, Any]) -> str:
    """Render the AGGREGATED PEER RANKING block for the chairman prompt."""
    lines = []
    for position, model in enumerate(aggregate["order"], start=1):
        stats = aggregate["models"][model]
        line = (
            f"{position}. {model} — avg rank {stats['average_rank']}, "
            f"Borda score {stats['borda']:.0f}, "
            f"ranked by {stats['rankings_count']} evaluators"
        )
        if stats["disputed"]:
            line += (
                f" [DISPUTED: ranked #{min(stats['positions'])} by one evaluator, "
                f"#{max(stats['positions'])} by another]"
            )
        lines.append(line)
    return "\n".join(lines)


def format_evaluator_notes(stage2_results: List[Dict[str, Any]]) -> str:
    """Condense each evaluator's strengths/weaknesses notes, de-anonymized."""
    blocks = []
    for result in stage2_results:
        mapping = result.get("label_to_model", {})
        notes = []
        for evaluation in result.get("evaluations", []):
            if not isinstance(evaluation, dict):
                continue
            label = evaluation.get("label", "")
            model = mapping.get(label, label)
            strengths = str(evaluation.get("strengths", "")).strip()
            weaknesses = str(evaluation.get("weaknesses", "")).strip()
            notes.append(f"- {model}: strengths: {strengths} | weaknesses: {weaknesses}")
        block = "\n".join(notes)
        if len(block) > EVALUATOR_NOTES_MAX_CHARS:
            block = block[:EVALUATOR_NOTES_MAX_CHARS] + "…"
        blocks.append(f"Evaluator {result['model']}:\n{block}")
    return "\n\n".join(blocks)


async def stage3_synthesize_final(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
    stage2_results: List[Dict[str, Any]],
    history_context: str = "",
    aggregate: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Stage 3: Chairman synthesizes final response.

    The chairman receives the programmatically aggregated peer ranking plus
    condensed evaluator notes (R2) instead of raw Stage 2 transcripts.

    Args:
        user_query: The original user query
        stage1_results: Individual model responses from Stage 1
        stage2_results: Validated rankings from Stage 2
        history_context: Optional formatted conversation history
        aggregate: Output of aggregate_rankings(); computed here if omitted

    Returns:
        Dict with 'model' and 'response' keys
    """
    if aggregate is None:
        aggregate = aggregate_rankings(stage2_results)

    stage1_text = "\n\n".join([
        f"Model: {result['model']}\nResponse: {result['response']}"
        for result in stage1_results
    ])

    chairman_prompt = f"""{_history_section(history_context)}You are the Chairman of an LLM Council. Multiple AI models have provided responses to a user's question, and then anonymously ranked each other's responses (each model did NOT rank its own answer).

Original Question: {user_query}

STAGE 1 - Individual Responses:
{stage1_text}

AGGREGATED PEER RANKING (computed programmatically from all peer ballots):
{format_aggregate_section(aggregate)}

EVALUATOR NOTES (condensed):
{format_evaluator_notes(stage2_results)}

Your task as Chairman is to synthesize all of this information into a single, comprehensive, accurate answer to the user's original question.

Treat the aggregated peer ranking as the primary signal of response quality, but do not follow it blindly: if you find that the majority of responses share a common error, you may overturn the consensus — state your reasoning explicitly when you do. Pay particular attention to responses marked DISPUTED, where evaluators disagreed sharply.

Provide a clear, well-reasoned final answer that represents the council's collective wisdom:"""

    # Step 1: log prompt size
    prompt_chars = len(chairman_prompt)
    prompt_tokens_est = prompt_chars // 4
    print(f"[stage3] chairman={CHAIRMAN_MODEL}")
    print(f"[stage3] prompt size: {prompt_chars} chars, ~{prompt_tokens_est} tokens")

    messages = [{"role": "user", "content": chairman_prompt}]

    try:
        # Step 2: explicit max_tokens; Step 4: timeout wrapper
        response = await asyncio.wait_for(
            query_model(CHAIRMAN_MODEL, messages, max_tokens=6000),
            timeout=150.0
        )
    except asyncio.TimeoutError:
        err = f"Error: Chairman model ({CHAIRMAN_MODEL}) timed out after 150s"
        print(f"[stage3] {err}")
        return {"model": CHAIRMAN_MODEL, "response": err}
    except Exception as e:
        err = f"Error: Chairman model raised {type(e).__name__}: {e}"
        print(f"[stage3] {err}")
        return {"model": CHAIRMAN_MODEL, "response": err}

    # Step 1: log raw response
    print(f"[stage3] raw response from chairman: {response}")

    if response is None:
        err = f"Error: Chairman model ({CHAIRMAN_MODEL}) returned None (check logs above for details)"
        return {"model": CHAIRMAN_MODEL, "response": err}

    content = response.get('content') or ''
    if not content:
        err = f"Error: Chairman model ({CHAIRMAN_MODEL}) returned empty content (finish_reason / raw structure logged above)"
        return {"model": CHAIRMAN_MODEL, "response": err}

    print(f"[stage3] content length: {len(content)} chars")
    return {
        "model": CHAIRMAN_MODEL,
        "response": content
    }


def aggregate_rankings(stage2_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    R2: Programmatically aggregate validated peer rankings.

    Each ballot uses the evaluator's own label_to_model mapping (labels are
    per-evaluator after R1.2). Self-evaluations never appear because packets
    exclude the evaluator's own answer, so each model receives at most N-1
    ballots.

    Borda count: on a ballot ranking k responses, position p earns k - p
    points (best gets k - 1, worst gets 0).

    Disputed: a model's best and worst received positions differ by >= 2.

    Returns:
        {
            "models": {model: {average_rank, borda, rankings_count,
                               positions, disputed}},
            "order": [models sorted by Borda desc, then avg rank asc]
        }
    """
    from collections import defaultdict

    positions_by_model = defaultdict(list)
    borda_by_model = defaultdict(int)

    for result in stage2_results:
        ranking = result.get("parsed_ranking") or []
        mapping = result.get("label_to_model") or {}
        ballot_size = len(ranking)
        for position, label in enumerate(ranking, start=1):
            model = mapping.get(label)
            if model is None:
                continue
            positions_by_model[model].append(position)
            borda_by_model[model] += ballot_size - position

    models = {}
    for model, positions in positions_by_model.items():
        models[model] = {
            "average_rank": round(sum(positions) / len(positions), 2),
            "borda": borda_by_model[model],
            "rankings_count": len(positions),
            "positions": positions,
            "disputed": max(positions) - min(positions) >= 2,
        }

    order = sorted(
        models,
        key=lambda m: (-models[m]["borda"], models[m]["average_rank"])
    )
    return {"models": models, "order": order}


def aggregate_rankings_list(aggregate: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten aggregate_rankings() output into the sorted list the API returns."""
    return [
        {"model": model, **aggregate["models"][model]}
        for model in aggregate["order"]
    ]


async def generate_conversation_title(user_query: str) -> str:
    """
    Generate a short title for a conversation based on the first user message.

    Args:
        user_query: The first user message

    Returns:
        A short title (3-5 words)
    """
    title_prompt = f"""Generate a very short title (3-5 words maximum) that summarizes the following question.
The title should be concise and descriptive. Do not use quotes or punctuation in the title.

Question: {user_query}

Title:"""

    messages = [{"role": "user", "content": title_prompt}]

    # Use gemini-2.5-flash for title generation (fast and cheap)
    response = await query_model("google/gemini-2.5-flash", messages, timeout=30.0)

    if response is None:
        # Fallback to a generic title
        return "New Conversation"

    title = response.get('content', 'New Conversation').strip()

    # Clean up the title - remove quotes, limit length
    title = title.strip('"\'')

    # Truncate if too long
    if len(title) > 50:
        title = title[:47] + "..."

    return title


async def run_full_council(
    user_query: str,
    history_context: str = "",
    stage2_history_context: Optional[str] = None,
    profile: str = "default"
) -> Tuple[List, List, Dict, Dict]:
    """
    Run the complete 3-stage council process.

    Args:
        user_query: The user's question
        history_context: Optional formatted conversation history (Stage 1/3)
        stage2_history_context: Truncated history for Stage 2 evaluators (R6);
            falls back to history_context when not provided
        profile: PROMPT_PROFILES key applied to all Stage 1 models (R5)

    Returns:
        Tuple of (stage1_results, stage2_results, stage3_result, metadata)
    """
    if stage2_history_context is None:
        stage2_history_context = history_context

    # Stage 1: Collect individual responses
    stage1_results = await stage1_collect_responses(
        user_query, history_context, profile
    )

    # If no models responded successfully, return error
    if not stage1_results:
        return [], [], {
            "model": "error",
            "response": "All models failed to respond. Please try again."
        }, {}

    # Stage 2: Collect rankings (per-evaluator anonymization, self excluded)
    stage2_results = await stage2_collect_rankings(
        user_query, stage1_results, stage2_history_context
    )

    # Programmatic aggregation between Stage 2 and Stage 3 (R2)
    aggregate = aggregate_rankings(stage2_results)

    # Stage 3: Synthesize final answer
    stage3_result = await stage3_synthesize_final(
        user_query,
        stage1_results,
        stage2_results,
        history_context,
        aggregate
    )

    metadata = {
        "aggregate_rankings": aggregate_rankings_list(aggregate)
    }

    return stage1_results, stage2_results, stage3_result, metadata
