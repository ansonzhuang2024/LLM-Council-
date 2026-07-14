"""3-stage LLM Council orchestration."""

from typing import List, Dict, Any, Tuple
from .openrouter import query_models_parallel, query_model
from .config import COUNCIL_MODELS, CHAIRMAN_MODEL, MAX_HISTORY_TURNS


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
    history_context: str = ""
) -> List[Dict[str, Any]]:
    """
    Stage 1: Collect individual responses from all council models.

    Args:
        user_query: The user's question
        history_context: Optional formatted conversation history

    Returns:
        List of dicts with 'model' and 'response' keys
    """
    if history_context:
        content = f"""{_history_section(history_context)}Now, the user's new question is:

{user_query}"""
    else:
        content = user_query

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


async def stage2_collect_rankings(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
    history_context: str = ""
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """
    Stage 2: Each model ranks the anonymized responses.

    Args:
        user_query: The original user query
        stage1_results: Results from Stage 1
        history_context: Optional formatted conversation history

    Returns:
        Tuple of (rankings list, label_to_model mapping)
    """
    # Create anonymized labels for responses (Response A, Response B, etc.)
    labels = [chr(65 + i) for i in range(len(stage1_results))]  # A, B, C, ...

    # Create mapping from label to model name
    label_to_model = {
        f"Response {label}": result['model']
        for label, result in zip(labels, stage1_results)
    }

    # Build the ranking prompt
    responses_text = "\n\n".join([
        f"Response {label}:\n{result['response']}"
        for label, result in zip(labels, stage1_results)
    ])

    ranking_prompt = f"""{_history_section(history_context)}You are evaluating different responses to the following question:

Question: {user_query}

Here are the responses from different models (anonymized):

{responses_text}

Your task:
1. First, evaluate each response individually. For each response, explain what it does well and what it does poorly.
2. Then, at the very end of your response, provide a final ranking.

IMPORTANT: Your final ranking MUST be formatted EXACTLY as follows:
- Start with the line "FINAL RANKING:" (all caps, with colon)
- Then list the responses from best to worst as a numbered list
- Each line should be: number, period, space, then ONLY the response label (e.g., "1. Response A")
- Do not add any other text or explanations in the ranking section

Example of the correct format for your ENTIRE response:

Response A provides good detail on X but misses Y...
Response B is accurate but lacks depth on Z...
Response C offers the most comprehensive answer...

FINAL RANKING:
1. Response C
2. Response A
3. Response B

Now provide your evaluation and ranking:"""

    messages = [{"role": "user", "content": ranking_prompt}]

    # Get rankings from all council models in parallel
    responses = await query_models_parallel(COUNCIL_MODELS, messages)

    # Format results
    stage2_results = []
    for model, response in responses.items():
        if response is not None:
            full_text = response.get('content', '')
            parsed = parse_ranking_from_text(full_text)
            stage2_results.append({
                "model": model,
                "ranking": full_text,
                "parsed_ranking": parsed
            })

    return stage2_results, label_to_model


async def stage3_synthesize_final(
    user_query: str,
    stage1_results: List[Dict[str, Any]],
    stage2_results: List[Dict[str, Any]],
    history_context: str = ""
) -> Dict[str, Any]:
    """
    Stage 3: Chairman synthesizes final response.

    Args:
        user_query: The original user query
        stage1_results: Individual model responses from Stage 1
        stage2_results: Rankings from Stage 2
        history_context: Optional formatted conversation history

    Returns:
        Dict with 'model' and 'response' keys
    """
    import asyncio

    # Build comprehensive context for chairman
    stage1_text = "\n\n".join([
        f"Model: {result['model']}\nResponse: {result['response']}"
        for result in stage1_results
    ])

    stage2_text = "\n\n".join([
        f"Model: {result['model']}\nRanking: {result['ranking']}"
        for result in stage2_results
    ])

    chairman_prompt = f"""{_history_section(history_context)}You are the Chairman of an LLM Council. Multiple AI models have provided responses to a user's question, and then ranked each other's responses.

Original Question: {user_query}

STAGE 1 - Individual Responses:
{stage1_text}

STAGE 2 - Peer Rankings:
{stage2_text}

Your task as Chairman is to synthesize all of this information into a single, comprehensive, accurate answer to the user's original question. Consider:
- The individual responses and their insights
- The peer rankings and what they reveal about response quality
- Any patterns of agreement or disagreement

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


def parse_ranking_from_text(ranking_text: str) -> List[str]:
    """
    Parse the FINAL RANKING section from the model's response.

    Args:
        ranking_text: The full text response from the model

    Returns:
        List of response labels in ranked order
    """
    import re

    # Look for "FINAL RANKING:" section
    if "FINAL RANKING:" in ranking_text:
        # Extract everything after "FINAL RANKING:"
        parts = ranking_text.split("FINAL RANKING:")
        if len(parts) >= 2:
            ranking_section = parts[1]
            # Try to extract numbered list format (e.g., "1. Response A")
            # This pattern looks for: number, period, optional space, "Response X"
            numbered_matches = re.findall(r'\d+\.\s*Response [A-Z]', ranking_section)
            if numbered_matches:
                # Extract just the "Response X" part
                return [re.search(r'Response [A-Z]', m).group() for m in numbered_matches]

            # Fallback: Extract all "Response X" patterns in order
            matches = re.findall(r'Response [A-Z]', ranking_section)
            return matches

    # Fallback: try to find any "Response X" patterns in order
    matches = re.findall(r'Response [A-Z]', ranking_text)
    return matches


def calculate_aggregate_rankings(
    stage2_results: List[Dict[str, Any]],
    label_to_model: Dict[str, str]
) -> List[Dict[str, Any]]:
    """
    Calculate aggregate rankings across all models.

    Args:
        stage2_results: Rankings from each model
        label_to_model: Mapping from anonymous labels to model names

    Returns:
        List of dicts with model name and average rank, sorted best to worst
    """
    from collections import defaultdict

    # Track positions for each model
    model_positions = defaultdict(list)

    for ranking in stage2_results:
        ranking_text = ranking['ranking']

        # Parse the ranking from the structured format
        parsed_ranking = parse_ranking_from_text(ranking_text)

        for position, label in enumerate(parsed_ranking, start=1):
            if label in label_to_model:
                model_name = label_to_model[label]
                model_positions[model_name].append(position)

    # Calculate average position for each model
    aggregate = []
    for model, positions in model_positions.items():
        if positions:
            avg_rank = sum(positions) / len(positions)
            aggregate.append({
                "model": model,
                "average_rank": round(avg_rank, 2),
                "rankings_count": len(positions)
            })

    # Sort by average rank (lower is better)
    aggregate.sort(key=lambda x: x['average_rank'])

    return aggregate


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
    history_context: str = ""
) -> Tuple[List, List, Dict, Dict]:
    """
    Run the complete 3-stage council process.

    Args:
        user_query: The user's question
        history_context: Optional formatted conversation history

    Returns:
        Tuple of (stage1_results, stage2_results, stage3_result, metadata)
    """
    # Stage 1: Collect individual responses
    stage1_results = await stage1_collect_responses(user_query, history_context)

    # If no models responded successfully, return error
    if not stage1_results:
        return [], [], {
            "model": "error",
            "response": "All models failed to respond. Please try again."
        }, {}

    # Stage 2: Collect rankings
    stage2_results, label_to_model = await stage2_collect_rankings(
        user_query, stage1_results, history_context
    )

    # Calculate aggregate rankings
    aggregate_rankings = calculate_aggregate_rankings(stage2_results, label_to_model)

    # Stage 3: Synthesize final answer
    stage3_result = await stage3_synthesize_final(
        user_query,
        stage1_results,
        stage2_results,
        history_context
    )

    # Prepare metadata
    metadata = {
        "label_to_model": label_to_model,
        "aggregate_rankings": aggregate_rankings
    }

    return stage1_results, stage2_results, stage3_result, metadata
