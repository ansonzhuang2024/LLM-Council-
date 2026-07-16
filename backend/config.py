"""Configuration for the LLM Council."""

import os
from dotenv import load_dotenv

load_dotenv()

# OpenRouter API key
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# Council members - list of OpenRouter model identifiers
COUNCIL_MODELS = [
    "google/gemini-3.1-pro-preview",
    "google/gemini-3-pro-preview",
    "anthropic/claude-sonnet-4.5",
    "x-ai/grok-4",
]

# Chairman model - synthesizes final response
CHAIRMAN_MODEL = "deepseek/deepseek-v4-pro"

# OpenRouter API endpoint
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Data directory for conversation storage
DATA_DIR = "data/conversations"

# Max number of past (user, assistant) turns injected as history context
MAX_HISTORY_TURNS = 3

# Stage 2 evaluators see a shorter history than Stage 1/3 (R6)
STAGE2_HISTORY_MAX_TURNS = 2

# Evaluation rubric dimensions for Stage 2 peer review (R4)
EVAL_DIMENSIONS = [
    ("Accuracy", "Are the facts and reasoning correct?"),
    ("Completeness", "Does it cover the key aspects of the question?"),
    ("Reasoning quality", "Is the argumentation rigorous, without logical leaps?"),
    ("Actionability", "Are the conclusions executable, with concrete steps?"),
]

# Stage 1 prompt profiles (R5). All council models use the same profile per
# request so Stage 2 peer review compares structurally comparable outputs.
PROMPT_PROFILES = {
    "default": "",  # no wrapping, question passed through as-is
    "critique": (
        "The user is presenting a viewpoint or plan for scrutiny. "
        "Do NOT simply agree or elaborate. Your response must:\n"
        "1. Apply Socratic questioning: ask at least 3 successive 'why' "
        "questions that probe the foundations of the viewpoint, and answer "
        "them yourself where evidence allows.\n"
        "2. Assume the viewpoint is wrong: identify the strongest angles "
        "from which it could be attacked.\n"
        "3. List key premises the user may be taking for granted, and "
        "concrete counterexamples that would falsify the viewpoint.\n"
        "Then give your overall judgment: which parts survive scrutiny "
        "and which do not."
    ),
}
