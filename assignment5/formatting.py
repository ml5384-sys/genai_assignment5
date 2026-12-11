"""Prompt formatting and the scalar reward used during post-training."""
import re

MAX_NEW_TOKENS = 20
TOP_K = 40


def prompt_for(question: str) -> str:
    return f"\n\nHuman: {question}\n\nAssistant:"


def format_reward(answer: str) -> float:
    text = answer.strip()
    words = re.findall(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", text)
    if not words:
        return 0.0
    return sum((
        5 <= len(words) <= 15,
        len(text.splitlines()) == 1,
        text[0] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        text.endswith("."),
    )) / 4
