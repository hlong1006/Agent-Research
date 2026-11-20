"""Search vocabulary for ambiguous topics with a known research meaning."""
import re

from agents.contracts import ResearchPlan
from services.conversation_routing import normalize
from storage.sqlite import StoreError


class ResearchSearchError(StoreError):
    """A known search-stage failure with an allowlisted wire code."""


def is_agent_harness(query: str) -> bool:
    text = normalize(query)
    if not re.search(r"\bharnes(?:s|ses)?\b", text):
        return False
    if re.search(r"\b(?:llms?|agentic|agents?|language models?|mo hinh ngon ngu)\b", text):
        return True
    # Standalone harness requests in this research UI default to agent harness.
    # Keep explicit hardware, safety, and software testing topics separate.
    return not re.search(r"\b(?:tests?|testing|kiem thu|ci cd|wire|wiring|safety|climbing|seat belt|iot|sensor)\b", text)


def agent_harness_plan() -> ResearchPlan:
    return ResearchPlan(
        subquestions=[
            "What is an LLM agent harness and which runtime components does it coordinate?",
            "How do LLM agent harnesses manage tools, state and execution?",
            "Which studies evaluate practical applications of LLM agent harnesses?",
        ],
        queries=["agent harness", "LLM agent runtime", "harness language model"],
    )


def matches_agent_harness(title: str, abstract: str) -> bool:
    text = normalize(f"{title} {abstract}")
    if re.search(r"\b(?:agent|agentic|llm) (?:harness(?:es)?|runtimes?|orchestration|frameworks?)\b", text):
        return True
    harness = re.search(r"\b(?:execution harness(?:es)?|harness(?:es)? for (?:llms?|agents?))\b", text)
    title_harness = re.search(r"\bharness(?:es)?\b", normalize(title))
    agent = re.search(r"\b(?:agents?|agentic|llms?|language models?)\b", text)
    return bool(agent and (harness or title_harness))
