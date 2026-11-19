"""Shared fixtures: keep every test off the real clock and the network pacing."""

import os

# Local .env may enable the live hybrid server. Unit tests always start legacy
# unless an individual test explicitly opts into the hybrid facade.
os.environ["RESEARCH_ENGINE"]="legacy"

import pytest

from tools import rate_limit


@pytest.fixture(autouse=True)
def _no_live_credentials(monkeypatch):
    from config import config
    for name in ("GEMINI_API_KEY","GOOGLE_API_KEY","OPENAI_API_KEY","OPENROUTER_API_KEY",
                 "ANTHROPIC_API_KEY","ZAI_API_KEY","OPENALEX_API_KEY","GITHUB_TOKEN"):
        monkeypatch.delenv(name,raising=False)
        if hasattr(config,name):monkeypatch.setattr(config,name,"")


@pytest.fixture(autouse=True)
def _fake_rate_limit_clock():
    """Replace the arXiv host limiters' clock so no test ever really sleeps."""

    state = {"now": 0.0}

    def now() -> float:
        return state["now"]

    def sleep(seconds: float) -> None:
        state["now"] += seconds

    rate_limit.configure(clock=now, sleep=sleep)
    yield
    rate_limit.configure()
