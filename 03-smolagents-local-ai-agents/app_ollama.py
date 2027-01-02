"""Alfred, a web search and world clock assistant for Unit 1."""

import os
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from smolagents import CodeAgent, InferenceClientModel, Model, WebSearchTool, tool


@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """Return the current local date, time, and UTC offset in a time zone.

    Args:
        timezone: An IANA time zone name, such as Europe/Paris or Asia/Kolkata.
    """
    zone_name = timezone.strip()
    try:
        zone = ZoneInfo(zone_name)
    except (ValueError, ZoneInfoNotFoundError):
        return f"Unknown time zone {zone_name!r}. Use an IANA name such as Europe/Paris."

    now = datetime.now(zone)
    return f"Current time in {zone.key} is {now.isoformat(timespec='seconds')}."


def build_model() -> InferenceClientModel:
    """Create the local Ollama model used by the agent."""
    return InferenceClientModel(
        model_id=None,  # the Ollama model name is set in "model" below
        base_url="http://localhost:11434/v1",
        api_key="ollama",  # placeholder, not a real token
        model=os.getenv("OLLAMA_MODEL") or "qwen3:8b",
        max_tokens=2048,
        timeout=600,  # a local model can take longer than the default 120 seconds
        extra_body={"reasoning_effort": "none"},  # faster answers
    )


def build_agent(model: Model | None = None) -> CodeAgent:
    """Create Alfred, optionally using an injected model."""
    return CodeAgent(
        model=build_model() if model is None else model,
        tools=[WebSearchTool(max_results=5), get_current_time_in_timezone],
        name="Alfred",
        description="Search the web and look up the current time around the world.",
        max_steps=6,
    )


def main() -> None:
    from smolagents import GradioUI

    interface = GradioUI(build_agent)
    interface.name = "Alfred"
    interface.launch()


if __name__ == "__main__":
    main()
