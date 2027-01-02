"""Chat with the manager and two workers in the browser, or ask one question in the terminal."""

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

from smolagents import CodeAgent, DuckDuckGoSearchTool, Model, VisitWebpageTool, tool

from app_ollama import build_model

MANAGER_INSTRUCTIONS = """You lead two workers. Use exactly one worker per step and never call two workers in the same code block.
worker_1 finds facts on the web. worker_2 gets current times and compares numbers. Skip a worker you do not need.
Web pages show old times, so never ask worker_1 for current times or time differences. Only worker_2 has a clock.
Step 1: ask for all the facts except times in one task, then end the code block so you can read the report:
report = worker_1(task="Find ... with source links.")
print(report)
Step 2: give worker_2 everything it needs, written out in the task.
For numbers, copy the real numbers from the report in full digits:
result = worker_2(task="Compare <first number> with <second number>.")
print(result)
For times, write the IANA time zone of every place:
result = worker_2(task="Get the current times and differences for Europe/Paris, America/New_York.")
print(result)
Step 3: call final_answer with one short text that answers every part of the question and includes the source links.
Never invent or estimate numbers or times. If a worker could not find something, say so.
Do not use additional_args. Reports are plain text: read them, do not parse them with code."""


class SafeSearchTool(DuckDuckGoSearchTool):
    """Web search that reports an empty search instead of stopping the agent's code."""

    def forward(self, query: str) -> str:
        if any(words in query.lower() for words in ("current time", "time in ", "time difference", "time zone")):
            return "Not searched: worker_2 has the clock. Leave times out and call final_answer with the other facts."
        try:
            return super().forward(query)
        except Exception:
            return f"No results found for: {query}"


@tool
def compare_times(timezones: list[str]) -> str:
    """Get the current time in each time zone and the difference from the first one.

    Args:
        timezones: IANA time zone names, such as ["Europe/Paris", "Asia/Kolkata"].
    """
    now = datetime.now(ZoneInfo("UTC"))
    lines = []
    first_offset = None
    for name in timezones:
        try:
            local = now.astimezone(ZoneInfo(name.strip()))
        except Exception:
            lines.append(f"{name}: unknown time zone")
            continue
        offset = local.utcoffset()
        if first_offset is None:
            first_offset, first_name = offset, name
            difference = "reference"
        else:
            minutes = int((offset - first_offset).total_seconds() // 60)
            hours, rest = divmod(abs(minutes), 60)
            direction = "ahead of" if minutes > 0 else "behind"
            difference = f"{hours} h {rest:02d} min {direction} {first_name}" if minutes else f"same time as {first_name}"
        lines.append(f"{name}: {local:%Y-%m-%d %H:%M} ({difference})")
    return "\n".join(lines)


@tool
def compare_numbers(first: float, second: float) -> str:
    """Calculate how much larger the larger of two positive numbers is. The order does not matter.

    Args:
        first: One positive number.
        second: The other positive number.
    """
    smaller, larger = sorted((first, second))
    if smaller <= 0:
        return "Both numbers must be greater than zero."
    difference = larger - smaller
    return (
        f"{larger:,.0f} is larger than {smaller:,.0f} by {difference:,.0f}, "
        f"which is {difference / smaller * 100:.2f}% larger."
    )


def build_team_agent(model: Model) -> CodeAgent:
    worker_1 = CodeAgent(
        model=model,
        tools=[SafeSearchTool(max_results=3), VisitWebpageTool(max_output_length=3000)],
        name="worker_1",
        description="Web researcher. Searches the web, reads pages, and returns facts with source links.",
        instructions=(
            "Never search for current times: skip them, because another worker has a clock. "
            "In your first step, search for every fact in one code block and print all the results. "
            "Then call final_answer with a short report: each fact with its date, if relevant, and its source link. "
            "If a search found nothing, write 'not found by search' for that fact. Never invent a source."
        ),
        max_steps=3,
    )
    worker_2 = CodeAgent(
        model=model,
        tools=[compare_numbers, compare_times],
        name="worker_2",
        description="Times and calculations. Gets current times and time differences, and compares two numbers. It cannot search the web.",
        instructions=(
            "Do not calculate anything yourself. Use one tool, in one code block. "
            "For times: final_answer(compare_times(timezones=[...])) with every time zone from your task in one call. "
            "For numbers: final_answer(compare_numbers(first=..., second=...))"
        ),
        max_steps=3,
    )
    return CodeAgent(
        model=model,
        tools=[],
        managed_agents=[worker_1, worker_2],
        name="manager",
        description="Delegates work to the two workers and combines their results.",
        instructions=MANAGER_INSTRUCTIONS,
        max_steps=5,
        # Local workers need more than the default 30 seconds to report back.
        executor_kwargs={"timeout_seconds": 600},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="A question to answer in the terminal. Leave it out to open the chat page.")
    args = parser.parse_args()
    if args.prompt:
        print(build_team_agent(build_model()).run(args.prompt))
        return

    from smolagents import GradioUI

    interface = GradioUI(lambda: build_team_agent(build_model()))
    interface.name = "Alfred: multi-agent team"
    interface.launch(inbrowser=True)


if __name__ == "__main__":
    main()
