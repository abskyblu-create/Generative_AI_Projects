"""Chat with the single agent in the browser, or ask one question in the terminal."""

import argparse

from smolagents import CodeAgent, DuckDuckGoSearchTool, Model

from app_ollama import build_model


def build_first_agent(model: Model) -> CodeAgent:
    return CodeAgent(model=model, tools=[DuckDuckGoSearchTool()], max_steps=6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="A question to answer in the terminal. Leave it out to open the chat page.")
    args = parser.parse_args()
    if args.prompt:
        print(build_first_agent(build_model()).run(args.prompt))
        return

    from smolagents import GradioUI

    interface = GradioUI(lambda: build_first_agent(build_model()))
    interface.name = "Alfred: single agent"
    interface.launch(inbrowser=True)


if __name__ == "__main__":
    main()
