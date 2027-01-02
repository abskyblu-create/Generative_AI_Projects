# 3: Local AI Agents with smolagents and Ollama

This project builds AI agents that answer questions by writing and running short Python code. It contains a single agent that searches the web, a team with a manager and two workers, and Alfred, an agent with a custom time-zone tool. All three run on a local model through Ollama.

**Main result:** the three-agent team answered a question that needs both web facts and live clock times: the capitals of four countries, the current time in each, and the time difference. It took about 3 minutes in the recorded run, with no API token and no API cost.

> **One part is not completed.** The browser automation notebook, which uses Helium to post on social media, is included for reference only and was never run. See [Browser automation with Helium](#browser-automation-with-helium-not-completed).

## Contents

| Part | Script | Recorded run | Status |
| --- | --- | --- | --- |
| Single agent | [single_agent_ollama.py](single_agent_ollama.py) | [Video](Alfred_single_agent.mp4), [HTML](single_agent.html) | Working |
| Multi-agent team | [multi_agent_ollama.py](multi_agent_ollama.py) | [Video](Alfred_multi_agent.mp4), [HTML](multi_agent.html) | Working |
| Alfred, with a time-zone tool | [app_ollama.py](app_ollama.py) | [Screenshots](#alfred-with-a-time-zone-tool) | Unreliable: its web search returned nothing in testing |
| Social media agent with Helium | [Notebook](socialMediaAgent_automatingWebTasksWithHelium.ipynb) | None | **Not completed** |

Download the HTML files to view them in a browser; GitHub shows only their source. The videos have no sound.

## Why Ollama instead of a Hugging Face token

The original plan was to call a model hosted by Hugging Face, which needs an access token. The hosted model returned `402 Payment Required` because the account had no inference credits left.

The project therefore keeps the `smolagents` framework but connects it to `qwen3:8b`, running on the same computer with Ollama. As a result:

- No Hugging Face token is needed, and none is stored in this repository.
- There is no API cost or request quota.
- Prompts go to the local model. Web searches and page visits still use the internet.

The line `api_key="ollama"` in the code is a placeholder, not a real key.

## Results

| Run | Question | Steps | Time | Outcome |
| --- | --- | --- | --- | --- |
| Single agent | Capital of France | 2 | 23 s | Correct, found by web search |
| Multi-agent team | Four capitals, current times and time differences | 3 (manager) | 184 s | Correct |
| Alfred | Capital of Japan and the current time there | 4 | 60 s | Correct, but "Tokyo" came from the model's memory after three failed searches |

The first two rows come from the HTML recordings. Repeating similar questions on the same computer before publishing gave correct answers in 31 seconds (single agent) and 110 seconds (team).

**Alfred failed when its question was repeated.** All its searches failed, it reached its limit of 6 steps without calling the time-zone tool, and it then invented a wrong time for Tokyo.

These are single runs that demonstrate the agents, not a benchmark.

The two videos show separate runs. In the multi-agent video, the first answer gives only the France and India time difference, and a follow-up question is needed to get the others.

## The multi-agent team

```mermaid
flowchart LR
    Q[Question] --> M[manager]
    M -->|facts| W1[worker_1]
    M -->|times and numbers| W2[worker_2]
    W1 --> M
    W2 --> M
    M --> A[Final answer]
```

| Agent | Role | Tools |
| --- | --- | --- |
| `manager` | Delegates the work and combines the results | Calls `worker_1` and `worker_2` |
| `worker_1` | Web research | `SafeSearchTool`, `VisitWebpageTool` |
| `worker_2` | Times and calculations | `compare_times`, `compare_numbers` |

- **`SafeSearchTool`** extends `DuckDuckGoSearchTool`. An empty search no longer stops the agent's code, and searches for current times are refused because web pages show old times.
- **`compare_times` and `compare_numbers`** are custom tools. They use the computer's clock and plain Python, so the model does not do the arithmetic itself.

## Alfred, with a time-zone tool

Alfred has a custom tool, `get_current_time_in_timezone`, and `WebSearchTool`. In the run shown below, the search failed three times. Alfred then used the model's own knowledge for the capital and the custom tool for the time.

![Alfred's chat page showing step 4 and the final answer](screenshot_1_chat_page.png)

![Terminal showing three failed searches, then the successful time-zone call](screenshot_2_terminal_steps.png)

## Run the agents

Tested with Python 3.13.5 on Windows 11. You need [Ollama](https://ollama.com/download), running, and about 5 GB for the model. In PowerShell, from this folder, prepare the project once:

```powershell
ollama pull qwen3:8b
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then start one of the agents:

```powershell
.\.venv\Scripts\python.exe single_agent_ollama.py
.\.venv\Scripts\python.exe multi_agent_ollama.py
.\.venv\Scripts\python.exe app_ollama.py
```

Each script opens a chat page on your computer only, usually at `http://127.0.0.1:7860`. The first two open the browser for you. Press **Ctrl+C** in the terminal to stop.

For a single answer in the terminal, add a question to either of the first two scripts:

```powershell
.\.venv\Scripts\python.exe single_agent_ollama.py "Use web search to find the capital of France."
```

To use another installed Ollama model, set its name first, for example `$env:OLLAMA_MODEL = "gemma4:12b"`. Only `qwen3:8b` was tested.

## Browser automation with Helium (not completed)

[Helium](https://github.com/mherrmann/helium) is a Python library that controls a web browser with simple commands such as `click` and `write`. The [notebook](socialMediaAgent_automatingWebTasksWithHelium.ipynb) describes a workflow in which agents research a topic in the browser, write posts, and publish them on LinkedIn and X.

**This part was not done.** It was an optional extension, set aside because of known conflicts between the required libraries. No cell was run, no browser was automated, and nothing was posted.

A check of the code against `smolagents` 1.26.2 and Selenium 4.55.0 found problems to fix first:

- `ChatAgent` is imported from `smolagents`, but that version does not provide it.
- `close_popups` is passed as a tool without the `@tool` decorator, so `CodeAgent` rejects it.
- `find_elements_by_xpath` no longer exists in Selenium 4. The error is hidden by a broad `except`.
- The parameters `post_to_linkedin` and `post_to_x` have the same names as the functions, so calling them raises `TypeError`.
- The installation cell contains terminal commands, which do not run as Python.

> **Do not run it with a real account as it is.** It places the account password inside the prompt sent to the model, and it publishes without asking for confirmation.

## Limitations

- **Web search is unreliable.** `WebSearchTool` returned no results in testing, so the single agent and the team use `DuckDuckGoSearchTool`. It can also fail.
- **Answers need checking.** When a search fails, the model may answer from memory or invent a result, as Alfred did in the repeat run. A small model can also make mistakes when passing results between agents.
- **Each worker has a narrow job.** Questions outside web facts, times, and comparing two numbers may be slow or incomplete.
- **The agents run code written by the model.** `smolagents` restricts what that code can do, but this is not a full security sandbox.

## Files

```text
.
├── README.md
├── app_ollama.py                        Ollama connection used by all agents, and Alfred
├── single_agent_ollama.py               One agent with web search
├── multi_agent_ollama.py                Manager and two workers
├── requirements.txt                     Python packages
├── Alfred_single_agent.mp4              Video of the single agent (1 min 51 s)
├── Alfred_multi_agent.mp4               Video of the team (7 min 28 s)
├── single_agent.html                    Recorded run: code, steps and output
├── multi_agent.html                     Recorded run: code, steps and output
├── screenshot_1_chat_page.png           Alfred's chat page
├── screenshot_2_terminal_steps.png      Alfred's steps in the terminal
├── certificate_unit1_agents_course.png  Hugging Face course certificate
└── socialMediaAgent_automatingWebTasksWithHelium.ipynb   Not completed, reference only
```

The videos were compressed for GitHub.

## Certificate

The project included Unit 1 of the Hugging Face Agents Course, completed on 2027-01-01.

![Hugging Face Fundamentals of Agents certificate for Ankit Bhatt](certificate_unit1_agents_course.png)

## Credits

- Alfred is based on Unit 1 of the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit1/tutorial) ([source](https://github.com/huggingface/agents-course), Apache License 2.0).
- The agents use [smolagents](https://github.com/huggingface/smolagents) by Hugging Face, [Ollama](https://ollama.com), and [Gradio](https://www.gradio.app).
- The single-agent and multi-agent parts are based on a project by Auday Berro.
- The Helium notebook was supplied with that project and is not my original work. Its workflow matches code in [Smolagents: Build AI Agents in Minutes with Python!](https://www.labellerr.com/blog/building-ai-agents-with-smolagents/) by Puneet Jindal (Labellerr, 2025), which states no open licence. The repository's MIT License does not cover this notebook.
