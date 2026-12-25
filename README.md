# Build a simple AI research agent

A small agent in plain Python. No agent framework, so you can read every part.

**Agent = model + tools + memory, running in a loop.**

```mermaid
flowchart TD
    Q([Your question]) --> H[("Short-term memory<br/>chat history")]
    N[("Long-term memory<br/>saved notes")] --> C
    H --> C["Build the context<br/>instructions + notes + history that fits"]
    C --> M{{"Model thinks"}}
    M --> D{Needs a tool?}
    D -- Yes --> T["Our code runs the tool<br/>search, read, calculate, save note"]
    T -- result added to history --> H
    T -. save_note writes .-> N
    D -- No --> A([Answer])
```

The loop stops after 6 model calls at most.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/):

```powershell
winget install --id=astral-sh.uv -e                # Windows
# curl -LsSf https://astral.sh/uv/install.sh | sh  # macOS and Linux
```

Then, in the project folder:

```powershell
uv sync                      # creates .venv and installs everything
Copy-Item .env.example .env  # macOS and Linux: cp .env.example .env
```

Open `.env` and add a key from [Groq](https://console.groq.com) or
[OpenRouter](https://openrouter.ai). Never commit that file.

```powershell
uv run streamlit run app.py
```

| Provider | Default model | Notes |
|---|---|---|
| `groq` (default) | `openai/gpt-oss-120b` | Fast. The free tier has per-minute and daily limits. |
| `openrouter` | `nvidia/nemotron-3.5-lightning:free` | Free models have a daily limit and can be busy. |
| `ollama` | `llama3.2:3b` | Runs on your own computer. |

Switch in the sidebar, or for the step scripts set `LLM_PROVIDER` in `.env`.

Do not type private information into the chat: it is sent to the provider, and free
models may log it.

## Learn it step by step

| Step | Run | What you learn |
|---|---|---|
| 1 | `notebook/agent-notebook.ipynb` or `uv run python -m steps.step1_llm` | A model alone forgets everything between calls |
| 2 | `uv run python -m steps.step2_tool` | The model *asks* for a tool, our code runs it |
| 3 | `uv run python -m steps.step3_agent_loop` | A loop turns tool calls into an agent |
| 4 | `uv run python -m steps.step4_memory` | Memory is just sending the history again |
| 5 | `uv run python -m steps.step5_context_rot` | What goes wrong when history grows |

## Files

| File | Job |
|---|---|
| `llm.py` | Talks to the model |
| `tools.py` | Wikipedia search, article reader, calculator |
| `memory.py` | Saved notes and the context window |
| `agent.py` | The loop |
| `context_rot.py` | The experiment |
| `app.py` | Streamlit screen |

## Context: the three ideas

- **Context window**: how much text fits into one call.
- **Overflow**: the history no longer fits, so something is left out. Here we drop the
  oldest turns. The model cannot know what it never received.
- **Context rot**: everything still fits, but answers get worse as the context fills
  with old, repeated or conflicting text.

Fixes shown in this project:

1. **Compaction**: replace old turns with a summary. A summary can lose details.
2. **Long-term memory**: save important facts as notes and add them to every call.
3. **Short tool results**: we keep only the first 4,000 characters of an article.

## Development

```powershell
uv run pytest                          # offline tests, no API key needed
uv run ruff check .                    # lint
uv add <package>                       # add a dependency
```
