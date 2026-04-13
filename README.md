# online-evals-api

Demonstrates how to programmatically create LangSmith online evaluators and offline evaluators for a LangChain agent, using only the REST API and SDK (no UI clicks required).

## What's in the box

| File | Purpose |
|---|---|
| `agent.py` | Sample ReAct agent (`create_agent`) with two mock tools: `lookup_user` and `check_billing` |
| `main.py setup` | Pushes a `StructuredPrompt \| ChatOpenAI` judge prompt to the LangSmith hub and creates an LLM-as-judge online evaluator rule via the REST API |
| `main.py trace` | Sends sample agent traces to LangSmith for the online evaluator to score |
| `create_dataset.py` | Extracts human messages and AI responses from downloaded trace JSON files and uploads them as a LangSmith dataset |
| `eval_trajectory.py` | Offline code evaluator that checks the agent's tool-calling trajectory (lookup_user -> check_billing) |
| `RESEARCH.md` | Detailed research notes on the undocumented LangSmith APIs used |

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- A LangSmith account with:
  - An API key
  - A workspace ID (Settings -> General -> copy the ID)
  - `OPENAI_API_KEY` registered as a **workspace secret** (Settings -> Secrets -> Add secret). The online evaluator runs server-side and resolves this secret to call the judge model.
  - `ANTHROPIC_API_KEY` set locally (the sample agent uses Claude Haiku)

## Setup

```bash
# Install dependencies
uv sync

# Configure environment
cp .env.example .env
# Edit .env and fill in your keys:
#   LANGSMITH_API_KEY       - your LangSmith API key
#   LANGSMITH_WORKSPACE_ID  - your workspace UUID (needed for x-tenant-id header)
#   LANGSMITH_PROJECT       - tracing project name (default: online-evals-api)
#   OPENAI_API_KEY          - for the judge model (also must be a workspace secret)
#   ANTHROPIC_API_KEY       - for the sample agent (Claude Haiku)
```

## Usage

### 1. Create the LLM-as-judge online evaluator

Pushes the judge prompt to the LangSmith hub and creates a run rule that scores every root trace on a `helpfulness` boolean key using gpt-4o-mini.

```bash
uv run python main.py setup
```

### 2. Send sample traces

Runs the sample agent N times (default 5). Each run calls `lookup_user` then `check_billing` and produces a traced run that the online evaluator will score automatically.

```bash
uv run python main.py trace        # 5 traces
uv run python main.py trace 10     # 10 traces
```

Go to the LangSmith UI. Under the project online-evals-api you will see sample traces and the online evaluator that we created in step 1.

### 3. Create a dataset from traces

Use the langsmith CLI to download traces locally. Find a trace in the LangSmith UI and copy the trace ID.

```bash
langsmith trace get <trace-id> --full --project <project-name> > traces/<trace-id>.json
```

After you have downloaded full trace JSON files into `traces/`, this extracts the human message (input) and final AI response (reference output) and uploads them as a LangSmith dataset. We then use this dataset to run offline evaluators against to check our trajectory.

Download as many traces as you want and create_dataset.py will create one entry per trace in the dataset.

```bash
uv run python create_dataset.py
```

### 4. Run the offline trajectory evaluator

Runs the agent against the dataset and checks that each trace follows the expected tool-calling sequence: human input -> `lookup_user` -> `check_billing`. The check is lenient -- other nodes (model calls, etc.) may appear between the required steps.

```bash
uv run python eval_trajectory.py
```

Results are uploaded to LangSmith as an experiment linked to the dataset. View them in the LangSmith UI under Datasets -> `online-evals-sample`.

## Architecture

### Online evaluator (LLM-as-judge)

The online evaluator is created via two undocumented API calls:

1. **Push prompt to hub** -- `Client.push_prompt()` with a `StructuredPrompt | ChatOpenAI` runnable. LangSmith splits the runnable: the prompt becomes the commit manifest, the model becomes a sibling `model_config`.
2. **Create run rule** -- `POST /api/v1/runs/rules` with an inline `evaluators[0].structured = {hub_ref, variable_mapping, model}` payload. The `model` field is a LangChain-serialized constructor dict, and the request requires an `x-tenant-id` header with the workspace UUID.

See `RESEARCH.md` for the full investigation, including dead-end approaches and gotchas.

### Offline evaluator (code-based trajectory check)

Uses `client.evaluate()` with a custom evaluator function that:
- Receives the `Run` object from LangSmith
- Fetches all child runs in the trace via `client.list_runs(trace_id=...)`
- Walks the time-sorted child runs and verifies the required tool calls appear in order
- Returns `score=1.0` if the trajectory matches, `score=0.0` with a comment describing what's missing

### Sample agent

A ReAct agent built with `create_agent()` using Claude Haiku and two mock tools:
- `lookup_user(user_id)` -- returns a fake user profile JSON
- `check_billing(email)` -- returns a fake billing status JSON

The system prompt instructs the agent to call both tools in sequence for any user inquiry.
