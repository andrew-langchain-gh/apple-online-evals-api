"""Upload an LLM-as-judge online evaluator to a LangSmith tracing project.

Usage:
  uv run python main.py setup   — push hub prompt + create the online evaluator rule
  uv run python main.py trace   — send sample traces for the evaluator to score

LangSmith's Python SDK has no first-class method for creating online
evaluators. This sample combines the officially supported API pattern
(https://support.langchain.com/articles/1714979062) with the model-bundling
approach the LangSmith UI uses.

Setup flow:
  1. Push a `StructuredPrompt | ChatOpenAI` runnable to the LangSmith prompt
     hub via `Client.push_prompt`. The hub stores the prompt template + JSON
     output schema in the commit manifest and extracts the chat model into a
     sibling `model_config` + `model_provider`. **The model must live in the
     hub commit** — at evaluator runtime the server reconstructs the chain
     from the hub, not from the rule's inline `model` field (which is only
     used for creation-time validation and not persisted).
  2. `POST /api/v1/runs/rules` with an inline
     `evaluators[0].structured = {hub_ref, variable_mapping, model}` where
     `model` is a **LangChain-serialized `ChatOpenAI` constructor dict** and
     `openai_api_key` is a `{"lc":1,"type":"secret","id":[...]}` reference
     to a workspace-registered secret. The request **must** include an
     `x-tenant-id` header with the workspace UUID.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import requests
from dotenv import load_dotenv
from langchain_core.prompts.structured import StructuredPrompt
from langchain_openai import ChatOpenAI
from langsmith import Client
from langsmith.utils import LangSmithConflictError


EVAL_DISPLAY_NAME = "answer-helpfulness (sample)"
FEEDBACK_KEY = "helpfulness"
HUB_PROMPT_IDENTIFIER = "answer-helpfulness-online-eval"
JUDGE_MODEL = "gpt-4o-mini"

SAMPLE_PROMPTS = [
    "Can you look up user U-1001 and check their billing?",
    "I need the profile and billing info for user U-2045.",
    "What's the billing status for user U-3378?",
    "Pull up user U-4412 and tell me about their account.",
    "Check on user U-5590 — are they current on payments?",
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def ensure_project(client: Client, project_name: str) -> str:
    """Return the tracing project UUID, creating the project if needed."""
    try:
        project = client.read_project(project_name=project_name)
    except Exception:
        project = client.create_project(project_name=project_name)
    return str(project.id)


# ---------------------------------------------------------------------------
# Setup: push prompt + create rule
# ---------------------------------------------------------------------------


def build_judge_chain() -> Any:
    """Return a `StructuredPrompt | ChatOpenAI` runnable to push to the hub.

    The model **must** be bundled into the pushed prompt because at evaluator
    runtime the server reconstructs the chain from the hub commit — the inline
    `model` in the rule payload is only used for creation-time validation.

    Input variables are `inputs` and `outputs`: at evaluator-run time the
    rule's `variable_mapping` feeds the traced run's full `input`/`output`
    dicts into those two mustache slots.
    """
    schema = {
        "type": "object",
        "title": "HelpfulnessScore",
        "description": "Binary helpfulness grade for a QA response.",
        "properties": {
            FEEDBACK_KEY: {
                "type": "boolean",
                "description": (
                    "True if the answer directly and usefully addresses the "
                    "user's question."
                ),
            },
        },
        "required": [FEEDBACK_KEY],
        "additionalProperties": False,
    }

    prompt = StructuredPrompt.from_messages_and_schema(
        [
            (
                "system",
                "You are a strict grader. Decide whether the assistant's "
                "answer is helpful for the user's question. Return JSON "
                "that matches the provided schema.",
            ),
            ("human", "Question:\n{{inputs}}\n\nAnswer:\n{{outputs}}"),
        ],
        schema=schema,
        template_format="mustache",
    )

    model = ChatOpenAI(model=JUDGE_MODEL, temperature=0)
    return prompt | model


def push_judge_prompt(client: Client) -> str:
    """Push the judge prompt+model to the LangSmith hub; return its `hub_ref`.

    `Client.push_prompt` splits the `StructuredPrompt | ChatOpenAI` runnable:
    the commit manifest stores the `StructuredPrompt`, and the `ChatOpenAI` is
    extracted into a sibling `model_config` + `model_provider`. At evaluator
    runtime, the server reads both and reconstructs the full chain.

    LangSmith rejects no-op commits with 409 ("Nothing to commit") — that just
    means the prompt already exists at the content we would have pushed, so
    `:latest` is still valid and we can proceed.
    """
    try:
        url = client.push_prompt(HUB_PROMPT_IDENTIFIER, object=build_judge_chain())
        print(f"Pushed hub prompt: {url}")
    except LangSmithConflictError as exc:
        if "Nothing to commit" not in str(exc):
            raise
        print(f"Hub prompt {HUB_PROMPT_IDENTIFIER!r} already up to date.")
    return f"{HUB_PROMPT_IDENTIFIER}:latest"


def build_rule_payload(session_id: str, hub_ref: str) -> dict[str, Any]:
    """Return a `RunRulesCreateSchema` body for an inline LLM-as-judge evaluator.

    The `model` sub-field must be a **LangChain-serialized constructor dict**
    (not a flat `{"provider":...,"name":...}` config) and the secret for
    `openai_api_key` must be registered in the LangSmith workspace.
    """
    return {
        "display_name": EVAL_DISPLAY_NAME,
        "session_id": session_id,
        "is_enabled": True,
        "sampling_rate": 1.0,
        "filter": "and(eq(is_root, true))",
        "evaluators": [
            {
                "structured": {
                    "hub_ref": hub_ref,
                    "variable_mapping": {
                        "inputs": "input",
                        "outputs": "output",
                    },
                    "model": {
                        "lc": 1,
                        "type": "constructor",
                        "id": ["langchain", "chat_models", "openai", "ChatOpenAI"],
                        "name": "ChatOpenAI",
                        "kwargs": {
                            "model_name": JUDGE_MODEL,
                            "temperature": 0,
                            "openai_api_key": {
                                "lc": 1,
                                "type": "secret",
                                "id": ["OPENAI_API_KEY"],
                            },
                        },
                    },
                }
            }
        ],
    }


def create_rule(
    client: Client, payload: dict[str, Any], workspace_id: str
) -> dict[str, Any]:
    """POST the rule, sending `x-tenant-id` so the server can resolve the model.

    Without `x-tenant-id`, the server fails to look up the workspace secret
    referenced by `openai_api_key` and rejects the payload with
    "Failed to validate chain: RunnableSequence must have at least 2 steps,
    got 0". `Client.request_with_retries` does not set this header, so we
    call `requests.post` directly with the SDK's api_url + key.
    """
    resp = requests.post(
        f"{client.api_url}/runs/rules",
        json=payload,
        headers={
            "x-api-key": client.api_key,
            "x-tenant-id": workspace_id,
            "content-type": "application/json",
        },
    )
    resp.raise_for_status()
    return resp.json()


def list_rules_for_project(client: Client, session_id: str) -> list[dict[str, Any]]:
    resp = client.request_with_retries(
        "GET",
        "/runs/rules",
        request_kwargs={"params": {"session_id": session_id}},
    )
    resp.raise_for_status()
    body = resp.json()
    return body if isinstance(body, list) else body.get("rules", [])


def cmd_setup(client: Client, project_name: str, workspace_id: str) -> int:
    session_id = ensure_project(client, project_name)
    print(f"Tracing project: {project_name} ({session_id})")

    hub_ref = push_judge_prompt(client)
    payload = build_rule_payload(session_id, hub_ref)
    print("Creating online evaluator rule...")
    created = create_rule(client, payload, workspace_id)
    print(f"Created rule id={created.get('id')} name={created.get('display_name')!r}")

    rules = list_rules_for_project(client, session_id)
    print(f"Project now has {len(rules)} rule(s):")
    for r in rules:
        print(f"  - {r.get('id')}  {r.get('display_name')!r}  enabled={r.get('is_enabled')}")

    print("\nFull create response:")
    print(json.dumps(created, indent=2, default=str))
    return 0


# ---------------------------------------------------------------------------
# Trace: send sample runs for the evaluator to score
# ---------------------------------------------------------------------------


def cmd_trace(client: Client, project_name: str, count: int) -> int:
    from agent import agent  # noqa: E402 — lazy import keeps setup fast

    ensure_project(client, project_name)
    prompts = (SAMPLE_PROMPTS * ((count // len(SAMPLE_PROMPTS)) + 1))[:count]

    print(f"Sending {count} sample trace(s) to project {project_name!r}...")
    for i, prompt in enumerate(prompts, 1):
        result = agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config={"recursion_limit": 10},
        )
        answer = result["messages"][-1].content
        print(f"  [{i}/{count}] {prompt!r}")
        print(f"           -> {answer[:80]}...")

    client.flush()
    print("Done. Traces flushed — the online evaluator will score them shortly.")
    return 0


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> int:
    load_dotenv()

    api_key = os.environ.get("LANGSMITH_API_KEY")
    workspace_id = os.environ.get("LANGSMITH_WORKSPACE_ID")
    project_name = os.environ.get("LANGSMITH_PROJECT", "online-evals-api")
    if not api_key:
        print("LANGSMITH_API_KEY must be set in your environment.", file=sys.stderr)
        return 1

    client = Client()

    args = sys.argv[1:]
    command = args[0] if args else ""

    if command == "setup":
        if not workspace_id:
            print(
                "LANGSMITH_WORKSPACE_ID must be set — it's sent as the "
                "`x-tenant-id` header, which the server needs to resolve "
                "the OpenAI secret.",
                file=sys.stderr,
            )
            return 1
        return cmd_setup(client, project_name, workspace_id)

    if command == "trace":
        count = int(args[1]) if len(args) > 1 else 5
        return cmd_trace(client, project_name, count)

    print(
        "Usage:\n"
        "  uv run python main.py setup          "
        "Push hub prompt + create evaluator rule\n"
        "  uv run python main.py trace [N=5]    "
        "Send N sample traces for the evaluator to score",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
