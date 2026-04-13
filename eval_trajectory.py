"""Offline trajectory evaluator for the sample agent.

Checks that each traced run follows the expected tool-calling sequence:
  1. A node that receives the human input
  2. A `lookup_user` tool call
  3. A `check_billing` tool call

The check is lenient — other nodes (model calls, extra tool calls, etc.)
may appear between the required steps. We only verify that the three
required nodes appear **in order**.

Usage:
    uv run python eval_trajectory.py
"""

from __future__ import annotations

from dotenv import load_dotenv
from langsmith import Client
from langsmith.schemas import Example, Run


DATASET_NAME = "online-evals-sample"

REQUIRED_SEQUENCE = [
    {"name": "lookup_user", "run_type": "tool"},
    {"name": "check_billing", "run_type": "tool"},
]


def has_human_input(root_run: Run, child_runs: list[Run]) -> bool:
    """Check that the trace received a human message.

    The evaluate framework wraps the agent call, so the root run's inputs
    are the dataset row ({"input": "..."}), not the agent's messages format.
    We check for either shape, and also look for a child run whose inputs
    contain a human/user message.
    """
    inputs = root_run.inputs or {}
    if isinstance(inputs.get("input"), str) and inputs["input"].strip():
        return True
    messages = inputs.get("messages", [])
    if any(m.get("role") == "user" or m.get("type") == "human" for m in messages):
        return True
    for run in child_runs:
        child_msgs = (run.inputs or {}).get("messages", [])
        if any(m.get("role") == "user" or m.get("type") == "human" for m in child_msgs):
            return True
    return False


def check_trajectory(root_run: Run, child_runs: list[Run]) -> dict:
    """Verify the required nodes appear in order within the trace.

    Returns an evaluation result dict with:
      - score: 1.0 if all checks pass, 0.0 otherwise
      - comment: description of what passed or failed
    """
    if not has_human_input(root_run, child_runs):
        return {"key": "trajectory", "score": 0.0, "comment": "No human input found in trace."}

    sorted_runs = sorted(child_runs, key=lambda r: r.start_time)

    seq_idx = 0
    for run in sorted_runs:
        if seq_idx >= len(REQUIRED_SEQUENCE):
            break
        expected = REQUIRED_SEQUENCE[seq_idx]
        if run.name == expected["name"] and run.run_type == expected["run_type"]:
            seq_idx += 1

    if seq_idx < len(REQUIRED_SEQUENCE):
        missing = REQUIRED_SEQUENCE[seq_idx:]
        names = ", ".join(f"{s['name']} ({s['run_type']})" for s in missing)
        found = ", ".join(f"{s['name']}" for s in REQUIRED_SEQUENCE[:seq_idx])
        comment = f"Missing required steps: {names}."
        if found:
            comment += f" Found: {found}."
        return {"key": "trajectory", "score": 0.0, "comment": comment}

    return {
        "key": "trajectory",
        "score": 1.0,
        "comment": "All required steps found in order: human input -> lookup_user -> check_billing.",
    }


def trajectory_evaluator(run: Run, example: Example | None = None) -> dict:
    """Evaluator function compatible with `client.evaluate()`.

    Fetches all runs in the trace and delegates to `check_trajectory`.
    A short wait ensures child runs have been ingested by the server.
    """
    import time
    time.sleep(3)

    client = Client()
    child_runs = list(client.list_runs(trace_id=run.trace_id))
    non_root = [r for r in child_runs if r.id != run.id]
    return check_trajectory(run, non_root)


def target(inputs: dict) -> dict:
    """Invoke the sample agent with the dataset input."""
    from agent import agent

    result = agent.invoke(
        {"messages": [{"role": "user", "content": inputs["input"]}]},
        config={"recursion_limit": 10},
    )
    return {"response": result["messages"][-1].content}


def main() -> None:
    load_dotenv()
    client = Client()

    results = client.evaluate(
        target,
        data=DATASET_NAME,
        evaluators=[trajectory_evaluator],
        experiment_prefix="trajectory-check",
        description="Verify agent calls lookup_user then check_billing in order.",
        max_concurrency=0,
    )

    print("\nResults:")
    for result in results:
        feedback = result.get("evaluation_results", {}).get("results", [])
        for f in feedback:
            print(f"  score={f.score}  comment={f.comment}")


if __name__ == "__main__":
    main()
