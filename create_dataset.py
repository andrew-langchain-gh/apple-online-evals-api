"""Create a LangSmith dataset from downloaded trace files.

Reads each JSON trace in traces/, extracts the human message (input) and
the final AI response (reference_output), and uploads them as examples
to a LangSmith dataset.

Usage:
    uv run python create_dataset.py
"""

from __future__ import annotations

import glob
import json

from dotenv import load_dotenv
from langsmith import Client


DATASET_NAME = "online-evals-sample"
TRACES_DIR = "traces"


def extract_example(path: str) -> dict:
    """Return {input, reference_output} extracted from a full trace JSON."""
    with open(path) as f:
        data = json.load(f)

    root = data["runs"][0]

    human_message = root["inputs"]["messages"][0]["content"]

    ai_response = None
    for msg in reversed(root["outputs"]["messages"]):
        if msg.get("type") == "ai" and isinstance(msg.get("content"), str) and msg["content"].strip():
            ai_response = msg["content"]
            break

    if ai_response is None:
        raise ValueError(f"No AI text response found in {path}")

    return {
        "input": human_message,
        "reference_output": ai_response,
    }


def main() -> None:
    load_dotenv()
    client = Client()

    paths = sorted(glob.glob(f"{TRACES_DIR}/*.json"))
    if not paths:
        print(f"No trace files found in {TRACES_DIR}/")
        return

    examples = []
    for path in paths:
        ex = extract_example(path)
        examples.append(ex)
        print(f"  {path}")
        print(f"    input: {ex['input'][:80]}")
        print(f"    ref:   {ex['reference_output'][:80]}...")

    dataset = client.create_dataset(
        dataset_name=DATASET_NAME,
        description="Sample inputs and reference outputs extracted from traced agent runs.",
    )
    print(f"\nCreated dataset {DATASET_NAME!r} (id={dataset.id})")

    client.create_examples(
        inputs=[{"input": ex["input"]} for ex in examples],
        outputs=[{"reference_output": ex["reference_output"]} for ex in examples],
        dataset_id=dataset.id,
    )
    print(f"Uploaded {len(examples)} example(s).")


if __name__ == "__main__":
    main()
