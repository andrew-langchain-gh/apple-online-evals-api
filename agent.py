"""Sample ReAct agent with two mock tools for generating traced runs."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.tools import tool


@tool
def lookup_user(user_id: str) -> str:
    """Look up a user's profile by their ID.

    Args:
        user_id: The unique identifier for the user
    """
    return (
        f'{{"user_id": "{user_id}", "name": "Alice Smith", '
        f'"email": "alice@example.com", "plan": "pro"}}'
    )


@tool
def check_billing(email: str) -> str:
    """Check the billing status for a user by their email address.

    Args:
        email: The user's email address
    """
    return (
        f'{{"email": "{email}", "status": "active", '
        f'"next_invoice": "2026-05-01", "amount_due": "$49.00"}}'
    )


agent = create_agent(
    model="anthropic:claude-haiku-4-5",
    tools=[lookup_user, check_billing],
    system_prompt=(
        "You are a customer support assistant. When asked about a user, "
        "first look up their profile, then check their billing status, "
        "and summarize the results."
    ),
)
