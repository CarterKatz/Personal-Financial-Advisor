import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from litellm import completion
from litellm.exceptions import BadRequestError

from Tools import (
    detect_recurring,
    get_income_summary,
    list_personas,
    search_transactions,
    spend_by_category,
    top_merchants,
)


MODEL = "groq/openai/gpt-oss-120b"
MAX_TOOL_ROUNDS = 8
SYSTEM_PROMPT = """You are Chris, a personal financial analyst.
Answer questions using only the selected user's transaction history. Use the
available tools to look up facts instead of guessing. You can summarize and
explain recorded transactions, but do not give financial recommendations or
claim to be a certified financial advisor. If the records do not answer a
question, say so. Amounts returned by spending tools are positive totals of
outgoing transactions."""

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_transactions",
            "description": (
                "Find the selected user's transactions by merchant, category, "
                "description, and/or date range."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {
                        "type": ["string", "null"],
                        "description": "Optional text to search across merchant, category, and description.",
                    },
                    "start_date": {
                        "type": ["string", "null"],
                        "description": "Optional inclusive start date in YYYY-MM-DD format.",
                    },
                    "end_date": {
                        "type": ["string", "null"],
                        "description": "Optional inclusive end date in YYYY-MM-DD format.",
                    },
                    "limit": {
                        "type": ["integer", "null"],
                        "description": "Maximum results to return, from 1 to 100. Defaults to 20.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spend_by_category",
            "description": "Summarize the selected user's outgoing spending by category and period.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": ["string", "null"]},
                    "period": {
                        "type": ["string", "null"],
                        "enum": ["month", "year", "all", None],
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_merchants",
            "description": "Show merchants with the highest outgoing totals for the selected user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": ["integer", "null"]},
                    "period": {
                        "type": ["string", "null"],
                        "enum": ["month", "year", "all", None],
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_recurring",
            "description": "Find repeated merchant and description pairs for the selected user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "merchant": {"type": ["string", "null"]},
                    "minimum_occurrences": {"type": ["integer", "null"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_income_summary",
            "description": "Summarize the selected user's positive transactions in the Income category.",
            "parameters": {
                "type": "object",
                "properties": {
                    "period": {
                        "type": ["string", "null"],
                        "enum": ["month", "year", "all", None],
                    },
                },
            },
        },
    },
]


def _make_tool_handlers(
    persona_id: str,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    return {
        "search_transactions": lambda arguments: search_transactions(
            persona_id, **arguments
        ),
        "spend_by_category": lambda arguments: spend_by_category(
            persona_id, **arguments
        ),
        "top_merchants": lambda arguments: top_merchants(persona_id, **arguments),
        "detect_recurring": lambda arguments: detect_recurring(
            persona_id, **arguments
        ),
        "get_income_summary": lambda arguments: get_income_summary(
            persona_id, **arguments
        ),
    }


def _tool_calls_from_message(message: Any) -> list[Any]:
    return getattr(message, "tool_calls", None) or []


def answer_question(
    question: str,
    persona_id: str,
    api_key: str,
    messages: list[dict[str, Any]],
) -> str:
    """Run one user turn, handling local tool calls until the model answers."""
    initial_message_count = len(messages)
    messages.append({"role": "user", "content": question})
    handlers = _make_tool_handlers(persona_id)

    for tool_round in range(MAX_TOOL_ROUNDS + 1):
        try:
            response = completion(
                model=MODEL,
                api_key=api_key,
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
            )
        except BadRequestError:
            del messages[initial_message_count:]
            raise
        assistant_message = response.choices[0].message
        tool_calls = _tool_calls_from_message(assistant_message)

        if not tool_calls:
            answer = assistant_message.content
            if not isinstance(answer, str) or not answer:
                raise RuntimeError("The model returned an empty answer.")
            messages.append({"role": "assistant", "content": answer})
            return answer

        if tool_round == MAX_TOOL_ROUNDS:
            raise RuntimeError(
                f"The model exceeded the limit of {MAX_TOOL_ROUNDS} tool rounds."
            )

        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": call.type,
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in tool_calls
                ],
            }
        )

        for call in tool_calls:
            tool_name = call.function.name
            handler = handlers.get(tool_name)
            if handler is None:
                raise RuntimeError(
                    f"The model requested an unsupported tool: {tool_name}"
                )
            try:
                arguments = json.loads(call.function.arguments or "{}")
                if not isinstance(arguments, dict):
                    raise ValueError("Tool arguments must be a JSON object.")
                arguments = {
                    key: value for key, value in arguments.items() if value is not None
                }
                result = handler(arguments)
            except (TypeError, ValueError, sqlite3.Error) as error:
                result = {"error": str(error)}
                print(f"[{tool_name} failed: {error}]")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": tool_name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    raise RuntimeError("The model did not return an answer.")


def _choose_persona() -> dict[str, str]:
    personas = list_personas()
    if not personas:
        raise RuntimeError("No personas were found in the transactions database.")

    print("Available transaction profiles:")
    for persona in personas:
        print(f"  {persona['persona_id']}: {persona['persona_name']}")

    by_id = {persona["persona_id"].casefold(): persona for persona in personas}
    by_name = {persona["persona_name"].casefold(): persona for persona in personas}
    while True:
        selection = input("Choose a profile by ID or name: ").strip().casefold()
        persona = by_id.get(selection) or by_name.get(selection)
        if persona:
            return persona
        print("Please enter one of the listed profile IDs or names.")


def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Set it in the environment or project .env file."
        )

    persona = _choose_persona()
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"{SYSTEM_PROMPT}\n\n"
                f"The selected user is {persona['persona_name']} "
                f"(persona ID: {persona['persona_id']}). All local tools are "
                "restricted to this user's transactions."
            ),
        }
    ]
    print(f"\nChatting about {persona['persona_name']}'s transaction history.")
    print("Type /quit to exit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except EOFError:
            print()
            return
        if question.casefold() in {"/quit", "/exit"}:
            return
        if not question:
            continue

        try:
            answer = answer_question(
                question, persona["persona_id"], api_key, messages
            )
        except BadRequestError as error:
            print(f"\nGroq rejected that request: {error}\n")
            continue
        print(f"Chris: {answer}\n")


if __name__ == "__main__":
    main()
