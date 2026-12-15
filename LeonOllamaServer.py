import json

import sqlite3
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from ollama import Client, ResponseError

from Evaluate import Efficiency
from Tools import (
    DATABASE_PATH,
    detect_recurring,
    get_income_summary,
    spend_by_category,
    top_merchants,
)

MODEL = "Leon"
MAX_REQUEST_SIZE = 1_000_000
MAX_TOOL_ROUNDS = 5
ROOT = Path(__file__).resolve().parent
TOOLBOX_PATH = ROOT / "LeonToolBox.JSON"
RUN_SQL_ONLY = False 
MAX_SQL_ROWS = 1000

AVAILABLE_TOOLS = {
    "spend_by_category": spend_by_category,
    "top_merchants": top_merchants,
    "detect_recurring": detect_recurring,
    "get_income_summary": get_income_summary,
}

SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": (
            "Run a read-only SQL query against the transactions table. "
            "Only SELECT queries over transactions are allowed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A read-only SELECT query against transactions.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def load_tools() -> list[dict[str, Any]]:
    if RUN_SQL_ONLY:
        return [SQL_TOOL]

    with TOOLBOX_PATH.open(encoding="utf-8") as toolbox_file:
        toolbox = json.load(toolbox_file)

    tools = toolbox.get("tools")
    if not isinstance(tools, list):
        raise RuntimeError("LeonToolBox.JSON must contain a tools list")
    return tools


def run_sql(query: str) -> dict[str, Any]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    def authorize(
        action: int,
        first_argument: str | None,
        second_argument: str | None,
        database_name: str | None,
        trigger_name: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and first_argument == "transactions":
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    database_uri = f"{DATABASE_PATH.as_uri()}?mode=ro"
    with closing(sqlite3.connect(database_uri, uri=True)) as connection:
        connection.set_authorizer(authorize)
        cursor = connection.execute(query)
        columns = [description[0] for description in cursor.description or ()]
        rows = cursor.fetchmany(MAX_SQL_ROWS + 1)

    truncated = len(rows) > MAX_SQL_ROWS
    return {
        "columns": columns,
        "rows": [list(row) for row in rows[:MAX_SQL_ROWS]],
        "truncated": truncated,
    }


def execute_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if RUN_SQL_ONLY:
        tool = run_sql if tool_name == "run_sql" else None
    else:
        tool = AVAILABLE_TOOLS.get(tool_name)
    if tool is None:
        return {"error": f"Unknown tool: {tool_name}"}

    try:
        result = tool(**arguments)
    except (TypeError, ValueError, sqlite3.Error) as error:
        return {"error": str(error)}

    if not isinstance(result, (dict, list, str, int, float, bool)) and result is not None:
        return {"error": "Tool returned an unsupported result type"}
    return result if isinstance(result, (dict, list)) else {"result": result}


def create_ollama_client() -> Client:
    return Client(host="http://localhost:11434")


def chat_with_tools(
    client: Client,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> tuple[str, dict[str, int | float]]:
    conversation = list(messages)
    started_at = time.monotonic()
    responses: list[Any] = []

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat(
            model=MODEL,
            messages=conversation,
            tools=tools,
            stream=False,
        )
        responses.append(response)
        tool_calls = getattr(response.message, "tool_calls", None)
        if not tool_calls:
            reply = response.message.content or ""
            elapsed = time.monotonic() - started_at
            return reply, Efficiency(responses, elapsed_seconds=elapsed)

        conversation.append(response.message)

        for tool_call in tool_calls:
            function = tool_call.function
            arguments = function.arguments
            if not isinstance(arguments, dict):
                arguments = {}

            result = execute_tool(function.name, arguments)
            conversation.append(
                {
                    "role": "tool",
                    "tool_name": function.name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    elapsed = time.monotonic() - started_at
    reply = "The tool call limit was reached before the answer could be completed."
    return reply, Efficiency(responses, elapsed_seconds=elapsed)



class OllamaRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/api/chat":
            self._send_json(404, {"error": "Not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "A valid Content-Length header is required"})
            return

        if content_length < 0 or content_length > MAX_REQUEST_SIZE:
            self._send_json(413, {"error": "Request body is too large"})
            return

        try:
            payload = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON"})
            return

        messages = payload.get("messages") if isinstance(payload, dict) else None
        if not isinstance(messages, list) or not messages or not all(
            isinstance(message, dict)
            and isinstance(message.get("role"), str)
            and isinstance(message.get("content"), str)
            for message in messages
        ):
            self._send_json(
                400,
                {"error": "messages must be a non-empty list of role/content objects"},
            )
            return

        try:
            client = create_ollama_client()
            tools = load_tools()
            reply, efficiency = chat_with_tools(client, messages, tools)
        except ResponseError as error:
            status = error.status_code
            if not isinstance(status, int) or not 400 <= status <= 599:
                status = 502
            self._send_json(status, {"error": error.error})
            return
        except json.JSONDecodeError as error:
            self._send_json(500, {"error": f"Invalid tool configuration: {error}"})
            return
        except (OSError, RuntimeError) as error:
            self._send_json(500, {"error": str(error)})
            return

        self._send_json(200, {"reply": reply, "efficiency": efficiency})


def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    create_ollama_client()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), OllamaRequestHandler)
    print("Ollama chat route listening at http://127.0.0.1:8000/api/chat")
    server.serve_forever()


if __name__ == "__main__":
    main()
