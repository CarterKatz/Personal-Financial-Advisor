import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from ollama import Client, ResponseError


MODEL = "qwen2.5:3b"
MAX_REQUEST_SIZE = 1_000_000


def create_ollama_client() -> Client:
    return Client(host="http://localhost:11434")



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
            response = create_ollama_client().chat(
                model=MODEL,
                messages=messages,
                stream=False,
            )
        except ResponseError as error:
            status = error.status_code
            if not isinstance(status, int) or not 400 <= status <= 599:
                status = 502
            self._send_json(status, {"error": error.error})
            return

        self._send_json(200, {"reply": response.message.content})


def main() -> None:
    load_dotenv(Path(__file__).with_name(".env"))
    create_ollama_client()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), OllamaRequestHandler)
    print("Ollama chat route listening at http://127.0.0.1:8000/api/chat")
    server.serve_forever()


if __name__ == "__main__":
    main()
