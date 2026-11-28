
import os
from pathlib import Path

from dotenv import load_dotenv
from litellm import completion


load_dotenv(Path(__file__).with_name(".env"))

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError(
        "GROQ_API_KEY is missing. Set it in the environment or in the project .env file."
    )

response = completion(
    model="groq/openai/gpt-oss-120b",
    api_key=api_key,
    messages=[
        {"role": "user", "content": "hello from litellm"}
    ],
)
print(response)
