#Chris Model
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
    model="groq/openai/gpt-oss-120b", # This model does not support parrallel tool use, so the functions will be executed sequentialy
    api_key=api_key,
    messages=[
        {"role": "system", 
        "content": "Your name is Chris, you are a personal financial analyst. You will be given some financial transactions and you are tasked with answering users questions about their transaction history. 
        Do not make up anything. Remember that you are not certified to give financial advice, so don't offer any recommendations."}
    ],
)
print(response)
#Grok has documentation for functions here: https://console.groq.com/docs/tool-use/overview