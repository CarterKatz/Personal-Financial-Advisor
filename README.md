### Personal-Financial-Advisor

Can an LLM agent with data-analysis tools give accurate, useful insights about a person’s spending, and how do model size and tool design affect quality? I will compare a small local model against a larger hosted model.

### Hypothesis

(a) Tool-using agents will find more hidden spending patterns and make fewer numeric errors than a baseline that receives raw transactions in the prompt.  
(b) The larger hosted model will outperform the smaller local model.

### Data

Synthetic transaction histories for 3–5 personas over 6–12 months, stored in SQLite. Each persona has planted patterns that serve as ground truth, such as a forgotten subscription or weekend food-delivery spending.

### Models

An open model served via Ollama (for example, Qwen or Llama 7–8B) and a free-tier hosted model on Groq.

Tools exposed through function calling or a small MCP server:

- `run_sql` — read-only SQL queries
- `spend_by_category` — category-level spending summaries
- Additional purpose-built analytics tools

I will compare four conditions: **local × SQL-only**, **local × purpose-built**, **hosted × SQL-only**, and **hosted × purpose-built**, plus a no-tools baseline. All conditions use the same personas and task prompts.

### Metrics

- **Insight recall:** Fraction of planted patterns the agent identifies.
- **Hallucination rate:** Claims unsupported by the data.
- **Efficiency:** Tool calls and tokens per task.

Everything uses free resources: Python, SQLite, Ollama, Groq’s free tier, and synthetic data.

### Ollama cloud chat route

Create a virtual environment and install the dependencies:

```shell
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Save your key as `OLLAMA_API_KEY` in the root `.env` file, then start the server
with `.venv/bin/python OllamaServer.py`. The server exposes
`POST http://127.0.0.1:8000/api/chat`.
Send JSON containing a non-empty `messages` list, for example:

```json
{
  "messages": [
    {"role": "user", "content": "Summarize how you can help analyze spending."}
  ]
}
```

The route calls Ollama's cloud API with `glm-5.3-flash` and returns the model
text in the `reply` field. The API key is used only by the Python server.

### Anticipated challenges

Small local models may fail at multi-step tool use. This is itself a finding, and I will log the failure types. Free-tier rate limits will be managed by caching results and keeping the task set modest.
