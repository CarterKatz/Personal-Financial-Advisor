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

### Running the Leon model

Create the Leon Model
```shell
ollama pull llama3.2
ollama create Leon -f Modelfile
```

Create the public 
```shell
ollama serve
python OllamaServer.py
```

(In another terminal)
Call the Leon model
```shell
curl http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is Compound Interest?"}]}'
```
### ADD FUNCTION SUPPORT HERE 

### SQLite transactions database

Python includes SQLite support in its standard library, so no additional package
is needed. From the project root, create or refresh the database from the CSV:

```shell
python3 import_transactions.py
```

This creates `Assets/transactions.db` with a `transactions` table. Re-running
the importer replaces the rows in that table with the current CSV contents.
The generated database is gitignored; the CSV remains the source of truth.

For example, query spending totals by category with Python:

```shell
python3 -c "import sqlite3; db=sqlite3.connect('Assets/transactions.db'); print(db.execute('SELECT category, ROUND(SUM(amount), 2) FROM transactions GROUP BY category ORDER BY category').fetchall())"
```

### Anticipated challenges

Small local models may fail at multi-step tool use. This is itself a finding, and I will log the failure types. Free-tier rate limits will be managed by caching results and keeping the task set modest.
