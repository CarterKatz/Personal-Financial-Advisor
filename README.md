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
ollama ollama create Leon -f Personal-Financial-Advisor/Modelfile
```

Create the Server 
```shell
python3 Personal-Financial-Advisor/OllamaServer.py
```

(In another terminal)
Call the Leon model
```shell
curl http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is Compound Interest?"}]}'
```
### Ask about transaction history from the command line

The Groq agent uses local function calling: Groq chooses a tool, and the Python
process runs that tool against the selected persona's SQLite transactions. It
keeps the database file local, but sends tool results (such as matching
transactions or summaries) to Groq for the model to answer. Install the project
dependencies, add your Groq API key to the project root `.env` file, then run
these commands from the project root:

```shell
.venv/bin/python ImportTransactions.py
.venv/bin/python Agent.py
```

Choose a profile when prompted, then ask questions in the terminal. For example:
"How much did I spend on groceries?", "What were my largest transactions this
year?", or "Show my transactions at Greenleaf Grocers." Enter `/quit` to exit.
The database is scoped to the selected profile, and the agent can use category
totals, merchant summaries, recurring-transaction detection, income summaries,
and individual transaction search.

### SQLite transactions database

Python includes SQLite support in its standard library, so no additional package
is needed. From the project root, create or refresh the database from the CSV:

```shell
.venv/bin/python ImportTransactions.py
```

This creates `Assets/transactions.db` with a `transactions` table. Re-running
the importer replaces the rows in that table with the current CSV contents.
The generated database is gitignored; the CSV remains the source of truth.

For example, query spending totals by category with Python:

```shell
.venv/bin/python -c "import sqlite3; db=sqlite3.connect('Assets/transactions.db'); print(db.execute('SELECT category, ROUND(SUM(amount), 2) FROM transactions GROUP BY category ORDER BY category').fetchall())"
```

### Anticipated challenges

Small local models may fail at multi-step tool use. This is itself a finding, and I will log the failure types. Free-tier rate limits will be managed by caching results and keeping the task set modest.
