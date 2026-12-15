### Personal-Financial-Advisor

Can an LLM agent with data-analysis tools give accurate, useful insights about a person’s spending, and how do model size and tool design affect quality? I will compare a small local model against a larger hosted model.

### Hypothesis

(a) Tool-using agents will find more hidden spending patterns and make fewer numeric errors than a baseline that receives raw transactions in the prompt.  
(b) The larger hosted model will outperform the smaller local model.

### Data

Claude generated transaction histories for 3–5 personas over 6–12 months, stored in SQLite. Each persona has planted patterns that serve as ground truth, such as a forgotten subscription or weekend food-delivery spending.


### Models

Leon is an open model from Ollma (llama3.2)
Chris is a model that leverages Groq API and a copy of the gpt-oss-120b model

Tools exposed through function calling or a small MCP server:

- `RUN_SQL_ONLY` = True — read-only SQL queries
- `RUN_SQL_ONLY` = False — Additional purpose-built analytics tools

I will compare four conditions: **local × SQL-only**, **local × purpose-built**, **hosted × SQL-only**, and **hosted × purpose-built**, plus a no-tools baseline. All conditions use the same personas and task prompts.

### Metrics

- **Insight recall:** Fraction of planted patterns the agent identifies.
- **Hallucination rate:** Claims unsupported by the data.
- **Efficiency:** Tool calls and tokens per task.


### SQLite transactions database


```shell
.venv/bin/python ImportTransactions.py
```

This creates `Assets/transactions.db` with a `transactions` table. Re-running
the importer replaces the rows in that table with the current CSV contents.
The generated database is gitignored; the CSV remains the source of truth.


### Leon model
Install the llama model
Windows

```shell
irm https://ollama.com/install.ps1 | iex
```

Linux
```shell
curl -fsSL https://ollama.com/install.sh | sh 
```

Create the Leon Model
```shell
ollama pull llama3.2
ollama create Leon -f Leon
```

Create the Server 
```shell
python3 LeonOllamaServer.py
```

(In another terminal)
Call the Leon model
```shell
curl http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is Compound Interest?"}]}'
```
#### Leon: local Ollama agent

```mermaid
flowchart TD
    A[Start LeonOllamaServer.py] --> B[Create Ollama client]
    B --> C[Start HTTP server on port 8000]
    C --> D[Client POSTs /api/chat with messages]
    D --> E{Valid request format?}
    E -->|No| F[Return 400, 413, or 404]
    E -->|Yes| G[Load run_sql or LeonToolBox.JSON tools]
    G --> H[Send messages and tools to Leon on Ollama]
    H --> I{Does the model request a tool?}
    I -->|No| J[Return the model reply]
    I -->|Yes| K{SQL-only mode?}
    K -->|Yes| L[Execute read-only run_sql on transactions.db]
    K -->|No| M[Execute purpose-built analytics tool]
    L --> N[Add tool result to the conversation]
    M --> N
    N --> O{More than 5 tool rounds?}
    O -->|No| H
    O -->|Yes| P[Return the tool-call limit message]
    J --> Q[Return reply and efficiency metrics]
    P --> Q
```


### Chris Model

(Disable your VPN)
This model requires a GROQ_API_KEY. Go to https://console.groq.com/keys and create an API key. In your .env file (Create one if needed), set your GROQ_API_KEY to whatever Groq gives you.

The Groq agent uses local function calling: Groq chooses a tool, and the Python
process runs that tool against the selected persona's SQLite transactions. It
keeps the database file local, but sends tool results (such as matching
transactions or summaries) to Groq for the model to answer. Install the project
dependencies, add your Groq API key to the project root `.env` file, then run
these commands from the project root:

```shell
.venv/bin/python3 Chris.py
```

Choose a profile when prompted, then ask questions in the terminal. For example:
"How much did I spend on groceries?", "What were my largest transactions this
year?", or "Show my transactions at Greenleaf Grocers." Enter `/quit` to exit.
The database is scoped to the selected profile, and the agent can use category
totals, merchant summaries, recurring-transaction detection, income summaries,
and individual transaction search.

### Model workflow: Chris the hosted Groq Agent

```mermaid
flowchart TD
    A[Start Chris.py] --> B[Load GROQ_API_KEY]
    B --> C[Load personas from transactions.db]
    C --> D[Select one persona]
    D --> E[Initialize system prompt and chat history]
    E --> F[User enters a financial question]
    F --> G[Send question, history, and tools to Groq]
    G --> H{Does the model request a tool?}
    H -->|No| I[Return the model answer]
    H -->|Yes| J{SQL-only mode?}
    J -->|Yes| K[Run run_sql against persona-scoped in-memory data]
    J -->|No| L[Run purpose-built Python analytics tool]
    K --> M[Add tool result to chat history]
    L --> M
    M --> N{More than 8 tool rounds or 10-minute limit?}
    N -->|No| G
    N -->|Yes| O[Return timeout or tool-round limit error]
    I --> P[Record efficiency metrics]
    P --> Q[/quit or next question/]
```

### Anticipated challenges

Small local models may fail at multi-step tool use. This is itself a finding, and I will log the failure types. Free-tier rate limits will be managed by caching results and keeping the task set modest.
