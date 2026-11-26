### Personal-Financial-Advisor


Can an LLM agent with data-analysis tools give accurate, useful insights about a person’s spending, and how do model size and tool design affect quality? I will compare a small local model against a larger hosted model, and a general SQL tool against purpose-built analysis tools.\
###Hypothesis 
(a) Tool-using agents will find more hidden spending patterns and make fewer numeric errors than a baseline that receives raw transactions in the prompt.\ (b) The larger hosted model will outperform the local model, but purpose-built tools will narrow the gap by reducing the multi-step reasoning each model must do.\ 
###Data 
Synthetic transaction histories for [3-5] personas over 6-12 months, stored in SQLite. Each persona has planted patterns that serve as ground truth, such as a forgotten subscription, weekend food-delivery spikes, etc. Merchant strings will be made noisy (e.g., “SQ *BLUE BTL 0423”) to mimic real data.\ 
###Models 
An open model served via Ollama (e.g., Qwen or Llama, 7-8B) and a free-tier hosted model on Groq. Tools: Exposed through function calling or a small MCP server: run_sql (read-only), spend_by_category, top_merchants, detect_recurring, and get_income_summary.
I will compare four conditions: {local, hosted} × {SQL-only tools, purpose-built tools}, plus a no-tools baseline. All conditions use the same personas and task prompts. 
###Metrics 
Insight recall: the fraction of planted patterns the agent identifies.\n 
Numeric accuracy: cited figures checked against values computed directly from the database. Hallucination rate: claims not supported by the data. Efficiency: tool calls and tokens per task.\n
Everything uses free resources Python, SQLite, Ollama, Groq’s free tier, and synthetic data.\n 
###Anticipated challenges 
Small local models may fail at multi-step tool use. This is itself a finding, and I will log the failure types. Free-tier rate limits. I will cache results and keep the task set modest. Reliably identifying paychecks and recurring charges.

