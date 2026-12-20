# Building and Observing a Multi-Agent Enterprise Assistant with LangGraph and Langfuse

## Lab 3: Multi-Agent Chatbot with LangGraph and Gradio

DDM501 Lab 3: an internal assistant with one chat window and two specialist agents.
An LLM router reads each message and sends it to the right one:

- **General Agent**: greetings, general knowledge, coding, mathematics, writing.
- **RAG Agent**: company policy questions, answered only from
  [data/company_policies.txt](data/company_policies.txt).

![Chat window showing the route and evidence of an answer](docs/screenshot.png)

## Setup

Requirements: [uv](https://docs.astral.sh/uv/) and one model provider. uv installs
Python 3.12 by itself if it is missing.

**1. Install the dependencies**

```bash
cd Lab3
uv sync
```

**2. Choose a model provider**

*Option A: Ollama (default, free, runs locally).* Install [Ollama](https://ollama.com),
then download the models (about 5 GB). No `.env` file is needed.

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

*Option B: OpenAI, or any other OpenAI-compatible API.* Copy `.env.example` to `.env`,
comment out option A, then fill in option B with your API key.

**3. Start the application**

```bash
uv run python main.py
```

Open <http://127.0.0.1:7860>. The first answer can take a minute or more while Ollama
loads the model.

Without uv: create a virtual environment, then run `pip install -r requirements.txt`
and `python main.py`.

## Environment variables

All variables are optional. They are read from the environment or from `.env`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint |
| `LLM_API_KEY` | `ollama` | API key (Ollama ignores it) |
| `CHAT_MODEL` | `qwen2.5:7b` | Model of both agents |
| `ROUTER_MODEL` | same as `CHAT_MODEL` | Model of the router |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model of the vector store |
| `REQUEST_TIMEOUT` | `180` | Seconds allowed per model call |
| `POLICIES_PATH` | `data/company_policies.txt` | Knowledge document |
| `CHROMA_DIR` | `chroma_db` | Folder of the vector store |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Chunking, in characters |
| `RETRIEVAL_K` | `4` | Chunks retrieved per question |
| `HISTORY_WINDOW` | `10` | Earlier messages shown to the models |
| `SERVER_NAME` / `SERVER_PORT` | `127.0.0.1` / `7860` | Address of the web server |

The models must support structured output (JSON schema).

## Architecture

```mermaid
flowchart LR
    UI[Gradio UI] --> S([START]) --> R[routing_node]
    R -->|route = general| G[general_agent_node]
    R -->|route = rag| A[rag_agent_node]
    A <--> V[(Chroma)]
    G --> E([END])
    A --> E
    E --> UI
```

| File | Content |
| --- | --- |
| `main.py` | Entry point |
| `app/config.py` | Settings from environment variables |
| `app/database.py` | Chunking, embedding, persistent Chroma index, retrieval |
| `app/graph.py` | State, prompts, router, agents, compiled graph |
| `app/ui.py` | Gradio Blocks interface |
| `scripts/trace_queries.py` | Records the state changes of a sample conversation |

### State

| Field | Written by | Content |
| --- | --- | --- |
| `messages` | UI, agents | Whole conversation, appended by the `add_messages` reducer |
| `query` | router | Latest user message |
| `search_query` | router | The same message as a self-contained question |
| `route`, `route_reason` | router | `general` or `rag`, and why |
| `context` | RAG agent | Retrieved chunks with section and similarity |
| `quotes` | RAG agent | Policy sentences that support the answer |
| `response` | agents | Final answer |

`messages` grows over the conversation. The router resets all other fields, so nothing
leaks from one turn into the next.

### Design decisions

- **Semantic router.** The router model returns a `RouteDecision` (Pydantic schema).
  It sees the recent conversation, so "And in Tokyo?" after a hotel question goes to the
  RAG agent and is searched as a complete question. If the output is invalid, the turn
  goes to the RAG agent, because that agent declines when it has no evidence.
- **Memory.** An `InMemorySaver` checkpointer stores each conversation under its own
  `thread_id`. The UI sends only the new message. If the server was restarted while a
  browser tab stayed open, the conversation is restored from the displayed history.
- **Chunking.** The document is split at its headings, then by
  `RecursiveCharacterTextSplitter`. Every chunk repeats its heading. The index is reused
  between runs and rebuilt when the document, chunking or embedding model changes.
- **Guard against hallucination.** The RAG agent must first copy the policy sentences
  that apply, then answer. The code checks that at least one quote really occurs in the
  retrieved text. If none does, the user gets a fixed "I do not have that information"
  reply instead of the model's answer.
- **No similarity threshold.** With `nomic-embed-text`, questions without an answer
  reached a similarity of 0.63, while some answerable ones scored only 0.42 to 0.51. No
  cut-off separates them, so the quote check does this job.
- **Errors.** A failed turn shows a notification, keeps the question in the text box and
  is removed from the memory, so that it can simply be sent again.

## Tests

```bash
uv run pytest                  # everything
uv run pytest -m "not live"    # offline tests only, no model needed
uv run ruff check .            # PEP 8 and docstring checks
```

There are 66 tests. 30 run offline with a scripted model and check the code around it. 36
are marked `live`: they call the configured model and check its real routing and answers.
**Live tests are skipped when the model server is not reachable**, so check that the
summary does not report skipped tests.

### Results

Measured with `qwen2.5:7b` and `nomic-embed-text` on a laptop with an RTX 4050 (6 GB):

- All 66 tests pass. The live tests cover typical queries and limits of the
  classification, such as "Write a Python function that sums a list of travel expenses"
  (general) or "I lost my computer on the train" (rag).
- The router prompt was improved after one of these queries failed. It was therefore also
  checked on 28 other queries that were not used for tuning: 28 were routed correctly.
- After loading, a turn takes about 3 to 9 seconds.

### Known limitations

- The quote check proves that evidence exists, not that the model reasons correctly from
  it. "Can I fly business class to Sydney?" quotes the right rule (premium economy on long
  flights), but `qwen2.5:7b` adds an approval exception that is not in the policy.
- Vague questions can get an incomplete answer. "I'm leaving next month, what about my
  laptop?" returns the buy-back rule but not the return deadline. The direct question "By
  when must I return my laptop when I leave?" is answered correctly.
- The interface shows the quoted sentences with every RAG answer so that users can check
  them. A larger model should reduce both problems.
- Conversations are kept in memory and are lost when the server stops.

## Sample query logs

The full log with all state changes is in [docs/sample_logs.md](docs/sample_logs.md).
Summary of that conversation:

| Turn | Message | Route | Answer |
| --- | --- | --- | --- |
| 1 | Hello! My name is An. | `general` | Hello An! Nice to meet you. How can I assist you today? |
| 2 | What is the hotel limit per night on a business trip? | `rag` | The hotel limit per night on a business trip is up to $220 in standard cities and up to $320 in high-cost cities. |
| 3 | And in Tokyo? | `rag` | The hotel limit per night on a business trip in Tokyo is $320 per night. |
| 4 | Write a one-line Python function that sums a list of hotel costs. | `general` | Sure! Here's a one-line Python function to sum a list of hotel costs: *(code)* |
| 5 | Does the company offer paid parental leave? | `rag` | I do not have that information in the company policy documents. |
| 6 | Thanks! Do you still remember my name? | `general` | Yes, I remember your name is An. How can I assist you further? |

Example of the state changes in turn 3, a follow-up question:

`routing_node`

```json
{
  "query": "And in Tokyo?",
  "search_query": "What is the hotel limit per night on a business trip in Tokyo?",
  "route": "rag",
  "route_reason": "An is asking about the hotel limit per night for a business trip in a specific city, which depends on the company's own rules.",
  "context": [],
  "quotes": [],
  "response": ""
}
```

`rag_agent_node`

```json
{
  "context": [
    "0.770 Accommodation: Hotel stays on business trips are reimbursed up to $220 per ...",
    "0.622 Business Travel and Meal Allowance: Employees travelling on approved company business receive a ...",
    "0.608 Business Travel and Meal Allowance: Trains are booked in second class unless first class is chea...",
    "0.512 Information Security: Passwords must be at least 14 characters long and multi-fact..."
  ],
  "quotes": [
    "Hotel stays on business trips are reimbursed up to $220 per night in standard cities and up to $320 per night in high-cost cities (London, New York, San Francisco, Singapore, Tokyo and Zurich)."
  ],
  "response": "The hotel limit per night on a business trip in Tokyo is $320 per night.",
  "messages": [
    "+ ai: The hotel limit per night on a business trip in Tokyo is $320 per night."
  ]
}
```

To record a new log: `uv run python -m scripts.trace_queries --write`

## Submission archive

After committing, this creates a zip file without `.env`, `.venv` and generated files:

```bash
git archive --format=zip -o Lab3.zip HEAD:Lab3
```
