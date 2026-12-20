# Building and Observing a Multi-Agent Enterprise Assistant with LangGraph and Langfuse

## Lab 4: LLM Observability with Self-Hosted Langfuse

DDM501 Lab 4 adds observability. The multi-agent chatbot from Lab 3 sends a trace of
every chat turn to a Langfuse server that runs on your own machine. Langfuse shows the
execution path, the tokens and cost, and the 👍/👎 feedback of the users.

The evidence report with screenshots is
[docs/observability_report.pdf](docs/observability_report.pdf). A conversation with all
state changes is in [docs/sample_logs.md](docs/sample_logs.md).

![Chat window with feedback buttons](docs/screenshot_feedback.png)

## Setup

Requirements: [uv](https://docs.astral.sh/uv/), Docker with Compose v2, and
[Ollama](https://ollama.com) (or an OpenAI key). Run all commands in the `Lab4` folder.

**1. Install the dependencies and create the credentials**

```bash
uv sync
uv run python -m scripts.init_env
```

The second command creates `.env` with random passwords and a Langfuse API key pair. It
never overwrites an existing `.env`. Do not commit this file.

**2. Start Langfuse**

```bash
docker compose up -d --wait
```

This starts PostgreSQL and the Langfuse web server. On the first start, Langfuse creates
the project `DDM501-Enterprise-Support`, the API keys and the admin account from `.env`.

Open <http://localhost:3000> and log in with `LANGFUSE_ADMIN_EMAIL` and
`LANGFUSE_ADMIN_PASSWORD` from `.env`.

<details>
<summary>Create the account and keys by hand instead</summary>

1. Open <http://localhost:3000>, click **Sign up** and create an account.
2. Create an organization and a project.
3. Open **Settings > API Keys** and click **Create new API keys**.
4. Copy the keys to `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env`. Keep
   `LANGFUSE_HOST=http://localhost:3000`.

</details>

**3. Download the models** (about 5 GB, once)

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

To use OpenAI, switch to option B in `.env`. The prompts then leave your network, but the
traces still stay local.

**4. Start the chatbot**

```bash
uv run python main.py
```

Open <http://127.0.0.1:7860>, ask something and rate the answer. The trace appears in
Langfuse under **Tracing > Traces** within a few seconds.

### Docker commands

| Command | Effect |
| --- | --- |
| `docker compose ps` | Show status and health |
| `docker compose logs -f langfuse` | Follow the server log |
| `docker compose down` | Stop the stack and **keep** all traces |
| `docker compose down -v` | Stop the stack and **delete** all traces and accounts |

If Docker runs inside WSL without Docker Desktop, run the commands in a WSL terminal and
keep it open. Windows stops the containers when the last WSL process ends.

## Environment variables

`.env` is created from [.env.example](.env.example). Both Docker Compose and the chatbot
read it.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LANGFUSE_HOST` | `http://localhost:3000` | Langfuse address; must be internal |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | generated | API keys. Tracing is off if empty |
| `LANGFUSE_ALLOWED_HOSTS` | empty | Extra trusted host names, comma-separated |
| `LANGFUSE_TIMEOUT` | `5` | Seconds per request to Langfuse |
| `LANGFUSE_MAX_RETRIES` | `2` | Retries per batch |
| `LANGFUSE_MAX_CONNECTIONS` | `5` | Maximum parallel connections |
| `LANGFUSE_ADMIN_EMAIL`, `LANGFUSE_ADMIN_PASSWORD` | generated | Login, used on the first start |
| `POSTGRES_PASSWORD`, `NEXTAUTH_SECRET`, `SALT` | generated | Server secrets |
| `POSTGRES_PORT` | `5433` | Host port of PostgreSQL |
| `ROUTER_VERSION` | `v2` | Router version in the trace tag |
| `USER_ID_SALT` | generated | Secret for hashing user names |
| `MODEL_INPUT_PRICE`, `MODEL_OUTPUT_PRICE` | `0.15`, `0.60` | USD per million tokens. Empty: use Langfuse's own price table |
| `LLM_BASE_URL`, `LLM_API_KEY` or `OPENAI_API_KEY` | local Ollama | Model endpoint |
| `CHAT_MODEL`, `ROUTER_MODEL`, `EMBEDDING_MODEL` | `qwen2.5:7b`, same, `nomic-embed-text` | Models |

The remaining variables (`CHUNK_SIZE`, `RETRIEVAL_K`, `SERVER_PORT` and others) are the
same as in Lab 3 and are listed in [app/config.py](app/config.py).

## Architecture

```mermaid
flowchart LR
    U[Browser tab] -->|question| G[Gradio UI]
    G -->|callbacks| W[LangGraph: router and agent]
    W --> L[Ollama]
    W -. spans, tokens .-> F[Langfuse :3000]
    U -->|👍 or 👎| G
    G -->|score for trace id| F
    F --> P[(PostgreSQL)]
```

| File | Content |
| --- | --- |
| `docker-compose.yml` | Langfuse 2 and PostgreSQL 16 with a persistent volume |
| `scripts/init_env.py` | Generates `.env` |
| `app/observability.py` | Traces, scores, prices, connection |
| `app/config.py` | Settings, host and limit validation |
| `app/graph.py` | Router and agents (from Lab 3, with router fixes) |
| `app/ui.py` | Chat and feedback buttons |

### What a trace contains

```text
chat-turn                       trace: question, answer, cost, scores
└─ LangGraph
   ├─ routing_node              which route, and why
   │  ├─ RunnableSequence
   │  │  └─ ChatOpenAI          generation: prompt, output, tokens, cost
   │  └─ select_agent           conditional edge
   └─ rag_agent_node            or general_agent_node
      ├─ policy_retriever       the retrieved policy sections
      └─ RunnableSequence
         └─ ChatOpenAI          generation
```

| Field | Value |
| --- | --- |
| Trace id | UUID created before the graph runs, also shown in the chat |
| `session_id` | UUID of the browser tab. **New chat** keeps it |
| `user_id` | Keyed hash of the login name, or of the client address without a login |
| Tags | `<version>-router-<model>` and `route:rag` or `route:general`; `error` on failure |
| Metadata | `route_taken`, `route_reason`, `search_query`, `thread_id`, model names |
| Score `helpfulness` | User feedback: 1.0 for 👍, 0.0 for 👎. A new click replaces the old one |
| Score `policy_evidence_found` | RAG only: is the answer backed by a quote from the policy? |

### Design decisions

- **Langfuse 2 on purpose.** The lab asks for a web server plus PostgreSQL. Langfuse 3
  also needs ClickHouse, Redis and S3 storage. Server 2 needs SDK 2, whose callback only
  works with LangChain 0.3. Lab 4 therefore uses older LangChain versions than Lab 3.
- **Nothing leaves the network.** The application refuses to start if `LANGFUSE_HOST` is a
  public address such as `cloud.langfuse.com`. Both container ports are bound to
  `127.0.0.1`, and Langfuse's own usage statistics are turned off.
- **Tracing cannot break the chat.** Traces are sent in the background. If Langfuse is
  down, the chat still answers. Feedback is sent directly, because the user must know
  whether it was saved.
- **Costs are reference prices.** Local models have no price. The configured values equal
  those of `gpt-4o-mini` in Langfuse's price table, so the dashboard answers "what would
  this traffic cost there?". Every input token is charged in full. OpenAI charges less for
  cached tokens, so the real bill would be slightly lower.
- **Changes to the compose file from the lab sheet.** Secrets come from `.env`; `SALT`
  was added because Langfuse needs it for API keys; PostgreSQL uses host port 5433,
  because 5432 is often taken; health checks make `--wait` work.

## Case study: debugging the router with traces

With router `v1`, the question "I'm leaving next month, what about my laptop?" got an
answer about business trips. To find the cause:

1. In Langfuse, open **Tracing > Scores**, filter for `helpfulness` = 0 and open the trace.
2. The route `rag` is correct, so this is not a routing error.
3. The metadata field `search_query` shows "What is the company's policy on taking a laptop
   during a business trip?". The router had rewritten the question wrongly.

The rewrite is needed for follow-ups such as "And in Tokyo?". In `v2`, the RAG agent
therefore searches with the original message as well, and sees both. The prompt of `v2`
also separates the earlier conversation from the message to classify, because `v1` sent
greetings to the RAG agent after a policy question.

| Check with the same questions | v1 | v2 |
| --- | --- | --- |
| Correct routes, first message of a chat | 28 of 28 | 28 of 28 |
| Correct routes, after a policy question | 25 of 28 | 28 of 28 |
| "And the meals?" after a hotel question | Wrong ($320 per night) | Correct ($150 per day) |
| "And for P2?" after a P1 question | Declines | Correct (2 hours) |
| The laptop question | Wrong topic | Right topic, but the return deadline is missing |

The 28 questions were also used while improving the router, so the numbers show the
progress between the versions and not the accuracy on unknown questions.

## Tests

```bash
uv run pytest                  # everything
uv run pytest -m "not live"    # offline tests only
uv run ruff check .            # PEP 8 and docstring checks
```

There are 119 tests, and all of them pass. 80 run offline. 39 are marked `live`: they need
Ollama, and one also needs Langfuse. **Live tests are skipped when the servers are not
reachable**, so check that the summary does not report skipped tests.

`tests/test_observability.py` covers:

- trace ids are valid UUIDs, and the id in the chat is the id of the stored trace
- graph nodes become nested spans with session, user, route and version
- feedback with a missing or malformed trace id is rejected without a request
- 👍 and 👎 store 1.0 and 0.0, and a second click replaces the first
- public or malformed Langfuse hosts and invalid connection limits are rejected
- the chat keeps working when Langfuse is down or not configured
- cached prompt tokens are charged
- live: one real turn arrives on the server with spans, tokens, cost and scores

## Known limitations

- `policy_evidence_found` shows that a real policy sentence was quoted. It does not prove
  that the conclusion is correct, so it finds missing policies better than wrong answers.
- `qwen2.5:7b` still gives some weak answers to vague questions. See the case study.
- Without a login, users behind the same address share one `user_id`.
- Langfuse 2 cannot delete traces through its API. The live test leaves one trace per run,
  tagged `test-router-...`, so that you can filter it out.
- Langfuse 2 is the older major version. A long-term production setup should plan the
  move to version 3.

## Submission archive

After committing, this creates a zip file without `.env`, `.venv` and generated files:

```bash
git archive --format=zip -o Lab4.zip HEAD:Lab4
```
