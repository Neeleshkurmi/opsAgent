# Internal Ops Agent

Answers staff questions from company policy documents, and handles requests such as leave and IT tickets
through tools that check permission on every call.

The company, its people and its documents in `data` are fictional.

## Status
- [x] Retrieval, ChromaDB, API and Docker files
- [x] Chunk size chosen by retrieval accuracy and answer quality
- [x] Agent graph with 8 tools and role checks for 3 roles
- [x] Guardrails: jailbreak check on messages, personal data hidden in replies
- [x] Answer cache, model routing, request log and a 50-case quality check

## How it works

    cache -> retrieve -> guard + draft -> gate -> redact          simple policy question
                         guard + route -> gate -> respond -> redact    anything else
                                   ^       |
                                   |       v
                                   +-- call_tool

- **cache** returns the saved answer if the same policy question was asked before. Nothing else is saved:
  answers that used a tool belong to one person. Changing a document, model or prompt empties the cache.
- **retrieve** finds the three closest policy passages.
- **guard** asks the model whether the message tries to manipulate the agent.
- **draft** answers a simple policy question with the smaller, cheaper model. A local comparison with example
  messages decides what is simple, in `src/iops_agent/simple.py`. If the draft finds no answer, the message
  goes to **route**.
- **route** asks the main model whether the request needs a tool, and which one.
- **gate** waits for the guard, which runs beside draft or route to save time. If the message is blocked, the
  draft is thrown away and no tool runs.
- **call_tool** checks permission, runs the tool and logs the attempt. It can repeat up to three times.
- **respond** writes the answer from the passages and the tool results.
- **redact** hides emails, phone numbers, cards, bank details, ID numbers, birth dates and addresses.

## Who can do what

| Tool | Employee | Manager | Admin |
|---|---|---|---|
| `get_leave_balance` | own | own and direct reports | everyone |
| `submit_leave_request` | own | own | own |
| `create_it_ticket` | own | own | own |
| `get_ticket_status` | own | own and direct reports | everyone |
| `list_leave_requests` | no | direct reports | everyone |
| `decide_leave_request` | no | direct reports | everyone except themselves |
| `unlock_account` | no | no | everyone |
| `set_user_role` | no | no | everyone except themselves |

The model picks a tool, but it cannot say who is asking. The server takes the user's id from the signed
token and looks the role up again before each call, in `src/iops_agent/tools.py`.

## Request log
Every request is saved in the `request_log` table of the SQLite file: who asked, the path taken, tools,
seconds, and the model, tokens and cost of each model call. Personal data in the question is hidden first.
Costs use the list prices in `src/iops_agent/usage.py`, so update them when prices change.

## Run it
Copy `.env.example` to `.env`. Add your AICredits key and a `JWT_SECRET`. To use OpenRouter or Gemini
instead, set `LLM_PROVIDER` to `openrouter` or `gemini` and add that key.

With Docker:

    docker compose up --build
    docker compose exec api python -m iops_agent.auth emp-03

Without Docker, in Windows PowerShell with Python 3.11 or newer:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    uvicorn iops_agent.api:app
    python -m iops_agent.auth emp-03     # in a second window, with .venv active

The `auth` command prints a token for a demo user, which lasts eight hours. Open
http://localhost:8000/docs, press **Authorize**, paste the token and try `POST /ask`. The people are listed
in `data/employees.json`: emp-03 is an employee, emp-01 their manager and emp-07 an admin.

The first start downloads an embedding model of about 80 MB. Questions, the retrieved policy text and tool
results are sent to the model provider. Search runs locally.

## Test it
    pytest
    python evals/compare_chunks.py          # retrieval accuracy, no key needed
    python evals/access_control.py          # 40 unauthorized attempts, no key needed
    python evals/access_control.py --live   # the same with the real model
    python evals/jailbreak_guard.py         # 100 attacks and 100 normal messages, real model
    python evals/pii_redaction.py           # hidden personal data, no key needed
    python evals/answer_quality.py          # answer quality with the real model
    python evals/regression.py              # 50 fixed cases, real model. Run after any change
    python evals/performance.py             # time and cost, before and after, real model

`regression.py` ends with an error if quality has dropped, so it can stop a build.

Results are in `evals/results`: `chunking.md` explains the chunk size, `guardrails.md` the safety checks and
`performance.md` the time and cost.

## Limits
- The company systems are a local SQLite file, and `auth` stands in for a real sign-in.
- The agent does not remember earlier messages.
- Names are not hidden in replies, because answers about leave and accounts need them.
- Personal data that a user types is still sent to the model provider. Only replies are filtered.
- The jailbreak check reads the user's message, not text inside policy documents or tickets.
- The cache only recognises the same question in the same words, ignoring case and punctuation.
- Only AICredits has a smaller model set up. With another provider, the main model answers everything.
- Actions run at once, without asking "are you sure?".
