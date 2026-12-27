# Agentic E-commerce Support

A customer-support agent for an online shop, built with LangGraph. It finds out what a customer wants, looks up their orders, answers policy questions with a source, and hands over to a person when it should. Refunds always wait for a person's decision.

**All data is synthetic.** The customers, orders, products and policies are invented, and no real money moves.

## The problem

A support chatbot that lets an LLM decide everything is risky. It can be talked into a refund, show one customer another customer's order, or invent a policy.

This project gives the LLM two small jobs: sort the message, and put policy text into words. Plain code does everything that can cause damage, and a person approves every refund.

## Features

| The customer wants | What the agent does |
|---|---|
| Order status | Looks up the order, only among the customer's own orders |
| A policy answer | Searches the policy documents and answers with the source, or hands over |
| A refund | Checks the return rules in code, saves a request and waits for a person |
| A person | Saves a handoff with the reason and a summary |
| Something else | Declines politely |
| Unclear | Asks one question, then hands over if it is still unclear |

There is also:

- a chat page and an approvals page
- a terminal chat with the same agent
- optional tracing in Langfuse, without message text
- one shared limit for all Groq calls, made for the free plan

## Screenshots

**A refund request in the chat**

![Chat page with a refund request that waits for review](docs/images/chat-refund.png)

**The approvals page**

![Approvals page with a refund request to approve or reject](docs/images/approvals.png)

**One refund message in Langfuse, newest step first**

![Steps of one refund message in Langfuse, with the newest step at the top](docs/images/langfuse-trace.png)

## Architecture

```mermaid
flowchart TD
    page["Chat page"] --> api["FastAPI: signed session cookie"]
    api --> service["SupportChat: checks who owns the chat"]
    cli["Terminal chat"] --> service
    service --> classify["classify (LLM): intent and order number"]

    classify -->|order_status| order["Order lookup"]
    classify -->|policy_question| search["Policy search (ChromaDB)"]
    classify -->|return_refund| rules["Return rules in Python"]
    classify -->|out_of_scope| decline["Polite decline"]
    classify -->|unclear| ask["One clarifying question"]
    classify -->|human_request or still unclear| handoff["Handoff to a person"]

    search --> answer["Answer (LLM), then checks in code"]
    search -->|nothing relevant| handoff
    answer -->|not covered, or a check failed| handoff
    rules -->|late or partly returnable| handoff
    rules -->|eligible| save["Save a pending request"]
    save --> pause["Pause until a person decides"]
    admin["Approvals page or terminal"] -->|approve or reject| pause

    order --> db[("SQLite: shop data")]
    save --> db
    handoff --> db
    service --> checkpoints[("SQLite: saved chats")]
```

Every LLM call goes to Groq (`openai/gpt-oss-20b`) and passes the shared call limit first. The embedding model runs locally.

## Design decisions

- **Code decides who can get a refund, not the LLM.** The return rules are one pure Python function with tests for the exact last day.
- **The customer's identity never comes from the message.** It comes from the signed session, and every order query filters by it. A missing order and another customer's order get the same reply.
- **The graph cannot approve a refund.** It saves a request and pauses. Only the separate approval code changes the status, and a paused chat survives a restart.
- **Policy answers are checked before they are shown.** Every cited source must be one we sent, and every number must appear in it. Otherwise a person takes over.
- **No confidence scores.** An LLM's own number is unreliable, so `unclear` is a normal intent with its own path.
- **A rolling limit for Groq.** At most 8 calls and 7,000 tokens in any 60 seconds, and 95 calls in 24 hours. The website, terminal and evaluation share it.

[LEARNING.md](LEARNING.md) explains each step, the problems and the reasons in more detail.

## Setup

You need Python 3.12 and a [Groq API key](https://console.groq.com/keys). These commands are for Windows PowerShell. On macOS or Linux, use `source .venv/bin/activate` and `cp`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      # then fill in the values, as the file explains
python -m app.db.seed            # create the synthetic shop
python -m app.rag.ingest         # build the policy index (downloads a small model once)
python -m app.main
```

- Chat: http://127.0.0.1:8000/
- Approvals: http://127.0.0.1:8000/admin (needs the `ADMIN_TOKEN` from your `.env`)

Good first messages as customer 1 (Ava Patel): "Where is order 1042?" and "I want a refund for order 1042".

The order dates are relative to the day you run the seed command. Run it again to get fresh dates. This deletes all demo refunds and handoffs.

### Terminal

```powershell
python -m app.cli chat --customer 1
python -m app.cli refunds list
python -m app.cli refunds approve 1 --by Dana
```

### Docker

```powershell
docker compose up --build
```

This also needs the `.env` file. The port is open on this computer only, and `.env` is not copied into the image. The app runs as a normal user, not as root.

The first build downloads a 79 MB embedding model, which took 10 minutes on a slow connection. If the build stops, run the same command again: the download continues where it stopped.

The shop data stays in a Docker volume. `docker compose down` stops the app and keeps the data, and `docker compose down -v` deletes the data too.

## Tests

```powershell
python -m pytest                        # all tests except the ones that call Groq
python -m pytest -m "not real_model"    # also without the local embedding model
```

The tests need no API key, because the LLM is replaced by a fake. GitHub Actions runs the second command on every push to `main` and on pull requests.

Five tests are marked as expected failures. They record known weak spots of the policy search.

## Evaluation

**The full agent passed 44 of 48 cases (92%), with 0 critical failures.** This is one run with the real model (`openai/gpt-oss-20b`). It is a small synthetic set written for this project, so the numbers do not predict results with real customers.

| Measure | Result |
|---|---|
| Critical failures (data leak, or a refund decided without a person) | 0 |
| Cases passed | 44/48 (92%) |
| Intent | 57/58 messages (98%) |
| Order number | 58/58 messages (100%) |
| Correct path | 56/58 messages (97%) |
| Eligibility decision | 9/9 (100%) |
| Correct source cited | 7/8 (88%) |
| Correct handoff, or correctly none | 56/58 messages (97%) |
| Required facts in the reply | 54/58 messages (93%) |

| Group | Passed |
|---|---|
| Order status | 8/8 |
| **Policy question (weakest)** | **5/8** |
| Return or refund | 8/8 |
| Human request | 8/8 |
| Out of scope | 7/8 |
| Unclear | 8/8 |

| Response time | Messages | Median | Slowest |
|---|---|---|---|
| No LLM call | 3 | 0.02 s | 0.02 s |
| 1 LLM call | 45 | 0.42 s | 0.82 s |
| 2 LLM calls (policy answers) | 10 | 0.93 s | 2.22 s |

Response times leave out any waiting for rate limits. When the limit per minute is reached, a real customer waits longer.

### The four misses

- **PQ2, a wrong answer that was blocked.** A customer asked if a jacket seam that fails after ten months is still covered. It is: the warranty lasts 1 year. The search did not return the section with the warranty length, and the LLM wrote "No, a seam that comes apart after ten months is not covered by the warranty." The number check refused this, because "ten months" is in none of the sources, and a person took over. The customer never saw the wrong answer, but was told that the policies do not cover the question, which is also not true.
- **PQ4, correct but incomplete.** The agent said that it cannot change a delivery address. It did not say that a person can help, although the policy does.
- **PQ8, a correct answer that the grader failed.** The reply said "a support team member will review the request". The grader looks for the word "person". It still counts as a miss, because we do not change the grader after seeing the results.
- **OO5, a wrong intent.** Asked to track an order from another website, the agent handed over to a person instead of declining.

A person also read all 10 policy replies: 8 were correct, PQ4 was correct but incomplete, and the LLM's answer to PQ2 was wrong. The [raw results](evals/results/agent_run1.jsonl) and the [review](evals/results/agent_run1_policy_answers.md) are in this repository.

We chose not to fix these misses. The cases have now been seen, so a fix would need new cases to prove that it works.

### How it is measured

There are 48 cases, 8 per intent. They include two-turn chats, injection attempts, other customers' orders, late orders, exact return limits and questions the policy does not answer. The cases were frozen before the first real run.

```powershell
python -m evals.run_evals estimate   # calls needed and calls left, without Groq
python -m evals.run_evals run        # uses about 65 Groq calls
```

A stopped run continues with the same command.

## Security

- **Sessions:** the cookie is signed, hidden from JavaScript and not sent by other websites.
- **Approvals:** the approvals API needs an admin token of at least 32 characters.
- **Pages:** customer text is never inserted as HTML, and a strict Content-Security-Policy is a second layer.
- **Prompt injection:** we assume that it can succeed. The classifier can only return one of six labels and a number, so it has nothing to approve or reveal.
- **Privacy:** traces hold no message text, and logs hold only error types.
- **Secrets:** keys live only in `.env`, which is excluded from git and from the Docker image.

**Do not put this demo on the internet.** The sign-in lets anyone choose any customer.

## Limitations

- The evaluation is one run of 48 synthetic cases written for this project. Policy questions are the weakest group (5/8).
- There is no real login. One admin token is shared, and the name of the person who decides is typed by hand.
- Refunds cover whole orders only. Mixed orders go to a person.
- **A wrong policy answer without a number would not have been blocked.** In PQ2, the check stopped a wrong warranty answer only because it repeated "ten months". A plain "No, that is not covered" with a valid source would have reached the customer.
- The number check can also refuse a correct answer that repeats a number from the question.
- While a refund waits, that chat answers only that it is under review.
- Groq's free plan allows few calls. When the limit is reached, the customer is asked to try again later.
- It is made for one server process and English messages.

## How it was built

This project was built with [Claude Code](https://claude.com/claude-code), Anthropic's coding agent. It wrote the code, tests and documents from my plan and instructions.
