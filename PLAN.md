# Agentic E-commerce Support: Build Plan

A LangGraph customer-support agent that routes requests, calls order and policy tools, grounds answers in a knowledge base, and hands off to a human when it should.

**Stack:** Python, LangGraph, Groq, ChromaDB, FastAPI, SQLite, Langfuse
**Status:** Phases 1 to 4 are built. The full agent has been tested only with a fake LLM; it still needs a test with real Groq (see Phase 3). All data is synthetic, and the README must say so.

## 1. Scope

**Version 1 handles:**

| Intent | Example | Path |
|---|---|---|
| order_status | "Where is order 1042?" | order tool |
| policy_question | "How long do I have to return shoes?" | knowledge base search |
| return_refund | "I want a refund for order 1042" | order tool + eligibility rules + human approval |
| human_request | "Let me talk to a person" | handoff |
| out_of_scope | "Write me a poem" | polite decline |
| unclear | "It doesn't work" | ask one clarifying question, then handoff if still unclear |

"Please cancel order 1056" is a policy_question: the shipping policy explains cancelling, and version 1 cannot cancel orders.

**Not in version 1:** real payments, real store integration, voice, multiple languages, multiple agents, login system.

## 2. Architecture

```
user message -> SupportChat.send (checks the chat's owner; answers "under review" if a refund is waiting)
    |
 begin_turn (clears old order data) -> classify
    |-- order_status ----> order_status ---------------------------> END
    |-- policy_question -> retrieve_policy -> answer_policy -------> END
    |-- return_refund ---> check_refund -> save_refund_request
    |                        -> wait_for_approval (pause) ---------> END
    |-- out_of_scope ----> out_of_scope ---------------------------> END
    |-- unclear (1st time) -> ask_clarification -------------------> END
    |-- unclear (2nd time) or human_request -> create_handoff -----> END

app/approvals.py: decide_refund() records the decision, then resumes wait_for_approval
```

Any tool failure, weak retrieval result or classifier error goes to `create_handoff`.

An `unclear` intent does not go straight to handoff: the agent asks one clarifying question, and hands off only if the next message is still unclear. We use an `unclear` label instead of a confidence score, because an LLM's own confidence number is unreliable.

**State (saved):** messages, user_message, request_text, awaiting_order_for, clarification_asked, intent, order_id, order, retrieved_docs, eligibility, refund_ready, refund_request_id, handoff_reason, reply

**Context (trusted, never saved):** customer_id, thread_id, today, database path, classifier, policy search, policy answer

### Design rules

1. **Code decides refund eligibility, not the LLM.** The return window and item rules are plain Python, and so are the replies that explain the result.
2. **customer_id comes from the API session, never from the LLM or the message.** Every order query filters by it, so a user cannot read another customer's order.
3. **No refund is recorded without human approval.** Use LangGraph's interrupt with a SQLite checkpointer, so a paused conversation survives a restart.
4. **Policy answers cite their source document.** If nothing relevant is found, say so and hand off.
5. **Limit tool calls per turn** so the agent cannot loop.

## 3. Folder structure

```
agentic-ecommerce-support/
  app/
    main.py          FastAPI routes (Phase 5)
    cli.py           terminal chat and refund approval
    approvals.py     the only code that approves or rejects refunds
    config.py        settings from .env
    graph/           state.py, nodes.py, build.py, replies.py, service.py
    llm/             client.py, structured.py, intent.py, policy_answer.py
    tools/           orders.py, refunds.py, handoff.py, threads.py
    rules/           eligibility.py
    db/              schema.sql, seed.py
    rag/             ingest.py, retrieve.py
  data/policies/     returns.md, shipping.md, warranty.md, products.md
  evals/             cases.jsonl, run_evals.py, intent_classification.py
  tests/
  .env.example
  README.md
```

## 4. Phases

Finish and commit each phase before starting the next. Each one ends with something that works.

### Phase 1: Data and tools (no LLM)
- [x] Repo, virtual environment, `.env.example`, `.gitignore`
- [x] SQLite tables: customers, orders, order_items, refund_requests, handoffs
- [x] Seed about 10 customers and 40 orders, including edge cases: late, delivered, cancelled, outside return window
- [x] Order lookup and eligibility functions
- [x] **Done when:** tests pass, including "customer A cannot read customer B's order"

### Phase 2: Knowledge base
- [x] Write 4 short policy documents
- [x] Chunk by heading and store in ChromaDB with source metadata, using a local embedding model
- [x] Retrieval function with a relevance cutoff
- [ ] **Done when:** 10 sample questions return the right document, and an unrelated question returns nothing. Accepted with limitation: 9/10 top-1 source, 10/10 expected chunk in top 3, 5/5 unrelated returned nothing (small self-written check set).

### Phase 3: LangGraph agent
- [x] Pick a current Groq model with tool calling and structured output (check Groq's docs): `openai/gpt-oss-20b`
- [x] Settings, Groq client and intent classifier
- [x] State and conditional routing, including one clarifying question for `unclear`
- [x] order_status, policy_question and out_of_scope paths (tested with fakes)
- [x] Terminal chat: `python -m app.cli chat --customer 1`
- [ ] **Done when:** those three work from the terminal. **Still needs a real Groq test:**
  - [ ] each of the three paths from the terminal with the real classifier
  - [ ] policy answers: quality, and how often a correct answer is refused by the checks
  - [ ] real token counts of policy calls (the 900 limit is checked with an estimate only)
  - [ ] whether 250 reply tokens are enough for a policy answer with hidden reasoning

### Phase 4: Refund flow and human handoff
- [x] return_refund path with eligibility check
- [x] Interrupt for approval, SQLite checkpointer, resume after approve or reject
- [x] Handoff record containing the reason and a conversation summary
- [x] Each chat belongs to one customer
- [x] **Done when:** a refund pauses, survives an app restart, and resumes correctly. Checked in separate processes, with a fake classifier.

### Phase 5: API and tracing
- [ ] `POST /chat`, `GET /approvals`, `POST /approvals/{thread_id}`, `GET /health`
- [ ] Langfuse tracing on every run, tagged with intent and thread ID
- [ ] Timeouts, and handling for Groq rate limits
- [ ] **Done when:** one refund conversation is visible end to end in Langfuse

### Phase 6: Evaluation
- [ ] 48 test cases: 8 per intent, including prompt-injection attempts and other customers' order IDs
- [ ] Measure intent accuracy, correct tool used, correct source retrieved, correct handoff, latency
- [ ] Save results and fix the worst failure group
- [ ] **Done when:** the README shows real measured numbers and known limitations

### Phase 7: Publish
- [ ] Simple chat page with an approval panel
- [ ] Dockerfile, README with diagram, short demo recording
- [ ] Check that no API keys are in git history, then push
- [ ] Update the portfolio card: status, repo link, measured results only

## 5. Before starting

- [ ] Groq API key (put in `.env`, never in chat or git)
- [ ] Langfuse account and keys
- [ ] Python 3.11+ and Git installed
- [ ] Empty GitHub repo: `agentic-ecommerce-support`

## 6. First prompt for Claude Code

> Read PLAN.md. Build Phase 1 only. Do not start Phase 2. Follow the design rules in section 2. Write tests for the eligibility rules and for customer data isolation, run them, and show me the results. Then explain each file briefly so I can explain it in an interview.

For later phases, start a new session and change the phase number. This keeps context small and uses less of the limit.
