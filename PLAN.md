# Agentic E-commerce Support: Build Plan

A LangGraph customer-support agent that routes requests, calls order and policy tools, grounds answers in a knowledge base, and hands off to a human when it should.

**Stack:** Python, LangGraph, Groq, ChromaDB, FastAPI, SQLite, Langfuse
**Status:** Not started. All data is synthetic, and the README must say so.

## 1. Scope

**Version 1 handles:**

| Intent | Example | Path |
|---|---|---|
| order_status | "Where is order 1042?" | order tool |
| policy_question | "How long do I have to return shoes?" | knowledge base search |
| return_refund | "I want a refund for order 1042" | order tool + policy search + human approval |
| human_request | "Let me talk to a person" | handoff |
| out_of_scope | "Write me a poem" | polite decline |
| unclear | "It doesn't work" | ask one clarifying question, then handoff if still unclear |

"Please cancel order 1056" is a policy_question: the shipping policy explains cancelling, and version 1 cannot cancel orders.

**Not in version 1:** real payments, real store integration, voice, multiple languages, multiple agents, login system.

## 2. Architecture

```
user message
    |
 classify_intent
    |-- order_status ----> order_tools ----------------------|
    |-- policy_question -> retrieve_policy ------------------|
    |-- return_refund ---> order_tools -> retrieve_policy    |
    |                        -> check_eligibility            |
    |                        -> human_approval (pause) ------|
    |-- human_request ---> create_handoff ------------------>|
    |-- out_of_scope ----------------------------------------|
    |-- unclear (1st time) -> ask_clarification -> wait for the next message
    |-- unclear (2nd time) -> create_handoff --------------->|
                                                             v
                                                      write_answer -> END
```

Any tool failure, weak retrieval result or classifier error goes to `create_handoff`.

An `unclear` intent does not go straight to handoff: the agent asks one clarifying question, and hands off only if the next message is still unclear. We use an `unclear` label instead of a confidence score, because an LLM's own confidence number is unreliable.

**State:** messages, customer_id, intent, order_id, clarification_asked, order, retrieved_docs, eligibility, needs_human, handoff_reason

### Design rules

1. **Code decides refund eligibility, not the LLM.** The return window and item rules are plain Python. The LLM only explains the result.
2. **customer_id comes from the API session, never from the LLM or the message.** Every order query filters by it, so a user cannot read another customer's order.
3. **No refund is recorded without human approval.** Use LangGraph's interrupt with a SQLite checkpointer, so a paused conversation survives a restart.
4. **Policy answers cite their source document.** If nothing relevant is found, say so and hand off.
5. **Limit tool calls per turn** so the agent cannot loop.

## 3. Folder structure

```
agentic-ecommerce-support/
  app/
    main.py          FastAPI routes
    config.py        settings from .env
    graph/           state.py, nodes.py, build.py
    llm/             client.py, intent.py
    tools/           orders.py, policies.py, handoff.py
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
- [ ] State and conditional routing, including one clarifying question for `unclear`
- [ ] order_status, policy_question and out_of_scope paths first
- [ ] **Done when:** those three work from the terminal

### Phase 4: Refund flow and human handoff
- [ ] return_refund path with eligibility check
- [ ] Interrupt for approval, SQLite checkpointer, resume after approve or reject
- [ ] Handoff record containing the reason and a conversation summary
- [ ] **Done when:** a refund pauses, survives an app restart, and resumes correctly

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
