# Learning Log

## Phase 1, Step 1: Project setup and database schema

### What we built
- `.gitignore`, `.env.example`, `requirements.txt` (only `pytest` for now).
- `app/db/schema.sql`: five tables (`customers`, `orders`, `order_items`, `refund_requests`, `handoffs`).
- `app/db/connection.py`: `get_connection()`, the only place a SQLite connection is opened. It always turns foreign keys on.
- `app/db/init_db.py`: `create_database()` runs `schema.sql`. `list_tables()` lists the tables. Run it with `python -m app.db.init_db`.
- `tests/test_schema.py`: 10 tests, each on its own temporary database.

### Key concepts
- **Foreign key:** a column that must match a row in another table (`orders.customer_id` → `customers.id`).
- **SQLite gotcha:** foreign keys are OFF by default for each connection. `PRAGMA foreign_keys = ON` must run on every connection. We checked this: a plain `sqlite3.connect()` accepted an order for customer 999, who doesn't exist.
- **CHECK constraint:** the database enforces a rule itself, e.g. `status IN (...)` or `total_cents >= 0`.
- **Partial unique index:** uniqueness that applies only to rows matching a `WHERE`. `UNIQUE (order_id) WHERE status IN ('pending','approved')` allows only one active refund per order, but any number of rejected ones.
- **Money as integer cents:** floats can't represent 0.1 exactly. 1999 means $19.99.
- **Idempotent script:** `CREATE ... IF NOT EXISTS` lets the script run twice safely.
- **Normalization:** `refund_requests` has no `customer_id` because it's reachable through `order_id`. Storing it twice could let the two copies disagree.

### Design decisions
- Raw SQL in a `.sql` file instead of an ORM, so every query is visible and explainable.
- The duplicate-refund rule lives in the database, not only in Python. It holds even if a code path forgets to check, or if two requests arrive at the same moment (a race condition).
- One `get_connection()` function, so no part of the app can forget the foreign-key PRAGMA.
- `handoffs.order_id` can be NULL, because "let me talk to a person" may not involve an order. `customer_id` is required.
- `requirements.txt` grows phase by phase, so every library can be explained when it's added.

### Problems we hit
- A one-line `python -c` check broke because PowerShell parses nested quotes. The fix was to put the check in a small script file instead.

### Interview questions
1. **How do you stop a refund from being recorded twice for one order?**
   A partial unique index on `refund_requests(order_id)` covering only pending and approved rows. The database rejects a second active request, even under concurrency. Rejected requests are excluded, so the customer can try again.
2. **Why store money as integer cents?**
   Floats are binary approximations (`0.1 + 0.2 != 0.3`). Integers are exact, so sums and comparisons in the refund logic are always correct.
3. **What's a common SQLite foreign-key pitfall, and how did you handle it?**
   Foreign keys are off by default for each connection, so bad references are silently accepted. All connections go through `get_connection()`, which runs `PRAGMA foreign_keys = ON`, and a test checks the setting.

---

## Phase 1, Step 2: Seed data

### What we built
- `app/db/seed.py`: 10 synthetic customers (`@example.com` emails) and 40 orders (44 items). Customer 10 deliberately has no orders.
  - **17 scenario orders (1042–1058)** have fixed IDs: boundary dates, final sale, mixed category, multi-item, late, shipped, processing, cancelled, and another customer's order (1043).
  - **23 filler orders (2001–2023)** follow a fixed pattern. All were delivered 45 or more days ago, so none sits on a boundary.
- Run it with `python -m app.db.seed`, optionally adding `--date YYYY-MM-DD`. It prints the reference date and the counts.
- `tests/test_seed.py`: counts, totals, status vs. delivered_date, boundary days (checked at two reference dates), determinism, re-run, wipe of refunds and handoffs, and rollback on failure.

### Key concepts
- **Seeding:** filling the database with known starting data.
- **Relative dates:** every date is `reference_date ± timedelta(days=N)`. Order 1048 is always exactly 15 days after delivery, whatever day it is.
- **Determinism:** no `random` and no clock reads, except the one `date.today()` default. The same reference date always gives identical rows.
- **Transaction (atomicity):** `BEGIN` → delete → insert → `COMMIT`. On any error, `ROLLBACK`. Either everything changes or nothing does.
- **Delete order:** with foreign keys on, children must be deleted before parents (handoffs → refund_requests → order_items → orders → customers).
- **Boundary value testing:** test one day before, exactly on, and one day after a limit (29/30/31 and 14/15/16) to catch `<` vs `<=` mistakes.
- **Pure functions:** `build_customers()` and `build_orders()` only return data. They don't touch the database or the clock, which makes them easy to test and to swap in tests (`monkeypatch`).

### Design decisions
- **Order totals are calculated from items** (`SeedOrder.total_cents` property), never typed by hand, so they can't disagree. A test also checks this in the database with SQL.
- **Days since delivery** = `(reference_date - delivered_date).days`. The window counts from delivery, not from the order date.
- The 15/30-day policy is **not** coded in `seed.py`. The seed only places orders at those distances. The rule belongs in `rules/eligibility.py` (Step 4).
- Reset wipes `refund_requests` and `handoffs` too. That's acceptable for a demo database, and it's required because they point at orders.
- **Version 1 refunds whole orders only.** Orders 1051 (electronics past 15 days + clothing within 30) and 1053 (one final-sale item + one normal item) are only partly returnable, so they will go to a human. Not coded yet; it belongs in the eligibility step.

### Problems we hit
- `executescript()` (used by `create_database()`) commits any open transaction. So `create_database()` runs **before** `BEGIN`, never inside the transaction.
- We checked that the rollback test really guards something. With a deliberate bug (commit right after the deletes), a failed seed left 0 customers and 0 orders. With the real code, all 40 orders survive.

### Interview questions
1. **Why calculate seed dates from a reference date instead of hard-coding them?**
   Hard-coded dates go stale: a "15 days ago" order becomes 16 days old tomorrow, and the boundary tests break. A reference date keeps the gaps fixed and makes the data repeatable.
2. **How do you make a reset safe if it fails halfway?**
   Do the delete and all the inserts in one transaction. On an exception, roll back, so the old data is untouched. A test injects a bad order at the end and checks that every table is unchanged.
3. **Why test day 29, 30 and 31 instead of just "an order inside the window"?**
   Off-by-one bugs (`<` vs `<=`) only show up at the edge. Day 30 must be accepted and day 31 rejected. Only boundary cases prove that.

---

## Phase 1, Step 3: Order lookup

### What we built
- `app/tools/orders.py` (read-only):
  - `OrderItem` and `Order`: frozen dataclasses with real `date` and `bool` values. No email, name or `customer_id`.
  - `get_order(conn, customer_id, order_id, today=None) -> Order | None`.
  - `list_recent_orders(conn, customer_id, limit=5, today=None) -> list[Order]`: newest first, and `limit` must be an int from 1 to 20, otherwise it raises `ValueError`.
  - `is_late` = status is processing or shipped **and** `today > expected_delivery_date`. On the expected day itself, the order is not late.
- `tests/test_orders.py`: 29 tests covering isolation, SQL injection, multi-item, lateness, sorting, limits, frozen objects and read-only behavior.

### Key concepts
- **Authentication vs authorization:** authentication asks "who are you?" Authorization asks "may you see *this* object?" The bug where a user reads someone else's record by changing an ID is called **IDOR** (OWASP: Broken Object Level Authorization).
- **Filter in SQL, don't check afterwards:** `WHERE id = ? AND customer_id = ?` means another customer's row is never read. Checking ownership after fetching is easy to forget on a new code path.
- **Same answer for "missing" and "not yours":** both return `None`. Different answers would let an attacker find out which order IDs exist (*enumeration*).
- **Defense in depth:** the item query *also* filters by customer through a JOIN on orders, even though the order query already did.
- **Dependency injection:** the functions receive `conn` and `today` instead of creating them, so tests can pass a temporary database and a fixed date.
- **customer_id never comes from the LLM:** the LLM reads user text, and user text can say "I am customer 2". The API session supplies `customer_id`, and the tool the LLM sees will only have an `order_id` parameter. The LLM chooses *which* order, never *whose*.

### SQL injection: two examples (checked against the seeded database)
Unsafe code that pastes text into SQL:
`f"SELECT ... FROM orders WHERE id = {order_id} AND customer_id = {customer_id}"`, with customer 1 logged in.

1. `order_id = "1043 OR 1=1"` → `WHERE id = 1043 OR 1=1 AND customer_id = 1`.
   `AND` runs before `OR`, so this means `id = 1043 OR (1=1 AND customer_id = 1)`. It returns order 1043 (customer 2's) **plus** customer 1's own orders. **Measured: 7 rows, owners [1, 2].** That's a leak, but not of every order.
2. `order_id = "1043 OR 1=1 --"` → `WHERE id = 1043 OR 1=1 -- AND customer_id = 1`.
   `--` starts a SQL comment, so the customer filter disappears and `1=1` matches every row. **Measured: all 40 orders, from all 9 customers who have orders.**

**Why `?` placeholders stop both:** the SQL text and the values are sent to SQLite separately. The query's structure is fixed before the value arrives, so `"1043 OR 1=1 --"` is one text value compared with `id`. It matches nothing, and it's never run as SQL. **Measured: 0 rows for both.** Test: `test_sql_injection_in_order_id_returns_none`.

(The f-string in `orders.py` only inserts `ORDER_COLUMNS`, a constant we wrote ourselves, never user input.)

### Design decisions
- Return `None` instead of raising an exception for "not found", as specified. The agent will turn `None` into "I couldn't find that order" later.
- `items` is a tuple, so a frozen `Order` can't be changed even through its item list.
- Sorting is `ORDER BY order_date DESC, id DESC`. The `id` tie-break makes the order predictable when dates are equal.
- `limit` rejects `True`, `5.0`, `"5"` and `None`. `bool` is a subclass of `int` in Python, so it's rejected explicitly.
- Separate item queries (at most 21 for `limit=20`) instead of one JOIN query that would need regrouping. That's simpler to read, and fast enough for SQLite.

### Problems we hit
- My first SQL injection example was wrong: I forgot that `AND` binds tighter than `OR`. The corrected example uses `--`, and both were checked against the real data.
- **Break-it experiment:** with the customer filter removed from `get_order`, exactly 2 tests failed (`test_other_customers_order_returns_none` and `test_missing_and_other_customers_order_look_identical`). Customer 1 received order 1043 with `items=()`, because the item query still filtered by customer (defense in depth, visible in practice). After restoring the filter, all 60 tests passed.

### Interview questions
1. **How do you stop one customer from reading another customer's order?**
   Every query filters by `customer_id` in the SQL itself, and `customer_id` comes from the authenticated session, never from the LLM or the message. A missing order and another customer's order both return `None`, so IDs can't be enumerated. A test asks for order 1043 as customer 1 and expects `None`.
2. **Why do parameterized queries prevent SQL injection?**
   The query's structure is fixed before any value is supplied, and the value is sent separately, so it can only ever be data. `"1043 OR 1=1 --"` becomes a single string that matches no ID, instead of a comment that removes the customer filter.
3. **Why pass `today` as a parameter instead of calling `date.today()` inside the function?**
   It makes the function deterministic and testable. Tests can check the exact boundary (not late on the expected day, late the day after) without depending on the real date. Production code simply uses the default.

---

## Phase 1, Step 4: Refund eligibility rules

### What we built
- `app/rules/eligibility.py`, a pure module (no database, no clock, no LLM):
  - Constants `STANDARD_RETURN_DAYS = 30` and `ELECTRONICS_RETURN_DAYS = 15`. These are the only place the numbers appear.
  - Enums `Decision`, `ReasonCode` and `ItemReasonCode` (`StrEnum`).
  - Frozen dataclasses `ItemResult` and `EligibilityResult`.
  - `return_window_days(category)`: 15 for electronics, ignoring case and surrounding spaces; 30 for everything else.
  - `check_item(item, delivered_date, today)`: final sale → not returnable; otherwise `today <= delivered + window`.
  - `check_refund_eligibility(order, today)`: applies the rules in a fixed order.
- `tests/test_eligibility.py`: 43 tests covering all 17 seed scenario orders, item details, the last day, category normalization, bad data, unknown status, rule order, purity and the shared `today`.

### Decision flow (in order)
1. cancelled → `not_eligible / order_cancelled`
2. processing or shipped and `is_late` → `needs_human / delivery_late`
3. processing or shipped, not late → `not_eligible / not_delivered_yet`
4. any status other than delivered → `needs_human / unknown_status` (*fail closed*)
5. delivered with bad data: no date → `missing_delivery_date`; date after today → `delivery_date_in_future`; no items → `no_items`. All are `needs_human`.
6. check every item: all returnable → `eligible`, none → `not_eligible`, some → `needs_human` (whole orders only in version 1).

### Key concepts
- **Pure function:** the output depends only on the inputs, with no side effects. Tests build an `Order` by hand, with no database needed.
- **Enum (`StrEnum`):** a fixed set of names. A typo (`Decision.ELIGABLE`) fails immediately instead of silently never matching, and values are still plain strings for JSON and logs.
- **Reason codes are not customer text.** Code, logs and Phase 6 evaluation use the codes. The LLM will turn them into polite wording later.
- **Code decides, the LLM explains:** an LLM can be persuaded, is weak at date arithmetic, and isn't repeatable. `today <= last_return_date` is exact, testable and auditable.
- **Fail closed:** when the rules don't recognise a situation, the answer is "ask a human", never "eligible".
- **"Eligible" ≠ approved.** It only allows the request to go to human approval (design rule 3).

### Design decisions
- `today` has **no default** here, because a pure function must not read the clock. The caller passes the same `today` to `get_order` and `check_refund_eligibility`, since rule 2 trusts `order.is_late`.
- `last_return_date` is reported for window-checked items, both open and expired, so the agent can say *when* the window ended. It's `None` for final-sale items.
- The category is normalized (`strip().lower()`) inside `return_window_days`, so `" Electronics "` can't accidentally get 30 days.
- Bad data goes to a human instead of raising an exception: a broken record is a support case, not a crash.

### Problems we hit
- **Break-it experiment:** changing `<=` to `<` made exactly 4 tests fail: seed orders 1045 (day 30) and 1048 (day 15), and the two "last day included" unit tests. Orders on day 29, 31, 14 and 16 didn't change, which is why boundary tests need the exact last day. After restoring `<=`, all 103 tests passed.

### Interview questions
1. **Why doesn't the LLM decide refund eligibility?**
   It can be argued with, it makes date-arithmetic mistakes, and it can answer differently each time. A pure Python function gives the same, testable answer every time. The LLM only explains the reason code.
2. **What does "fail closed" mean in your rules?**
   Any unknown status or inconsistent data (delivered without a date, a delivery date in the future, no items) returns `needs_human`. The system never guesses "eligible" when it isn't sure.
3. **Why return reason codes instead of messages?**
   Codes are stable and machine-readable: tests assert on them, logs and evals can count them, and wording can change without touching the rules. The LLM writes the customer-facing sentence.

---

## Phase 1 summary: Data and tools (no LLM)

### What is built now
- **Data:** SQLite schema with 5 tables, foreign keys enforced on every connection, CHECK constraints, and a partial unique index so an order has at most one pending or approved refund. Deterministic seed data: 10 customers, 40 orders, 44 items, all dates relative to a reference date, with scenario orders 1042–1058.
- **Order lookup:** `get_order` and `list_recent_orders`, always filtered by `customer_id` in SQL with `?` placeholders. A missing order and another customer's order look identical (`None`).
- **Eligibility rules:** `check_refund_eligibility`, a pure function returning a decision, a reason code and per-item results.
- **Tests:** 103 passing (schema 10, seed 21, orders 29, eligibility 43).

### What is not built yet
- **LLM and agent** (Phase 3): no Groq model, no LangGraph, no intent classification. Nothing talks to a user yet.
- **Knowledge base** (Phase 2): no policy documents, no ChromaDB, no retrieval.
- **Human approval** (Phase 4): no interrupt, no checkpointer, and nothing writes to `refund_requests` or `handoffs` yet.
- **API and tracing** (Phase 5): no FastAPI routes, no sessions, no Langfuse.
- **Evaluation** (Phase 6): no measured results. There are no metrics to report yet.

### Data flow (as it will be used in Phase 3–4)
```
API session ──customer_id──┐
                           ▼
user message ─(LLM extracts order_id)─► get_order(conn, customer_id, order_id, today)
                                              │  SQL: WHERE id = ? AND customer_id = ?
                                              ▼
                                        Order | None ──None──► "couldn't find that order"
                                              │
                                              ▼
                              check_refund_eligibility(order, today)   ← same today
                                              │
                    ┌─────────────────────────┼─────────────────────────┐
                    ▼                         ▼                         ▼
                eligible                not_eligible               needs_human
          (to human approval,        (LLM explains the          (handoff, with
           Phase 4: no refund         reason code)               reason code)
           recorded without it)
```

### Main design decisions
1. **The database enforces the invariants:** foreign keys, CHECKs, and one active refund per order. They hold even if Python code has a bug.
2. **Authorization in SQL:** every query filters by `customer_id`, which comes from the session and never from the LLM.
3. **Determinism everywhere:** seed dates are relative to a reference date, and `today` is passed in. Tests never depend on the real date.
4. **Code decides, the LLM explains:** eligibility is a pure function with reason codes.
5. **Fail closed:** unclear cases go to a human; "eligible" only means "may go to approval".
6. **Break-it experiments:** removing the customer filter or changing `<=` to `<` made specific tests fail, which shows the tests guard the real risks.

### Phase 1 interview questions
1. **Walk me through how a refund request for order 1042 is checked today.**
   With `customer_id` from the session, `get_order` runs `WHERE id = ? AND customer_id = ?` and returns a frozen `Order` with its items and `is_late`. `check_refund_eligibility(order, today)` with the same `today` checks the status, then each item's window from the delivery date. 1042 is shoes delivered 10 days ago, within 30 days, so the result is `eligible / all_items_returnable`. That only allows it to go to human approval, which is built in Phase 4.
2. **How do you guarantee customer A can't read customer B's order, even if the LLM is tricked?**
   `customer_id` never comes from the LLM; the session supplies it. The SQL filters by it, and the item query filters again. Missing and foreign orders both return `None`. Tests ask for 1043 as customer 1, and a break-it run showed those tests fail when the filter is removed.
3. **How do you stop a refund being recorded twice?**
   A partial unique index on `refund_requests(order_id) WHERE status IN ('pending','approved')`. The database rejects a second active request even under concurrency, while rejected requests can be resubmitted.
4. **Why are your tests repeatable even though the rules depend on dates?**
   Seed dates are calculated from a reference date, and `today` is passed into `get_order` and `check_refund_eligibility`. Tests fix both to 2026-12-25, so day 30 is always day 30.
5. **What happens with an order where only some items are returnable, such as 1051?**
   Version 1 refunds whole orders only, so the result is `needs_human / some_items_returnable`, with per-item results showing the electronics item expired and the clothing item within its window. A person decides; the system doesn't guess a partial refund.
