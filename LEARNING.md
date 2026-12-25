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
