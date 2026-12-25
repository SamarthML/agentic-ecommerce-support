-- Database schema for the e-commerce support agent.
-- All data stored here is synthetic.
--
-- Conventions:
--   * Money is stored as INTEGER cents (1999 = $19.99) to avoid float rounding errors.
--   * Dates are ISO-8601 TEXT ('2026-03-01' or '2026-03-01T10:00:00'), because SQLite has no date type.
--   * Booleans are INTEGER 0 or 1, because SQLite has no boolean type.
--   * Foreign keys only work if each connection runs PRAGMA foreign_keys = ON
--     (app/db/connection.py does this for us).
--   * IF NOT EXISTS makes this file safe to run more than once.


-- A shopper. customer_id in the API session points to a row here.
CREATE TABLE IF NOT EXISTS customers (
    id          INTEGER PRIMARY KEY,
    name        TEXT    NOT NULL,
    email       TEXT    NOT NULL UNIQUE,
    created_at  TEXT    NOT NULL
);


-- One purchase. Every order lookup must filter by customer_id (design rule 2).
CREATE TABLE IF NOT EXISTS orders (
    id                      INTEGER PRIMARY KEY,
    customer_id             INTEGER NOT NULL REFERENCES customers(id),
    status                  TEXT    NOT NULL
                            CHECK (status IN ('processing', 'shipped', 'delivered', 'cancelled')),
    order_date              TEXT    NOT NULL,
    expected_delivery_date  TEXT    NOT NULL,
    delivered_date          TEXT,   -- NULL until the order is delivered
    total_cents             INTEGER NOT NULL CHECK (total_cents >= 0)
);

-- Makes "all orders for customer X" fast.
CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);


-- The products inside an order. One order has many items.
CREATE TABLE IF NOT EXISTS order_items (
    id                INTEGER PRIMARY KEY,
    order_id          INTEGER NOT NULL REFERENCES orders(id),
    product_name      TEXT    NOT NULL,
    category          TEXT    NOT NULL,
    quantity          INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_cents  INTEGER NOT NULL CHECK (unit_price_cents >= 0),
    is_final_sale     INTEGER NOT NULL DEFAULT 0 CHECK (is_final_sale IN (0, 1))
);


-- A refund that waits for, or has received, a human decision (design rule 3).
-- No customer_id column: it is reachable through order_id -> orders.customer_id.
CREATE TABLE IF NOT EXISTS refund_requests (
    id            INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES orders(id),
    thread_id     TEXT    NOT NULL,   -- LangGraph conversation to resume after the decision
    reason        TEXT    NOT NULL,
    amount_cents  INTEGER NOT NULL CHECK (amount_cents >= 0),
    status        TEXT    NOT NULL DEFAULT 'pending'
                  CHECK (status IN ('pending', 'approved', 'rejected')),
    created_at    TEXT    NOT NULL,
    decided_at    TEXT,               -- NULL until a human decides
    decided_by    TEXT                -- NULL until a human decides
);

-- An order can have at most one refund that is pending or approved.
-- Rejected requests are left out of the index, so the customer can ask again.
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_refund_per_order
    ON refund_requests(order_id)
    WHERE status IN ('pending', 'approved');


-- A conversation passed to a human agent.
-- order_id is optional because a handoff may not involve an order.
CREATE TABLE IF NOT EXISTS handoffs (
    id           INTEGER PRIMARY KEY,
    thread_id    TEXT    NOT NULL,
    customer_id  INTEGER NOT NULL REFERENCES customers(id),
    order_id     INTEGER REFERENCES orders(id),
    reason       TEXT    NOT NULL,
    summary      TEXT    NOT NULL,
    status       TEXT    NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
    created_at   TEXT    NOT NULL
);


-- Which customer owns a conversation. Nobody else may read or continue it.
CREATE TABLE IF NOT EXISTS chat_threads (
    thread_id    TEXT    PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers(id),
    created_at   TEXT    NOT NULL
);
