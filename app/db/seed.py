"""Fill the database with synthetic customers, orders and order items.

All data is synthetic. Every date is calculated from one reference date,
so the same reference date always produces exactly the same data.

Run from the project root:
    python -m app.db.seed                    # reference date = today
    python -m app.db.seed --date 2026-06-01  # fixed reference date
"""

import argparse
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from app.db.connection import DEFAULT_DB_PATH, get_connection
from app.db.init_db import create_database


# ---------------------------------------------------------------------------
# Data shapes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeedCustomer:
    id: int
    name: str
    email: str
    created_at: date


@dataclass(frozen=True)
class SeedItem:
    product_name: str
    category: str
    quantity: int
    unit_price_cents: int
    is_final_sale: bool = False


@dataclass(frozen=True)
class SeedOrder:
    id: int
    customer_id: int
    status: str
    order_date: date
    expected_delivery_date: date
    delivered_date: date | None
    items: tuple[SeedItem, ...]

    @property
    def total_cents(self) -> int:
        """Order total, always calculated from the items so it cannot drift."""
        return sum(item.quantity * item.unit_price_cents for item in self.items)


@dataclass(frozen=True)
class SeedSummary:
    reference_date: date
    customers: int
    orders: int
    items: int


# ---------------------------------------------------------------------------
# Building the data (pure functions: no database, no clock)
# ---------------------------------------------------------------------------

CUSTOMER_NAMES: list[str] = [
    "Ava Patel",
    "Liam Chen",
    "Sofia Garcia",
    "Noah Okafor",
    "Mia Rossi",
    "Ethan Kim",
    "Zara Ahmed",
    "Lucas Novak",
    "Priya Nair",
    "Oliver Brown",  # customer 10: deliberately has no orders
]


def build_customers(reference_date: date) -> list[SeedCustomer]:
    """Return the 10 synthetic customers, all created long before any order."""
    customers: list[SeedCustomer] = []
    for index, name in enumerate(CUSTOMER_NAMES):
        customer_id = index + 1
        email = name.lower().replace(" ", ".") + "@example.com"
        created_at = reference_date - timedelta(days=365 + customer_id)
        customers.append(SeedCustomer(customer_id, name, email, created_at))
    return customers


def delivered_order(
    order_id: int,
    customer_id: int,
    reference_date: date,
    days_since_delivery: int,
    items: tuple[SeedItem, ...],
) -> SeedOrder:
    """Build an order delivered on time, days_since_delivery days before the reference date."""
    delivered = reference_date - timedelta(days=days_since_delivery)
    return SeedOrder(
        id=order_id,
        customer_id=customer_id,
        status="delivered",
        order_date=delivered - timedelta(days=4),
        expected_delivery_date=delivered,
        delivered_date=delivered,
        items=items,
    )


def build_scenario_orders(reference_date: date) -> list[SeedOrder]:
    """Return the 17 orders with fixed IDs that tests and demos rely on."""
    ref = reference_date
    return [
        # Happy-path refund, the example used in PLAN.md.
        delivered_order(1042, 1, ref, 10, (
            SeedItem("Trail Running Shoes", "shoes", 1, 8999),
        )),
        # Belongs to customer 2: customer 1 must never be able to read it.
        delivered_order(1043, 2, ref, 5, (
            SeedItem("Linen Shirt", "clothing", 1, 3499),
        )),
        # 30-day limit: one day before, exactly on, one day after.
        delivered_order(1044, 1, ref, 29, (
            SeedItem("Denim Jacket", "clothing", 1, 7499),
        )),
        delivered_order(1045, 3, ref, 30, (
            SeedItem("Wool Sweater", "clothing", 1, 5999),
        )),
        delivered_order(1046, 3, ref, 31, (
            SeedItem("Leather Boots", "shoes", 1, 12999),
        )),
        # 15-day electronics limit: one day before, exactly on, one day after.
        delivered_order(1047, 4, ref, 14, (
            SeedItem("Wireless Earbuds", "electronics", 1, 7999),
        )),
        delivered_order(1048, 4, ref, 15, (
            SeedItem("Bluetooth Speaker", "electronics", 1, 4999),
        )),
        delivered_order(1049, 5, ref, 16, (
            SeedItem("Smart Watch", "electronics", 1, 19999),
        )),
        # Inside the 30-day window, but final sale.
        delivered_order(1050, 5, ref, 5, (
            SeedItem("Clearance Summer Dress", "clothing", 1, 2499, is_final_sale=True),
        )),
        # Mixed category: clothing still returnable at day 20, electronics not.
        delivered_order(1051, 6, ref, 20, (
            SeedItem("USB-C Charger", "electronics", 1, 2999),
            SeedItem("Cotton Hoodie", "clothing", 1, 4499),
        )),
        # Multi-item order with quantities above 1.
        delivered_order(1052, 6, ref, 8, (
            SeedItem("Basic T-Shirt", "clothing", 3, 1499),
            SeedItem("Ceramic Mug Set", "home", 2, 2199),
            SeedItem("Canvas Sneakers", "shoes", 1, 5499),
        )),
        # Partly returnable: one normal item and one final-sale item.
        delivered_order(1053, 1, ref, 3, (
            SeedItem("Chino Trousers", "clothing", 1, 4999),
            SeedItem("Clearance Sunglasses", "accessories", 1, 1999, is_final_sale=True),
        )),
        # Late: shipped, expected 4 days ago, not delivered yet.
        SeedOrder(1054, 7, "shipped",
                  order_date=ref - timedelta(days=10),
                  expected_delivery_date=ref - timedelta(days=4),
                  delivered_date=None,
                  items=(SeedItem("Table Lamp", "home", 1, 3999),)),
        # Shipped and on time: expected in 2 days.
        SeedOrder(1055, 7, "shipped",
                  order_date=ref - timedelta(days=2),
                  expected_delivery_date=ref + timedelta(days=2),
                  delivered_date=None,
                  items=(SeedItem("Slip-on Loafers", "shoes", 1, 6999),)),
        # Processing: ordered yesterday, not shipped yet.
        SeedOrder(1056, 8, "processing",
                  order_date=ref - timedelta(days=1),
                  expected_delivery_date=ref + timedelta(days=5),
                  delivered_date=None,
                  items=(SeedItem("Mechanical Keyboard", "electronics", 1, 10999),)),
        # Cancelled: never delivered.
        SeedOrder(1057, 8, "cancelled",
                  order_date=ref - timedelta(days=6),
                  expected_delivery_date=ref - timedelta(days=1),
                  delivered_date=None,
                  items=(SeedItem("Rain Jacket", "clothing", 1, 8499),)),
        # Far outside any return window.
        delivered_order(1058, 9, ref, 90, (
            SeedItem("Throw Blanket", "home", 1, 3999),
        )),
    ]


FILLER_PRODUCTS: list[tuple[str, str, int]] = [
    ("Crew Socks", "clothing", 999),
    ("Running Shorts", "clothing", 2999),
    ("Desk Organizer", "home", 1999),
    ("Phone Case", "electronics", 1499),
    ("Canvas Tote Bag", "accessories", 1799),
    ("Hiking Sandals", "shoes", 5999),
    ("Scented Candle", "home", 1299),
]


def build_filler_orders(reference_date: date) -> list[SeedOrder]:
    """Return 23 ordinary delivered orders (IDs 2001-2023) made from a fixed pattern.

    All are delivered 45 days ago or earlier, so none lands on a 15- or 30-day boundary.
    """
    orders: list[SeedOrder] = []
    for index in range(23):
        name, category, price = FILLER_PRODUCTS[index % len(FILLER_PRODUCTS)]
        item = SeedItem(name, category, quantity=(index % 3) + 1, unit_price_cents=price)
        orders.append(delivered_order(
            order_id=2001 + index,
            customer_id=(index % 9) + 1,  # customers 1-9; customer 10 has no orders
            reference_date=reference_date,
            days_since_delivery=45 + index * 5,
            items=(item,),
        ))
    return orders


def build_orders(reference_date: date) -> list[SeedOrder]:
    """Return all 40 orders: 17 scenario orders followed by 23 filler orders."""
    return build_scenario_orders(reference_date) + build_filler_orders(reference_date)


# ---------------------------------------------------------------------------
# Writing to the database
# ---------------------------------------------------------------------------

# Children first: a parent row cannot be deleted while rows still point to it.
TABLES_IN_DELETE_ORDER: list[str] = [
    "chat_threads",
    "handoffs",
    "refund_requests",
    "order_items",
    "orders",
    "customers",
]


def delete_all_rows(connection: sqlite3.Connection) -> None:
    """Empty every table, children before parents."""
    for table in TABLES_IN_DELETE_ORDER:
        connection.execute(f"DELETE FROM {table}")  # table names are our own constants


def insert_customers(connection: sqlite3.Connection, customers: list[SeedCustomer]) -> None:
    """Insert the customers."""
    for customer in customers:
        connection.execute(
            "INSERT INTO customers (id, name, email, created_at) VALUES (?, ?, ?, ?)",
            (customer.id, customer.name, customer.email, customer.created_at.isoformat()),
        )


def insert_orders(connection: sqlite3.Connection, orders: list[SeedOrder]) -> int:
    """Insert the orders and their items. Return the number of items inserted."""
    item_count = 0
    for order in orders:
        delivered = order.delivered_date.isoformat() if order.delivered_date else None
        connection.execute(
            "INSERT INTO orders (id, customer_id, status, order_date, "
            "expected_delivery_date, delivered_date, total_cents) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                order.id,
                order.customer_id,
                order.status,
                order.order_date.isoformat(),
                order.expected_delivery_date.isoformat(),
                delivered,
                order.total_cents,
            ),
        )
        for item in order.items:
            connection.execute(
                "INSERT INTO order_items (order_id, product_name, category, quantity, "
                "unit_price_cents, is_final_sale) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    order.id,
                    item.product_name,
                    item.category,
                    item.quantity,
                    item.unit_price_cents,
                    1 if item.is_final_sale else 0,
                ),
            )
            item_count += 1
    return item_count


def seed_database(
    db_path: Path = DEFAULT_DB_PATH,
    reference_date: date | None = None,
) -> SeedSummary:
    """Replace all data with fresh seed data, in one transaction.

    If anything fails, the transaction is rolled back and the old data stays unchanged.
    """
    if reference_date is None:
        reference_date = date.today()

    customers = build_customers(reference_date)
    orders = build_orders(reference_date)

    # Must run outside the transaction: executescript() commits any open transaction.
    create_database(db_path)

    connection = get_connection(db_path)
    try:
        connection.execute("BEGIN")
        try:
            delete_all_rows(connection)
            insert_customers(connection, customers)
            item_count = insert_orders(connection, orders)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
    finally:
        connection.close()

    return SeedSummary(reference_date, len(customers), len(orders), item_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset the database with synthetic seed data.")
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=None,
        help="Reference date as YYYY-MM-DD (default: today)",
    )
    args = parser.parse_args()

    summary = seed_database(reference_date=args.date)
    print(f"Seeded database at {DEFAULT_DB_PATH}")
    print(f"Reference date: {summary.reference_date.isoformat()}")
    print(f"Customers: {summary.customers}")
    print(f"Orders: {summary.orders}")
    print(f"Order items: {summary.items}")


if __name__ == "__main__":
    main()
