import sqlite3
from pathlib import Path
from typing import Any


DATABASE_PATH = Path(__file__).resolve().with_name("Assets") / "transactions.db"


def _connect() -> sqlite3.Connection:
    if not DATABASE_PATH.exists():
        raise RuntimeError(f"Transaction database not found: {DATABASE_PATH}")
    return sqlite3.connect(DATABASE_PATH)


def _validate_period(period: str) -> str:
    if period not in {"month", "year", "all"}:
        raise ValueError("period must be one of: month, year, all")
    return period


def _period_expression(period: str) -> str:
    if period == "month":
        return "substr(date, 1, 7)"
    if period == "year":
        return "substr(date, 1, 4)"
    return "'all'"


def spend_by_category(
    persona_id: str,
    category: str | None = None,
    period: str = "all",
) -> dict[str, Any]:
    """Summarize spending for a persona, with optional category and time grouping."""
    _validate_period(period)
    period_expression = _period_expression(period)
    parameters: list[Any] = [persona_id]
    category_filter = ""
    if category:
        category_filter = " AND category = ?"
        parameters.append(category)

    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT {period_expression} AS period, category,
                   ROUND(SUM(ABS(amount)), 2) AS total
            FROM transactions
            WHERE persona_id = ? AND amount < 0{category_filter}
            GROUP BY {period_expression}, category
            ORDER BY period, category
            """,
            parameters,
        ).fetchall()

    return {
        "persona_id": persona_id,
        "category": category,
        "period": period,
        "totals": [
            {"period": row[0], "category": row[1], "total": row[2]}
            for row in rows
        ],
    }


def top_merchants(
    persona_id: str,
    limit: int = 10,
    period: str = "all",
) -> dict[str, Any]:
    """List the persona's highest-spending merchants and transaction counts."""
    _validate_period(period)
    if limit < 1:
        raise ValueError("limit must be at least 1")

    period_expression = _period_expression(period)
    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT {period_expression} AS period, merchant,
                   COUNT(*) AS transaction_count,
                   ROUND(SUM(ABS(amount)), 2) AS total
            FROM transactions
            WHERE persona_id = ? AND amount < 0
            GROUP BY {period_expression}, merchant
            ORDER BY total DESC
            LIMIT ?
            """,
            (persona_id, limit),
        ).fetchall()

    return {
        "persona_id": persona_id,
        "period": period,
        "merchants": [
            {
                "period": row[0],
                "merchant": row[1],
                "transaction_count": row[2],
                "total": row[3],
            }
            for row in rows
        ],
    }


def detect_recurring(
    persona_id: str,
    merchant: str | None = None,
    minimum_occurrences: int = 2,
) -> dict[str, Any]:
    """Detect repeated merchant and description pairs for a persona."""
    if minimum_occurrences < 2:
        raise ValueError("minimum_occurrences must be at least 2")

    merchant_filter = ""
    parameters: list[Any] = [persona_id]
    if merchant:
        merchant_filter = " AND merchant = ?"
        parameters.append(merchant)

    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT merchant, description,
                   COUNT(*) AS occurrences,
                   COUNT(DISTINCT substr(date, 1, 7)) AS distinct_months,
                   ROUND(AVG(ABS(amount)), 2) AS average_amount
            FROM transactions
            WHERE persona_id = ?{merchant_filter}
            GROUP BY merchant, description
            HAVING COUNT(*) >= ?
            ORDER BY occurrences DESC, merchant, description
            """,
            (*parameters, minimum_occurrences),
        ).fetchall()

    return {
        "persona_id": persona_id,
        "minimum_occurrences": minimum_occurrences,
        "recurring": [
            {
                "merchant": row[0],
                "description": row[1],
                "occurrences": row[2],
                "distinct_months": row[3],
                "average_amount": row[4],
            }
            for row in rows
        ],
    }


def get_income_summary(
    persona_id: str,
    category: str = "Income",
    period: str = "all",
) -> dict[str, Any]:
    """Summarize positive income transactions by category and time period."""
    _validate_period(period)
    period_expression = _period_expression(period)

    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT {period_expression} AS period, merchant,
                   ROUND(SUM(amount), 2) AS total
            FROM transactions
            WHERE persona_id = ? AND amount > 0
            GROUP BY {period_expression}, merchant
            ORDER BY period, merchant
            """,
            (persona_id,),
        ).fetchall()

    return {
        "persona_id": persona_id,
        "category": category,
        "period": period,
        "income_sources": [
            {"period": row[0], "source": row[1], "total": row[2]}
            for row in rows
        ],
    }