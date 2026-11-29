import csv
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "Assets" / "transactions.csv"
DATABASE_PATH = ROOT / "Assets" / "transactions.db"
FIELDS = (
    "transaction_id",
    "persona_id",
    "persona_name",
    "date",
    "merchant",
    "category",
    "description",
    "amount",
    "payment_method",
)


def main() -> None:
    with CSV_PATH.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or any(field not in reader.fieldnames for field in FIELDS):
            raise ValueError(f"{CSV_PATH} must contain these columns: {', '.join(FIELDS)}")

        rows = []
        for line_number, row in enumerate(reader, start=2):
            if any(row.get(field) in (None, "") for field in FIELDS):
                raise ValueError(f"Missing transaction data on CSV line {line_number}")
            try:
                amount = float(row["amount"])
            except ValueError as error:
                raise ValueError(f"Invalid amount on CSV line {line_number}") from error
            rows.append(
                (
                    row["transaction_id"],
                    row["persona_id"],
                    row["persona_name"],
                    row["date"],
                    row["merchant"],
                    row["category"],
                    row["description"],
                    amount,
                    row["payment_method"],
                )
            )

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                persona_id TEXT NOT NULL,
                persona_name TEXT NOT NULL,
                date TEXT NOT NULL,
                merchant TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                amount REAL NOT NULL,
                payment_method TEXT NOT NULL
            )
            """
        )
        connection.execute("DELETE FROM transactions")
        connection.executemany(
            """
            INSERT INTO transactions (
                transaction_id, persona_id, persona_name, date, merchant,
                category, description, amount, payment_method
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    print(f"Imported {len(rows)} transactions into {DATABASE_PATH}")


if __name__ == "__main__":
    main()
