
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "insightflow.duckdb"

TABLES = {
    "marts.mart_daily_city_revenue": {
        "file": "mart_daily_city_revenue.csv",
        "columns": {
            "ORDER_DATE": "DATE",
            "CITY": "VARCHAR",
            "ORDERS": "BIGINT",
            "DELIVERED_ORDERS": "BIGINT",
            "CANCEL_RATE": "DOUBLE",
            "GMV": "DECIMAL(18,4)",
            "AOV": "DECIMAL(18,4)"
        }
    },
    "marts.mart_restaurant_performance": {
        "file": "mart_restaurant_performance.csv",
        "columns": {
            "RESTAURANT_ID": "BIGINT",
            "RESTAURANT_NAME": "VARCHAR",
            "CITY": "VARCHAR",
            "CUISINE": "VARCHAR",
            "ORDERS": "BIGINT",
            "REVENUE": "DECIMAL(18,4)",
            "AVG_CUSTOMER_RATING": "DOUBLE",
            "AVG_DELIVERY_MIN": "DOUBLE"
        }
    },
    "marts.mart_delivery_sla": {
        "file": "mart_delivery_sla.csv",
        "columns": {
            "CITY": "VARCHAR",
            "ORDER_HOUR": "INTEGER",
            "DELIVERED_ORDERS": "BIGINT",
            "P50": "DOUBLE",
            "P90": "DOUBLE"
        }
    },
    "marts.mart_review_insights": {
        "file": "mart_review_insights.csv",
        "columns": {
            "CITY": "VARCHAR",
            "TOPIC": "VARCHAR",
            "SENTIMENT_LABEL": "VARCHAR",
            "REVIEWS": "BIGINT",
            "AVG_SENTIMENT_SCORE": "DOUBLE",
            "AVG_STAR_RATING": "DOUBLE",
            "FLAGGED_ISSUES": "BIGINT"
        }
    },
    "demo.customer_segmentation": {
        "file": "customer_segmentation.csv",
        "columns": {
            "AGE_SEGMENT": "VARCHAR",
            "GENDER": "VARCHAR",
            "CUSTOMER_COUNT": "BIGINT"
        }
    }
}

if not DB_PATH.is_file():
    raise FileNotFoundError(
        "Run init_duckdb.py before loading data."
    )

print("=" * 65)
print("InsightFlow AI - DuckDB Data Loading")
print("=" * 65)

with duckdb.connect(str(DB_PATH)) as conn:
    conn.execute("BEGIN TRANSACTION")

    try:
        for table, config in TABLES.items():

            csv_path = DATA_DIR / config["file"]

            if not csv_path.is_file():
                raise FileNotFoundError(csv_path)

            columns = ", ".join(
                f'CAST("{name}" AS {dtype}) AS "{name}"'
                for name, dtype in config["columns"].items()
            )

            conn.execute(
                f"""
                CREATE OR REPLACE TABLE {table} AS
                SELECT {columns}
                FROM read_csv(
                    ?,
                    header = true,
                    all_varchar = true
                )
                """,
                [str(csv_path)]
            )

            row_count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            if row_count == 0:
                raise ValueError(f"Empty table: {table}")

            print(f"[SUCCESS] {table}: {row_count:,} rows")

        conn.execute("COMMIT")

    except Exception:
        conn.execute("ROLLBACK")
        raise

print("=" * 65)
print("All five analytical tables loaded successfully.")
