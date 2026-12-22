
from pathlib import Path

import duckdb
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]

DB_PATH = ROOT_DIR / "duckdb" / "insightflow.duckdb"


def get_connection():
    """Create a read-only DuckDB connection."""

    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"DuckDB database not found: {DB_PATH}"
        )

    return duckdb.connect(
        database=str(DB_PATH),
        read_only=True
    )


def query_df(
    sql: str,
    params=None
) -> pd.DataFrame:
    """Execute an analytical query and return a DataFrame."""

    with get_connection() as conn:
        return conn.execute(
            sql,
            params if params is not None else []
        ).fetchdf()


def check_connection() -> bool:
    """Verify that the analytical database is accessible."""

    with get_connection() as conn:
        result = conn.execute(
            "SELECT 1"
        ).fetchone()

    return result == (1,)
