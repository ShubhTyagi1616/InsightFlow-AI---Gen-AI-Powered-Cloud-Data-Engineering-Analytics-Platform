from pathlib import Path
import duckdb

# resolve paths independently of the working directory
BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "insightflow.duckdb"

# initialize  persistent duckdb database
with duckdb.connect(str(DB_PATH)) as conn:

    # create analytical schemas
    conn.execute("CREATE SCHEMA IF NOT EXISTS marts")
    conn.execute("CREATE SCHEMA IF NOT EXISTS demo")

    # verify database connection
    version = conn.execute("SELECT version()").fetchone()[0]

    print("=" * 55)
    print("InsightFlow AI - DuckDB Initialization")
    print("=" * 55)
    print(f"Database Path : {DB_PATH}")
    print(f"DuckDB Version: {version}")
    print("Connection    : SUCCESS")
    print("MARTS Schema  : READY")
    print("DEMO Schema   : READY")
    print("=" * 55)

print("Database initialization completed successfully.")