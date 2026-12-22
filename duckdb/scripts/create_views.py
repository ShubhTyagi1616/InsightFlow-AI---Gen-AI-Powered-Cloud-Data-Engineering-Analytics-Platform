
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "insightflow.duckdb"

VIEWS = {

    "marts.vw_executive_kpis": """
        SELECT
            SUM(GMV) AS total_gmv,
            SUM(ORDERS) AS total_orders,
            SUM(DELIVERED_ORDERS) AS delivered_orders,

            ROUND(
                SUM(GMV) /
                NULLIF(SUM(DELIVERED_ORDERS), 0),
                2
            ) AS average_order_value,

            ROUND(
                100.0 * SUM(DELIVERED_ORDERS) /
                NULLIF(SUM(ORDERS), 0),
                2
            ) AS delivery_success_rate,

            ROUND(
                100.0 * SUM(CANCEL_RATE * ORDERS) /
                NULLIF(SUM(ORDERS), 0),
                2
            ) AS cancellation_rate

        FROM marts.mart_daily_city_revenue
    """,

    "marts.vw_monthly_revenue": """
        WITH monthly AS (
            SELECT
                CAST(
                    DATE_TRUNC('month', ORDER_DATE)
                    AS DATE
                ) AS revenue_month,

                SUM(GMV) AS revenue,
                SUM(ORDERS) AS orders,
                SUM(DELIVERED_ORDERS) AS delivered_orders

            FROM marts.mart_daily_city_revenue
            GROUP BY 1
        )

        SELECT
            curr.revenue_month,
            curr.revenue,
            curr.orders,
            curr.delivered_orders,

            ROUND(
                100.0 * (curr.revenue - prev.revenue) /
                NULLIF(prev.revenue, 0),
                2
            ) AS revenue_growth_mom,

            ROUND(
                100.0 * (curr.revenue - last_year.revenue) /
                NULLIF(last_year.revenue, 0),
                2
            ) AS revenue_growth_yoy

        FROM monthly curr

        LEFT JOIN monthly prev
            ON prev.revenue_month =
               curr.revenue_month - INTERVAL '1 month'

        LEFT JOIN monthly last_year
            ON last_year.revenue_month =
               curr.revenue_month - INTERVAL '1 year'
    """,

    "marts.vw_city_performance": """
        SELECT
            CITY,
            SUM(GMV) AS revenue,
            SUM(ORDERS) AS orders,
            SUM(DELIVERED_ORDERS) AS delivered_orders,

            ROUND(
                SUM(GMV) /
                NULLIF(SUM(DELIVERED_ORDERS), 0),
                2
            ) AS average_order_value,

            ROUND(
                100.0 * SUM(DELIVERED_ORDERS) /
                NULLIF(SUM(ORDERS), 0),
                2
            ) AS delivery_success_rate

        FROM marts.mart_daily_city_revenue
        GROUP BY CITY
    """,

    "marts.vw_sentiment_summary": """
        SELECT
            SENTIMENT_LABEL,
            SUM(REVIEWS) AS total_reviews,
            SUM(FLAGGED_ISSUES) AS flagged_issues,

            ROUND(
                100.0 * SUM(REVIEWS) /
                NULLIF(SUM(SUM(REVIEWS)) OVER (), 0),
                2
            ) AS sentiment_percentage

        FROM marts.mart_review_insights
        GROUP BY SENTIMENT_LABEL
    """
}

print("=" * 65)
print("InsightFlow AI - Analytical Views")
print("=" * 65)

with duckdb.connect(str(DB_PATH)) as conn:
    conn.execute("BEGIN TRANSACTION")

    try:
        for view_name, query in VIEWS.items():

            conn.execute(
                f"CREATE OR REPLACE VIEW {view_name} AS {query}"
            )

            conn.execute(
                f"SELECT * FROM {view_name} LIMIT 1"
            ).fetchall()

            print(f"[SUCCESS] {view_name}")

        conn.execute("COMMIT")

    except Exception:
        conn.execute("ROLLBACK")
        raise

print("=" * 65)
print("All analytical views created successfully.")
