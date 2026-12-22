
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parents[1]
DB_PATH = BASE_DIR / "insightflow.duckdb"

QUERIES = {
    "1. MONTHLY REVENUE AND GROWTH": """
        SELECT *
        FROM marts.vw_monthly_revenue
        ORDER BY revenue_month
    """,

    "2. TOP 10 CITIES BY REVENUE": """
        SELECT
            CITY,
            revenue,
            orders,
            delivered_orders,
            average_order_value
        FROM marts.vw_city_performance
        ORDER BY revenue DESC, CITY
        LIMIT 10
    """,

    "3. RESTAURANT PERFORMANCE": """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT RESTAURANT_ID)
                AS total_restaurants,
            SUM(ORDERS) AS total_orders,
            SUM(REVENUE) AS total_revenue
        FROM marts.mart_restaurant_performance
    """,

    "4. DELIVERY SLA": """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT CITY) AS total_cities,
            SUM(DELIVERED_ORDERS)
                AS delivered_orders,
            ROUND(MIN(P50), 2) AS min_p50,
            ROUND(MAX(P50), 2) AS max_p50,
            ROUND(MIN(P90), 2) AS min_p90,
            ROUND(MAX(P90), 2) AS max_p90
        FROM marts.mart_delivery_sla
    """,

    "5. REVIEW SENTIMENT SUMMARY": """
        SELECT *
        FROM marts.vw_sentiment_summary
        ORDER BY SENTIMENT_LABEL
    """,

    "6. REVIEW DATA VALIDATION": """
        SELECT
            COUNT(*) AS total_rows,
            SUM(REVIEWS) AS total_reviews,
            SUM(FLAGGED_ISSUES) AS flagged_issues
        FROM marts.mart_review_insights
    """,

    "7. CUSTOMER SEGMENTATION": """
        SELECT
            AGE_SEGMENT,
            GENDER,
            CUSTOMER_COUNT
        FROM demo.customer_segmentation
        ORDER BY AGE_SEGMENT, GENDER
    """,

    "8. CUSTOMER SEGMENTATION PRIVACY": """
        SELECT
            COUNT(*) AS total_segments,
            SUM(CUSTOMER_COUNT) AS total_customers,
            MIN(CUSTOMER_COUNT) AS smallest_segment,
            COUNT(*) FILTER (
                WHERE CUSTOMER_COUNT < 10
                   OR CUSTOMER_COUNT IS NULL
            ) AS unsafe_segments
        FROM demo.customer_segmentation
    """
}

with duckdb.connect(str(DB_PATH), read_only=True) as conn:

    print("=" * 70)
    print("InsightFlow AI - DuckDB Reconciliation")
    print("=" * 70)

    for title, query in QUERIES.items():
        print("\n" + "=" * 70)
        print(title)
        print("=" * 70)

        conn.sql(query).show(max_rows=1000)

print("\nDuckDB validation completed successfully.")
