
from services.database import query_df


def get_cities():
    """Return available cities."""

    df = query_df("""
        SELECT DISTINCT CITY
        FROM marts.mart_daily_city_revenue
        WHERE CITY IS NOT NULL
        ORDER BY CITY
    """)

    return df["CITY"].tolist()


def get_date_range():
    """Return minimum and maximum available dates."""

    df = query_df("""
        SELECT
            MIN(ORDER_DATE) AS min_date,
            MAX(ORDER_DATE) AS max_date
        FROM marts.mart_daily_city_revenue
    """)

    return (
        df.iloc[0]["min_date"].date(),
        df.iloc[0]["max_date"].date()
    )


def build_filters(
    cities=None,
    start_date=None,
    end_date=None
):
    """Build parameterized analytical filters."""

    conditions = []
    params = []

    if cities:
        placeholders = ", ".join(
            ["?"] * len(cities)
        )

        conditions.append(
            f"CITY IN ({placeholders})"
        )

        params.extend(cities)

    if start_date is not None:
        conditions.append("ORDER_DATE >= ?")
        params.append(start_date)

    if end_date is not None:
        conditions.append("ORDER_DATE <= ?")
        params.append(end_date)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    return where_clause, params


def get_executive_kpis(
    cities=None,
    start_date=None,
    end_date=None
):
    where, params = build_filters(
        cities, start_date, end_date
    )

    return query_df(f"""
        SELECT
            COALESCE(SUM(GMV), 0) AS total_gmv,

            COALESCE(SUM(ORDERS), 0)
                AS total_orders,

            COALESCE(SUM(DELIVERED_ORDERS), 0)
                AS delivered_orders,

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
        {where}
    """, params)


def get_monthly_revenue(
    cities=None,
    start_date=None,
    end_date=None
):
    where, params = build_filters(
        cities, start_date, end_date
    )

    return query_df(f"""
        SELECT
            CAST(
                DATE_TRUNC('month', ORDER_DATE)
                AS DATE
            ) AS revenue_month,

            SUM(GMV) AS revenue,
            SUM(ORDERS) AS orders,
            SUM(DELIVERED_ORDERS)
                AS delivered_orders

        FROM marts.mart_daily_city_revenue
        {where}

        GROUP BY 1
        ORDER BY 1
    """, params)


def get_city_performance(
    cities=None,
    start_date=None,
    end_date=None
):
    where, params = build_filters(
        cities, start_date, end_date
    )

    return query_df(f"""
        SELECT
            CITY,
            SUM(GMV) AS revenue,
            SUM(ORDERS) AS orders,

            SUM(DELIVERED_ORDERS)
                AS delivered_orders,

            ROUND(
                SUM(GMV) /
                NULLIF(SUM(DELIVERED_ORDERS), 0),
                2
            ) AS average_order_value

        FROM marts.mart_daily_city_revenue
        {where}

        GROUP BY CITY
        ORDER BY revenue DESC, CITY
        LIMIT 10
    """, params)

# below this functions shows all cities_performances data: to show in business analytics chart: 
def get_all_city_performance(
    cities=None,
    start_date=None,
    end_date=None
):
    where_clause, params = build_filters(
        cities,
        start_date,
        end_date
    )

    sql = f"""
        SELECT
            CITY,
            SUM(GMV) AS revenue,
            SUM(ORDERS) AS orders,
            SUM(DELIVERED_ORDERS) AS delivered_orders,
            ROUND(
                SUM(GMV) /
                NULLIF(SUM(DELIVERED_ORDERS), 0),
                2
            ) AS average_order_value
        FROM marts.mart_daily_city_revenue
        {where_clause}
        GROUP BY CITY
        ORDER BY revenue DESC
    """

    return query_df(sql, params)


def get_revenue_growth(cities=None):

    where_clause, params = build_filters(cities)

    sql = f"""
        WITH monthly AS (
            SELECT
                CAST(
                    DATE_TRUNC('month', ORDER_DATE)
                    AS DATE
                ) AS revenue_month,
                SUM(GMV) AS revenue
            FROM marts.mart_daily_city_revenue
            {where_clause}
            GROUP BY 1
        )

        SELECT
            current_month.revenue_month,
            current_month.revenue,

            previous_month.revenue
                AS previous_month_revenue,

            previous_year.revenue
                AS previous_year_revenue,

            ROUND(
                100.0 * (
                    current_month.revenue -
                    previous_month.revenue
                ) /
                NULLIF(previous_month.revenue, 0),
                2
            ) AS revenue_growth_mom,

            ROUND(
                100.0 * (
                    current_month.revenue -
                    previous_year.revenue
                ) /
                NULLIF(previous_year.revenue, 0),
                2
            ) AS revenue_growth_yoy

        FROM monthly AS current_month

        LEFT JOIN monthly AS previous_month
            ON previous_month.revenue_month =
                current_month.revenue_month
                - INTERVAL '1 month'

        LEFT JOIN monthly AS previous_year
            ON previous_year.revenue_month =
                current_month.revenue_month
                - INTERVAL '1 year'

        ORDER BY current_month.revenue_month
    """

    return query_df(sql, params)
