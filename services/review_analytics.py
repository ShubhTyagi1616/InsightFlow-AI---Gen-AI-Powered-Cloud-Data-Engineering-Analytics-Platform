
from services.database import query_df


# =========================================
# 1. NORMALIZED REVIEW DATA
# =========================================

BASE_QUERY = """
    SELECT
        COALESCE(
            NULLIF(TRIM(CITY), ''),
            'Unknown City'
        ) AS city,

        COALESCE(
            NULLIF(TRIM(TOPIC), ''),
            'Unknown Topic'
        ) AS topic,

        CASE
            WHEN LOWER(TRIM(SENTIMENT_LABEL))
                = 'positive' THEN 'Positive'

            WHEN LOWER(TRIM(SENTIMENT_LABEL))
                = 'neutral' THEN 'Neutral'

            WHEN LOWER(TRIM(SENTIMENT_LABEL))
                = 'negative' THEN 'Negative'

            ELSE 'Unknown'
        END AS sentiment,

        REVIEWS AS reviews,

        AVG_SENTIMENT_SCORE
            AS avg_sentiment_score,

        AVG_STAR_RATING
            AS avg_star_rating,

        FLAGGED_ISSUES
            AS flagged_issues

    FROM marts.mart_review_insights
"""


# =========================================
# 2. FILTER OPTIONS
# =========================================

def get_review_filter_options():

    data = query_df(
        f"""
        SELECT DISTINCT
            city,
            topic,
            sentiment
        FROM ({BASE_QUERY}) AS review_data
        """
    )

    return {
        "cities": sorted(
            data["city"].dropna().unique().tolist()
        ),

        "topics": sorted(
            data["topic"].dropna().unique().tolist()
        ),

        "sentiments": [
            label
            for label in [
                "Positive",
                "Neutral",
                "Negative",
                "Unknown"
            ]
            if label in data["sentiment"].values
        ]
    }


# =========================================
# 3. PARAMETERIZED FILTER BUILDER
# =========================================

def build_review_filters(
    cities=None,
    sentiments=None,
    topics=None
):

    conditions = []
    params = []

    filters = [
        ("city", cities),
        ("sentiment", sentiments),
        ("topic", topics)
    ]

    for column, values in filters:

        if values:

            placeholders = ", ".join(
                ["?"] * len(values)
            )

            conditions.append(
                f"{column} IN ({placeholders})"
            )

            params.extend(values)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions
        else ""
    )

    return where_clause, params


# =========================================
# 4. FILTERED REVIEW AGGREGATES
# =========================================

def get_review_data(
    cities=None,
    sentiments=None,
    topics=None
):

    where_clause, params = build_review_filters(
        cities,
        sentiments,
        topics
    )

    sql = f"""
        SELECT *
        FROM ({BASE_QUERY}) AS review_data
        {where_clause}
        ORDER BY reviews DESC
    """

    return query_df(sql, params)


# =========================================
# 5. EXECUTIVE REVIEW KPIs
# =========================================

def get_review_kpis(
    cities=None,
    sentiments=None,
    topics=None
):

    where_clause, params = build_review_filters(
        cities,
        sentiments,
        topics
    )

    sql = f"""
        WITH filtered AS (

            SELECT *
            FROM ({BASE_QUERY}) AS review_data
            {where_clause}

        )

        SELECT

            COALESCE(
                SUM(reviews), 0
            ) AS total_reviews,

            COALESCE(
                SUM(
                    CASE WHEN sentiment = 'Positive'
                    THEN reviews ELSE 0 END
                ), 0
            ) AS positive_reviews,

            COALESCE(
                SUM(
                    CASE WHEN sentiment = 'Neutral'
                    THEN reviews ELSE 0 END
                ), 0
            ) AS neutral_reviews,

            COALESCE(
                SUM(
                    CASE WHEN sentiment = 'Negative'
                    THEN reviews ELSE 0 END
                ), 0
            ) AS negative_reviews,

            ROUND(
                100.0 * SUM(
                    CASE WHEN sentiment = 'Positive'
                    THEN reviews ELSE 0 END
                ) / NULLIF(SUM(reviews), 0),
                2
            ) AS positive_rate,

            ROUND(
                100.0 * SUM(
                    CASE WHEN sentiment = 'Negative'
                    THEN reviews ELSE 0 END
                ) / NULLIF(SUM(reviews), 0),
                2
            ) AS negative_rate,

            ROUND(
                SUM(avg_star_rating * reviews)
                /
                NULLIF(
                    SUM(
                        CASE
                            WHEN avg_star_rating
                                IS NOT NULL
                            THEN reviews
                            ELSE 0
                        END
                    ),
                    0
                ),
                2
            ) AS weighted_star_rating,

            ROUND(
                SUM(avg_sentiment_score * reviews)
                /
                NULLIF(
                    SUM(
                        CASE
                            WHEN avg_sentiment_score
                                IS NOT NULL
                            THEN reviews
                            ELSE 0
                        END
                    ),
                    0
                ),
                4
            ) AS weighted_sentiment_score,

            COALESCE(
                SUM(flagged_issues), 0
            ) AS total_flagged_issues,

            ROUND(
                100.0 * SUM(flagged_issues)
                /
                NULLIF(SUM(reviews), 0),
                2
            ) AS flagged_issue_rate,

            COUNT(DISTINCT city)
                AS total_cities,

            COUNT(DISTINCT topic)
                AS total_topics

        FROM filtered
    """

    return query_df(sql, params)
