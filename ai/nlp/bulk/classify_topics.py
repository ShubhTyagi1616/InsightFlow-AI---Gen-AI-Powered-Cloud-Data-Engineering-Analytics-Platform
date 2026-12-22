
import csv
import os
import re

from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

SOURCE_FILE = ROOT / "data" / "reviews.csv"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

SENTIMENT_FILE = OUTPUT_DIR / "sentiment_predictions.csv"

OUTPUT_FILE = OUTPUT_DIR / "enriched_reviews.csv"


# ============================================================
# TOPIC DICTIONARY
# ============================================================

TOPIC_KEYWORDS = {

    "Order Accuracy": [
        "wrong order", "missing item", "missing items",
        "incorrect order", "incomplete order",
        "wrong item", "wrong food", "not ordered",
        "order mismatch", "item missing",
        "galat order"
    ],

    "Hygiene": [
        "unhygienic", "hygiene", "dirty", "unclean",
        "hair in food", "insect", "cockroach",
        "food poisoning", "contaminated",
        "smelly", "ganda"
    ],

    "Packaging": [
        "packaging", "packing", "packed", "package",
        "leaking", "leakage", "spilled", "spill",
        "damaged box", "container", "sealed",
        "broken box"
    ],

    "Delivery": [
        "delivery", "delivered", "late", "delay",
        "delayed", "on time", "arrived", "arrival",
        "delivery boy", "delivery partner",
        "rider", "driver", "waiting",
        "fast delivery", "slow delivery",
        "delivery time", "jaldi"
    ],

    "Pricing": [
        "price", "pricing", "expensive", "cheap",
        "overpriced", "costly", "affordable",
        "value for money", "worth the money",
        "discount", "offer", "refund",
        "delivery charge", "extra charge",
        "paisa", "mehenga", "sasta"
    ],

    "Quantity": [
        "quantity", "portion", "portion size",
        "small portion", "large portion",
        "serving size", "less food",
        "not enough", "sufficient quantity",
        "small serving", "kam quantity"
    ],

    "Customer Service": [
        "customer service", "customer support",
        "support team", "staff", "rude",
        "polite", "helpful", "unprofessional",
        "complaint", "response", "behaviour",
        "behavior", "service"
    ],

    "Food Quality": [
        "food quality", "taste", "tasty",
        "delicious", "fresh", "stale", "cold",
        "hot food", "undercooked", "overcooked",
        "burnt", "salty", "spicy", "bland",
        "flavour", "flavor", "quality",
        "cooked", "yummy", "oily", "greasy",
        "ingredients", "sweet", "sour",
        "khana", "swad", "bekar taste"
    ],

    "Overall Experience": [
        "experience", "excellent", "amazing",
        "awesome", "fantastic", "satisfied",
        "disappointed", "recommend",
        "wonderful", "terrible", "worst",
        "good", "bad", "great", "nice",
        "average", "okay", "perfect",
        "accha", "achha", "badhiya",
        "bekar", "mast"
    ]
}


# ============================================================
# COMPILE KEYWORD PATTERNS
# ============================================================

PATTERNS = {}

for topic, keywords in TOPIC_KEYWORDS.items():

    PATTERNS[topic] = [
        (
            re.compile(
                r"(?<!\w)"
                + re.escape(keyword)
                + r"(?!\w)",
                re.IGNORECASE
            ),
            2 if " " in keyword else 1
        )
        for keyword in keywords
    ]


# ============================================================
# TOPIC CLASSIFICATION
# ============================================================

@lru_cache(maxsize=100_000)
def classify_topic(text):

    text = " ".join(text.lower().split())

    scores = {}

    for topic, patterns in PATTERNS.items():

        score = sum(
            weight
            for pattern, weight in patterns
            if pattern.search(text)
        )

        if score > 0:
            scores[topic] = score

    if not scores:
        return "Other"

    # Prefer specific business topics over generic feedback.

    specific_scores = {
        topic: score
        for topic, score in scores.items()
        if topic != "Overall Experience"
    }

    if specific_scores:

        return max(
            specific_scores,
            key=specific_scores.get
        )

    return "Overall Experience"


# ============================================================
# KEY ISSUE CLASSIFICATION
# ============================================================

def classify_key_issue(topic, sentiment):

    if sentiment != "negative":
        return ""

    if topic == "Other":
        return "Unspecified complaint"

    if topic == "Overall Experience":
        return "Negative overall experience"

    return f"{topic} complaint"


# ============================================================
# LOAD SENTIMENT PREDICTIONS
# ============================================================

def load_sentiment_predictions():

    predictions = {}

    with SENTIMENT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            review_id = row["review_id"].strip()

            if not review_id:
                raise ValueError("Empty prediction review ID")

            if review_id in predictions:
                raise ValueError(
                    f"Duplicate prediction ID: {review_id}"
                )

            if row["sentiment_label"] not in {
                "positive", "neutral", "negative"
            }:
                raise ValueError(
                    f"Invalid sentiment for {review_id}"
                )

            predictions[review_id] = row

    if not predictions:
        raise ValueError("No sentiment predictions found")

    return predictions


# ============================================================
# BUILD ENRICHED REVIEW DATASET
# ============================================================

def enrich_reviews(predictions):

    temporary_file = OUTPUT_FILE.with_suffix(".csv.tmp")

    topic_distribution = Counter()
    sentiment_distribution = Counter()

    processed_ids = set()

    flagged_issues = 0

    enriched_at = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S")

    # Match the existing Snowflake AI.REVIEW_ENRICHED schema.

    output_columns = [
        "REVIEW_ID",
        "SENTIMENT_LABEL",
        "SENTIMENT_SCORE",
        "TOPIC",
        "KEY_ISSUE",
        "MODEL",
        "ENRICHED_AT"
    ]

    with SOURCE_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as source, temporary_file.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as destination:

        reader = csv.DictReader(source)

        columns = {
            name.strip().lower(): name
            for name in reader.fieldnames
        }

        if not {"review_id", "comment"} <= columns.keys():
            raise ValueError(
                "Required source columns are missing"
            )

        writer = csv.DictWriter(
            destination,
            fieldnames=output_columns
        )

        writer.writeheader()

        with tqdm(
            total=len(predictions),
            desc="Topic classification",
            unit="review"
        ) as progress:

            for row in reader:

                review_id = (
                    row.get(columns["review_id"]) or ""
                ).strip()

                if review_id not in predictions:
                    continue

                if review_id in processed_ids:
                    continue

                comment = (
                    row.get(columns["comment"]) or ""
                ).strip()

                if not comment:
                    continue

                prediction = predictions[review_id]

                sentiment = prediction["sentiment_label"]

                topic = classify_topic(comment)

                key_issue = classify_key_issue(
                    topic,
                    sentiment
                )

                writer.writerow({

                    "REVIEW_ID": review_id,

                    "SENTIMENT_LABEL": sentiment,

                    "SENTIMENT_SCORE":
                        prediction["sentiment_score"],

                    "TOPIC": topic,

                    "KEY_ISSUE": key_issue,

                    "MODEL": prediction["model"],

                    "ENRICHED_AT": enriched_at

                })

                processed_ids.add(review_id)

                topic_distribution[topic] += 1

                sentiment_distribution[sentiment] += 1

                if key_issue:
                    flagged_issues += 1

                progress.update(1)

                if len(processed_ids) == len(predictions):
                    break

    if processed_ids != set(predictions):

        missing = len(
            set(predictions) - processed_ids
        )

        raise ValueError(
            f"{missing} predictions could not be "
            "matched to source reviews"
        )

    os.replace(temporary_file, OUTPUT_FILE)

    print("\n" + "=" * 60)
    print("TOPIC CLASSIFICATION COMPLETED")
    print("=" * 60)

    print(f"Enriched reviews: {len(processed_ids):,}")
    print(f"Flagged issues: {flagged_issues:,}")

    print("\nTOPIC DISTRIBUTION")

    for topic, count in topic_distribution.most_common():

        percentage = count / len(processed_ids) * 100

        print(
            f"{topic:25s}: "
            f"{count:>8,} ({percentage:.2f}%)"
        )

    print("\nSENTIMENT DISTRIBUTION")

    for sentiment, count in sentiment_distribution.items():

        print(f"{sentiment}: {count:,}")

    cache = classify_topic.cache_info()

    print(f"\nUnique topic evaluations: {cache.misses:,}")
    print(f"Reused topic predictions: {cache.hits:,}")

    print(f"\nOutput file: {OUTPUT_FILE}")


# ============================================================
# MAIN
# ============================================================

def main():

    if not SOURCE_FILE.is_file():
        raise FileNotFoundError(SOURCE_FILE)

    if not SENTIMENT_FILE.is_file():
        raise FileNotFoundError(SENTIMENT_FILE)

    print("=" * 60)
    print("INSIGHTFLOW AI - TOPIC CLASSIFICATION")
    print("=" * 60)

    predictions = load_sentiment_predictions()

    print(f"Sentiment predictions: {len(predictions):,}")
    print(f"Available topics: {len(TOPIC_KEYWORDS) + 1}")
    print("Classification method: Keyword-based NLP")
    print("External API calls: 0\n")

    enrich_reviews(predictions)


if __name__ == "__main__":
    main()
