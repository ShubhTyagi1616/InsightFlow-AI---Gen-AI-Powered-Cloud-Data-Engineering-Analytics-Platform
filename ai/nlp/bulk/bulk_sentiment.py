
import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import sys
import time

from collections import Counter
from pathlib import Path

import psutil
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
NLP_DIR = ROOT / "ai" / "nlp"

sys.path.insert(0, str(NLP_DIR))

SOURCE_FILE = ROOT / "data" / "reviews.csv"

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

DB_PATH = OUTPUT_DIR / "sentiment_cache.sqlite3"
CSV_PATH = OUTPUT_DIR / "sentiment_predictions.csv"

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

BATCH_SIZE = 8
CPU_THREADS = 6
MAX_LENGTH = 128

DEFAULT_TARGET = 200_000
CHECKPOINT_SIZE = 256

MIN_STARTUP_RAM_GIB = 3.0
MIN_RUNTIME_RAM_GIB = 0.75

MODEL_REVISION = "f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def file_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def text_sha256(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def available_ram_gib():

    return psutil.virtual_memory().available / 1024**3


def require(condition, message):

    if not condition:
        raise ValueError(message)


def cache_configuration():

    return {
        "model": MODEL_NAME,
        "expected_model_revision": MODEL_REVISION,
        "batch_size": BATCH_SIZE,
        "cpu_threads": CPU_THREADS,
        "max_length": MAX_LENGTH,
        "preprocessing": "strip_only_v1",
        "implementation_sha256": file_sha256(
            NLP_DIR / "sentiment_model.py"
        ),
        "source_sha256": file_sha256(SOURCE_FILE)
    }


# ============================================================
# SQLITE CACHE AND CHECKPOINT DATABASE
# ============================================================

def initialize_database():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)

    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")

    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS prediction_cache (
            text_hash TEXT PRIMARY KEY,
            sentiment_label TEXT NOT NULL,
            sentiment_score REAL NOT NULL,
            confidence REAL NOT NULL,
            positive_probability REAL NOT NULL,
            neutral_probability REAL NOT NULL,
            negative_probability REAL NOT NULL,
            model TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS review_results (
            review_id TEXT PRIMARY KEY,
            text_hash TEXT NOT NULL,

            FOREIGN KEY (text_hash)
                REFERENCES prediction_cache(text_hash)
        );
        """
    )

    configuration = json.dumps(
        cache_configuration(),
        sort_keys=True
    )

    previous = connection.execute(
        """
        SELECT value
        FROM metadata
        WHERE key = 'configuration'
        """
    ).fetchone()

    if previous is None:

        with connection:

            connection.execute(
                """
                INSERT INTO metadata (key, value)
                VALUES (?, ?)
                """,
                ("configuration", configuration)
            )

    elif previous[0] != configuration:

        connection.close()

        raise ValueError(
            "Source dataset or NLP configuration changed. "
            "Existing cache cannot safely be reused. "
            "Preserve the old output directory before "
            "starting a new cache."
        )

    return connection


# ============================================================
# READ SOURCE REVIEWS
# ============================================================

def load_reviews(target):

    reviews = []
    seen_ids = set()

    skipped_empty = 0
    skipped_duplicate_ids = 0

    with SOURCE_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        require(
            reader.fieldnames is not None,
            "Source CSV has no headers."
        )

        columns = {
            name.strip().lower(): name
            for name in reader.fieldnames
        }

        require(
            "review_id" in columns,
            "Source CSV is missing review_id."
        )

        require(
            "comment" in columns,
            "Source CSV is missing comment."
        )

        for row in reader:

            review_id = (
                row.get(columns["review_id"]) or ""
            ).strip()

            comment = (
                row.get(columns["comment"]) or ""
            ).strip()

            if not review_id or not comment:

                skipped_empty += 1
                continue

            if review_id in seen_ids:

                skipped_duplicate_ids += 1
                continue

            seen_ids.add(review_id)

            reviews.append(
                (
                    review_id,
                    comment,
                    text_sha256(comment)
                )
            )

            if len(reviews) >= target:
                break

    require(
        len(reviews) == target,
        f"Only {len(reviews):,} eligible reviews found. "
        f"Target was {target:,}."
    )

    unique_texts = len({
        row[2] for row in reviews
    })

    print(f"Selected reviews: {len(reviews):,}")
    print(f"Unique review texts: {unique_texts:,}")
    print(
        f"Repeated review texts: "
        f"{len(reviews) - unique_texts:,}"
    )

    print(
        f"Duplicate text percentage: "
        f"{(1 - unique_texts / len(reviews)) * 100:.2f}%"
    )

    print(f"Skipped empty records: {skipped_empty:,}")
    print(f"Skipped duplicate IDs: {skipped_duplicate_ids:,}")

    return reviews


# ============================================================
# PREDICTION VALIDATION
# ============================================================

def validate_prediction(prediction):

    label = str(
        prediction["sentiment_label"]
    ).strip().lower()

    require(
        label in {"positive", "neutral", "negative"},
        f"Unexpected sentiment label: {label}"
    )

    score = float(prediction["sentiment_score"])
    confidence = float(prediction["confidence"])

    positive = float(
        prediction["positive_probability"]
    )

    neutral = float(
        prediction["neutral_probability"]
    )

    negative = float(
        prediction["negative_probability"]
    )

    values = [
        score,
        confidence,
        positive,
        neutral,
        negative
    ]

    require(
        all(math.isfinite(value) for value in values),
        "Non-finite prediction detected."
    )

    require(
        -1 <= score <= 1,
        "Sentiment score is outside valid range."
    )

    require(
        all(
            0 <= value <= 1
            for value in [
                confidence,
                positive,
                neutral,
                negative
            ]
        ),
        "Invalid prediction probability."
    )

    require(
        abs(positive + neutral + negative - 1) <= 0.0003,
        "Prediction probabilities do not sum to one."
    )

    require(
        abs(
            confidence - max(positive, neutral, negative)
        ) <= 0.0002,
        "Prediction confidence mismatch."
    )

    require(
        abs(score - (positive - negative)) <= 0.0003,
        "Sentiment score mismatch."
    )

    model = str(prediction["model"])

    require(
        model == MODEL_NAME,
        f"Unexpected prediction model: {model}"
    )

    return (
        label,
        score,
        confidence,
        positive,
        neutral,
        negative,
        model
    )


# ============================================================
# BULK SENTIMENT PROCESSING
# ============================================================

def process_reviews(connection, reviews):

    completed_ids = {
        row[0]
        for row in connection.execute(
            "SELECT review_id FROM review_results"
        )
    }

    cached_hashes = {
        row[0]
        for row in connection.execute(
            "SELECT text_hash FROM prediction_cache"
        )
    }

    pending = [
        row for row in reviews
        if row[0] not in completed_ids
    ]

    already_completed = len(reviews) - len(pending)

    print(f"\nPreviously completed: {already_completed:,}")
    print(f"Pending reviews: {len(pending):,}")
    print(f"Existing cached texts: {len(cached_hashes):,}")

    if not pending:

        print("All selected reviews are already processed.")
        return

    missing_predictions = any(
        row[2] not in cached_hashes
        for row in pending
    )

    model = None

    if missing_predictions:

        ram = available_ram_gib()

        require(
            ram >= MIN_STARTUP_RAM_GIB,
            f"Available RAM is only {ram:.2f} GiB. "
            "Close unnecessary applications and retry."
        )

        from sentiment_model import ReviewSentimentModel

        print("\nLoading existing offline sentiment model...")

        model = ReviewSentimentModel(
            model_name=MODEL_NAME,
            max_length=MAX_LENGTH,
            cpu_threads=CPU_THREADS,
            local_files_only=True
        )

    inferred_texts = 0
    reused_predictions = 0

    started = time.perf_counter()

    with tqdm(
        total=len(reviews),
        initial=already_completed,
        desc="Sentiment enrichment",
        unit="review"
    ) as progress:

        for start in range(
            0,
            len(pending),
            CHECKPOINT_SIZE
        ):

            chunk = pending[
                start:start + CHECKPOINT_SIZE
            ]

            # Collect only previously unseen review texts.

            unique_missing = {}

            for review_id, text, text_hash in chunk:

                if text_hash not in cached_hashes:

                    unique_missing.setdefault(
                        text_hash,
                        text
                    )

            missing_items = list(
                unique_missing.items()
            )

            new_predictions = []

            # Run inference in batches of eight.

            for batch_start in range(
                0,
                len(missing_items),
                BATCH_SIZE
            ):

                if available_ram_gib() < MIN_RUNTIME_RAM_GIB:

                    raise RuntimeError(
                        "Available RAM is below the safety "
                        "threshold. Completed checkpoints "
                        "are saved. Free RAM and rerun."
                    )

                batch = missing_items[
                    batch_start:batch_start + BATCH_SIZE
                ]

                texts = [
                    text for _, text in batch
                ]

                predictions = model.predict_batch(texts)

                require(
                    len(predictions) == len(batch),
                    "Prediction count mismatch."
                )

                for item, prediction in zip(
                    batch,
                    predictions
                ):

                    text_hash = item[0]

                    validated = validate_prediction(
                        prediction
                    )

                    new_predictions.append(
                        (text_hash, *validated)
                    )

            # Save cache and review checkpoints together.
            # An incomplete transaction is rolled back.

            with connection:

                connection.executemany(
                    """
                    INSERT INTO prediction_cache (
                        text_hash,
                        sentiment_label,
                        sentiment_score,
                        confidence,
                        positive_probability,
                        neutral_probability,
                        negative_probability,
                        model
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    new_predictions
                )

                connection.executemany(
                    """
                    INSERT INTO review_results (
                        review_id,
                        text_hash
                    )
                    VALUES (?, ?)
                    """,
                    [
                        (review_id, text_hash)
                        for review_id, _, text_hash
                        in chunk
                    ]
                )

            cached_hashes.update(
                row[0] for row in new_predictions
            )

            inferred_texts += len(new_predictions)

            reused_predictions += (
                len(chunk) - len(new_predictions)
            )

            progress.update(len(chunk))

            progress.set_postfix(
                inferred=inferred_texts,
                reused=reused_predictions,
                ram=f"{available_ram_gib():.2f} GiB"
            )

    elapsed = time.perf_counter() - started

    print("\nPROCESSING SUMMARY")
    print(f"Newly completed reviews: {len(pending):,}")
    print(f"New model evaluations: {inferred_texts:,}")
    print(f"Reused predictions: {reused_predictions:,}")
    print(f"Processing time: {elapsed / 60:.2f} minutes")

    if elapsed > 0:

        print(
            f"Effective throughput: "
            f"{len(pending) / elapsed:.2f} reviews/sec"
        )


# ============================================================
# EXPORT SENTIMENT RESULTS
# ============================================================

def export_results(connection, reviews):

    temporary_path = CSV_PATH.with_suffix(".csv.tmp")

    distribution = Counter()
    confidence_sum = 0.0
    exported = 0

    fields = [
        "review_id",
        "sentiment_label",
        "sentiment_score",
        "confidence",
        "positive_probability",
        "neutral_probability",
        "negative_probability",
        "model"
    ]

    query = """
        SELECT
            r.review_id,
            p.sentiment_label,
            p.sentiment_score,
            p.confidence,
            p.positive_probability,
            p.neutral_probability,
            p.negative_probability,
            p.model

        FROM review_results AS r

        JOIN prediction_cache AS p
            ON r.text_hash = p.text_hash

        WHERE r.review_id = ?
          AND r.text_hash = ?
    """

    with temporary_path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.writer(file)
        writer.writerow(fields)

        for review_id, _, text_hash in reviews:

            result = connection.execute(
                query,
                (review_id, text_hash)
            ).fetchone()

            require(
                result is not None,
                f"Missing result for review: {review_id}"
            )

            writer.writerow(result)

            distribution[result[1]] += 1
            confidence_sum += result[3]
            exported += 1

    require(
        exported == len(reviews),
        "Exported review count mismatch."
    )

    os.replace(temporary_path, CSV_PATH)

    print("\n" + "=" * 60)
    print("BULK SENTIMENT CLASSIFICATION COMPLETED")
    print("=" * 60)

    print(f"Exported reviews: {exported:,}")

    for label in [
        "positive",
        "neutral",
        "negative"
    ]:

        count = distribution[label]

        print(
            f"{label.title()}: {count:,} "
            f"({count / exported * 100:.2f}%)"
        )

    print(
        f"Average confidence: "
        f"{confidence_sum / exported * 100:.2f}%"
    )

    print(f"\nOutput CSV: {CSV_PATH}")
    print(f"Persistent cache: {DB_PATH}")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="InsightFlow AI bulk sentiment pipeline"
    )

    parser.add_argument(
        "--target",
        type=int,
        default=DEFAULT_TARGET
    )

    args = parser.parse_args()

    require(
        args.target > 0,
        "Target must be greater than zero."
    )

    require(
        SOURCE_FILE.is_file(),
        f"Source file not found: {SOURCE_FILE}"
    )

    print("=" * 60)
    print("INSIGHTFLOW AI - BULK SENTIMENT PIPELINE")
    print("=" * 60)

    print(f"Model: {MODEL_NAME}")
    print(f"Target reviews: {args.target:,}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"CPU threads: {CPU_THREADS}")
    print(f"Maximum token length: {MAX_LENGTH}")
    print("Mode: Offline with persistent caching\n")

    connection = initialize_database()

    try:

        reviews = load_reviews(args.target)

        process_reviews(
            connection,
            reviews
        )

        export_results(
            connection,
            reviews
        )

    finally:

        connection.close()


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print(
            "\nProcessing interrupted. "
            "Completed checkpoints are saved. "
            "Run the same command to resume."
        )

        sys.exit(130)
