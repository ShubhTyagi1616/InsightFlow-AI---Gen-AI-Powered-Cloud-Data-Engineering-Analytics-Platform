
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import pandas as pd
import psutil


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]

BENCHMARK_DIR = Path(__file__).resolve().parent

DEFAULT_SOURCE = ROOT_DIR / "data" / "reviews.csv"

OUTPUT_DIR = BENCHMARK_DIR / "data"

SAMPLE_PATH = OUTPUT_DIR / "benchmark_reviews_1000.csv"

METADATA_PATH = OUTPUT_DIR / "benchmark_metadata.json"

SAMPLE_SIZE = 1000

CHUNK_SIZE = 10000

RANDOM_SEED = 42

MB = 1024 ** 2
GB = 1024 ** 3


# ============================================================
# COLUMN DETECTION
# ============================================================

def detect_columns(source_path):

    header = pd.read_csv(
        source_path,
        nrows=0
    )

    column_map = {
        str(column).strip().lower(): column
        for column in header.columns
    }

    aliases = {
        "review_id": [
            "review_id",
            "reviewid"
        ],
        "comment": [
            "comment",
            "comments",
            "review_text",
            "review",
            "text",
            "review_content",
            "review_description",
            "feedback"
        ],
        "rating": [
            "rating",
            "star_rating",
            "stars",
            "review_rating"
        ]
    }

    detected = {}

    for field, candidates in aliases.items():

        for candidate in candidates:

            if candidate in column_map:

                detected[field] = column_map[candidate]
                break

    required = {"review_id", "comment"}

    missing = required - set(detected)

    if missing:

        raise ValueError(
            f"Required columns not found: {missing}. "
            f"Available columns: {list(header.columns)}"
        )

    return detected


# ============================================================
# FILE CHECKSUM
# ============================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# ============================================================
# MEMORY-EFFICIENT EXTRACTION
# ============================================================

def extract_reviews(source_path):

    rng = random.Random(RANDOM_SEED)

    detected = detect_columns(source_path)

    selected_columns = list(detected.values())

    rename_map = {
        original: normalized
        for normalized, original in detected.items()
    }

    reservoir = []

    seen_ids = set()

    total_rows = 0
    invalid_ids = 0
    invalid_comments = 0
    duplicate_ids = 0
    eligible_reviews = 0

    process = psutil.Process()

    max_observed_rss = process.memory_info().rss

    min_available_ram = psutil.virtual_memory().available

    print("\nDetected columns:")

    for field, original in detected.items():

        print(f"  {field}: {original}")

    reader = pd.read_csv(
        source_path,
        usecols=selected_columns,
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE
    )

    print("\nProcessing source dataset...\n")

    for chunk_number, chunk in enumerate(reader, start=1):

        chunk = chunk.rename(columns=rename_map)

        if "rating" not in chunk.columns:

            chunk["rating"] = ""

        chunk = chunk[
            ["review_id", "comment", "rating"]
        ]

        total_rows += len(chunk)

        for review_id, comment, rating in chunk.itertuples(
            index=False,
            name=None
        ):

            review_id = review_id.strip()

            comment = comment.strip()

            rating = rating.strip()

            if not review_id:

                invalid_ids += 1
                continue

            if not comment:

                invalid_comments += 1
                continue

            if review_id in seen_ids:

                duplicate_ids += 1
                continue

            seen_ids.add(review_id)

            eligible_reviews += 1

            record = {
                "review_id": review_id,
                "comment": comment,
                "rating": rating
            }

            # Reservoir sampling:
            # every eligible record has equal probability
            # of being selected in the final sample.

            if len(reservoir) < SAMPLE_SIZE:

                reservoir.append(record)

            else:

                position = rng.randrange(
                    eligible_reviews
                )

                if position < SAMPLE_SIZE:

                    reservoir[position] = record

        current_rss = process.memory_info().rss

        available_ram = psutil.virtual_memory().available

        max_observed_rss = max(
            max_observed_rss,
            current_rss
        )

        min_available_ram = min(
            min_available_ram,
            available_ram
        )

        print(
            f"Chunk {chunk_number:02d} | "
            f"Rows scanned: {total_rows:,} | "
            f"Eligible: {eligible_reviews:,} | "
            f"Sample: {len(reservoir):,} | "
            f"Process RAM: {current_rss / MB:.2f} MB"
        )

    if eligible_reviews < SAMPLE_SIZE:

        raise ValueError(
            f"Only {eligible_reviews} eligible reviews found. "
            f"At least {SAMPLE_SIZE} are required."
        )

    # Reproducible sample order.

    rng.shuffle(reservoir)

    sample_df = pd.DataFrame(reservoir)

    # Final dataset validation.

    assert len(sample_df) == SAMPLE_SIZE

    assert sample_df["review_id"].is_unique

    assert sample_df["review_id"].str.strip().ne("").all()

    assert sample_df["comment"].str.strip().ne("").all()

    assert total_rows == (
        invalid_ids
        + invalid_comments
        + duplicate_ids
        + eligible_reviews
    )

    stats = {
        "total_source_rows": total_rows,
        "invalid_review_ids": invalid_ids,
        "invalid_comments": invalid_comments,
        "duplicate_review_ids": duplicate_ids,
        "eligible_reviews": eligible_reviews,
        "max_observed_process_rss_mb": round(
            max_observed_rss / MB, 2
        ),
        "min_observed_available_ram_gb": round(
            min_available_ram / GB, 2
        )
    }

    return sample_df, stats, detected


# ============================================================
# SAMPLE STATISTICS
# ============================================================

def analyze_sample(sample_df):

    lengths = sample_df["comment"].str.len()

    unique_texts = int(
        sample_df["comment"].nunique()
    )

    repeated_texts = len(sample_df) - unique_texts

    duplicate_text_percentage = (
        repeated_texts / len(sample_df) * 100
    )

    rating_counts = Counter(
        sample_df["rating"].replace(
            "",
            "Missing"
        ).tolist()
    )

    return {
        "sample_size": len(sample_df),
        "unique_review_ids": int(
            sample_df["review_id"].nunique()
        ),
        "unique_review_texts": unique_texts,
        "repeated_review_texts": repeated_texts,
        "duplicate_text_percentage": round(
            duplicate_text_percentage, 2
        ),
        "review_length_characters": {
            "minimum": int(lengths.min()),
            "maximum": int(lengths.max()),
            "mean": round(float(lengths.mean()), 2),
            "median": float(lengths.median()),
            "p90": float(lengths.quantile(0.90)),
            "p95": float(lengths.quantile(0.95)),
            "p99": float(lengths.quantile(0.99))
        },
        "rating_distribution": dict(rating_counts)
    }


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Extract a reproducible NLP benchmark sample."
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE
    )

    args = parser.parse_args()

    source_path = args.source.resolve()

    if not source_path.is_file():

        raise FileNotFoundError(
            f"Source dataset not found: {source_path}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("INSIGHTFLOW AI - BENCHMARK DATASET EXTRACTION")
    print("=" * 70)

    print(f"\nSource dataset: {source_path}")

    print(f"Target sample size: {SAMPLE_SIZE:,}")

    print(f"Chunk size: {CHUNK_SIZE:,}")

    print(f"Random seed: {RANDOM_SEED}")

    print(
        f"Initial available RAM: "
        f"{psutil.virtual_memory().available / GB:.2f} GB"
    )

    start_time = perf_counter()

    sample_df, source_stats, detected = extract_reviews(
        source_path
    )

    sample_stats = analyze_sample(sample_df)

    sample_df.to_csv(
        SAMPLE_PATH,
        index=False,
        encoding="utf-8"
    )

    sample_checksum = calculate_sha256(
        SAMPLE_PATH
    )

    elapsed = perf_counter() - start_time

    metadata = {
        "project": "InsightFlow AI",
        "source_filename": source_path.name,
        "source_size_bytes": source_path.stat().st_size,
        "sampling_method": "reservoir_sampling",
        "random_seed": RANDOM_SEED,
        "chunk_size": CHUNK_SIZE,
        "detected_columns": detected,
        "source_statistics": source_stats,
        "sample_statistics": sample_stats,
        "sample_sha256": sample_checksum,
        "extraction_time_seconds": round(elapsed, 2)
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("FINAL BENCHMARK DATASET SUMMARY")
    print("=" * 70)

    print("\nSOURCE DATASET")

    for key, value in source_stats.items():

        print(f"{key}: {value:,}")

    print("\nBENCHMARK SAMPLE")

    print(f"Sample size: {sample_stats['sample_size']:,}")

    print(
        f"Unique review IDs: "
        f"{sample_stats['unique_review_ids']:,}"
    )

    print(
        f"Unique review texts: "
        f"{sample_stats['unique_review_texts']:,}"
    )

    print(
        f"Repeated review texts: "
        f"{sample_stats['repeated_review_texts']:,}"
    )

    print(
        f"Duplicate text percentage: "
        f"{sample_stats['duplicate_text_percentage']}%"
    )

    print("\nREVIEW LENGTH STATISTICS")

    for key, value in sample_stats[
        "review_length_characters"
    ].items():

        print(f"{key}: {value}")

    print("\nRATING DISTRIBUTION")

    for rating, count in sorted(
        sample_stats["rating_distribution"].items()
    ):

        print(f"Rating {rating}: {count:,}")

    print("\nPERFORMANCE")

    print(f"Extraction time: {elapsed:.2f} seconds")

    print(
        f"Sample file size: "
        f"{SAMPLE_PATH.stat().st_size / 1024:.2f} KB"
    )

    print(f"\nSample checksum: {sample_checksum}")

    print(f"\nSample saved to: {SAMPLE_PATH}")

    print(f"Metadata saved to: {METADATA_PATH}")

    print("\n" + "=" * 70)
    print("BENCHMARK DATASET EXTRACTION COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":

    main()
