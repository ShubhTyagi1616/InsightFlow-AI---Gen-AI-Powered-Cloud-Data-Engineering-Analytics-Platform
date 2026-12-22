
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import threading

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np
import psutil
from tqdm import tqdm


# ============================================================
# PATH CONFIGURATION
# ============================================================

BENCHMARK_DIR = Path(__file__).resolve().parent

ROOT_DIR = BENCHMARK_DIR.parents[2]

DATA_DIR = BENCHMARK_DIR / "data"

RESULTS_DIR = BENCHMARK_DIR / "results"

SAMPLE_PATH = DATA_DIR / "benchmark_reviews_1000.csv"

METADATA_PATH = DATA_DIR / "benchmark_metadata.json"

sys.path.insert(0, str(ROOT_DIR))


# ============================================================
# BENCHMARK CONFIGURATION
# ============================================================

DEFAULT_BATCH_SIZE = 4

DEFAULT_CPU_THREADS = 4

DEFAULT_MAX_LENGTH = 128

DEFAULT_REVIEW_LIMIT = 1000

WARMUP_REVIEWS = 8

MONITOR_INTERVAL = 0.25

MIN_START_RAM_GB = 3.0

MIN_RUNTIME_RAM_GB = 0.75

TARGET_REVIEWS = 200000

MB = 1024 ** 2

GB = 1024 ** 3

VALID_LABELS = {
    "positive",
    "neutral",
    "negative"
}


# ============================================================
# DATASET INTEGRITY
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


def load_benchmark_dataset(limit):

    if not SAMPLE_PATH.is_file():

        raise FileNotFoundError(
            f"Benchmark CSV not found: {SAMPLE_PATH}"
        )

    if not METADATA_PATH.is_file():

        raise FileNotFoundError(
            f"Benchmark metadata not found: {METADATA_PATH}"
        )

    with open(
        METADATA_PATH,
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    checksum = calculate_sha256(SAMPLE_PATH)

    if checksum != metadata["sample_sha256"]:

        raise ValueError(
            "Benchmark dataset checksum mismatch."
        )

    df = pd.read_csv(
        SAMPLE_PATH,
        dtype=str,
        keep_default_na=False
    )

    required_columns = {
        "review_id",
        "comment",
        "rating"
    }

    if not required_columns.issubset(df.columns):

        raise ValueError(
            "Required benchmark columns are missing."
        )

    if len(df) != 1000:

        raise ValueError(
            f"Expected 1000 reviews, found {len(df)}."
        )

    if not df["review_id"].is_unique:

        raise ValueError(
            "Duplicate review IDs detected."
        )

    if df["review_id"].str.strip().eq("").any():

        raise ValueError(
            "Blank review IDs detected."
        )

    if df["comment"].str.strip().eq("").any():

        raise ValueError(
            "Blank review comments detected."
        )

    df = df.head(limit).copy()

    df["comment"] = df["comment"].str.strip()

    print("Dataset integrity validation: PASSED")

    print(f"Selected reviews: {len(df):,}")

    print(
        f"Unique review texts: "
        f"{df['comment'].nunique():,}"
    )

    return df, checksum


# ============================================================
# SYSTEM RESOURCE MONITOR
# ============================================================

class ResourceMonitor:

    def __init__(self, interval=MONITOR_INTERVAL):

        self.interval = interval

        self.process = psutil.Process(os.getpid())

        self.stop_event = threading.Event()

        self.thread = None

        self.samples = []

    def collect_sample(self):

        memory = psutil.virtual_memory()

        return {
            "timestamp": perf_counter(),

            "process_rss_mb":
                self.process.memory_info().rss / MB,

            "available_ram_gb":
                memory.available / GB,

            "system_ram_percent":
                memory.percent,

            "system_cpu_percent":
                psutil.cpu_percent(interval=None),

            "process_cpu_percent":
                self.process.cpu_percent(interval=None)
        }

    def monitor(self):

        while not self.stop_event.wait(self.interval):

            self.samples.append(
                self.collect_sample()
            )

    def start(self):

        self.stop_event.clear()

        self.samples = []

        # Initialize CPU utilization counters.
        psutil.cpu_percent(interval=None)

        self.process.cpu_percent(interval=None)

        self.samples.append(
            self.collect_sample()
        )

        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True
        )

        self.thread.start()

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:

            self.thread.join()

        self.samples.append(
            self.collect_sample()
        )

    def summary(self):

        if not self.samples:

            return {}

        rss_values = [
            sample["process_rss_mb"]
            for sample in self.samples
        ]

        available_values = [
            sample["available_ram_gb"]
            for sample in self.samples
        ]

        # Exclude the first CPU sample because
        # it has no meaningful measurement interval.

        cpu_samples = self.samples[1:]

        system_cpu = [
            sample["system_cpu_percent"]
            for sample in cpu_samples
        ]

        process_cpu = [
            sample["process_cpu_percent"]
            for sample in cpu_samples
        ]

        logical_cpus = psutil.cpu_count(
            logical=True
        ) or 1

        return {
            "monitoring_samples":
                len(self.samples),

            "initial_process_rss_mb":
                round(rss_values[0], 2),

            "peak_observed_process_rss_mb":
                round(max(rss_values), 2),

            "average_process_rss_mb":
                round(statistics.mean(rss_values), 2),

            "minimum_available_ram_gb":
                round(min(available_values), 3),

            "average_system_cpu_percent":
                round(
                    statistics.mean(system_cpu), 2
                ) if system_cpu else None,

            "peak_system_cpu_percent":
                round(max(system_cpu), 2)
                if system_cpu else None,

            "average_process_cpu_percent":
                round(
                    statistics.mean(process_cpu), 2
                ) if process_cpu else None,

            "normalized_process_cpu_percent":
                round(
                    statistics.mean(process_cpu)
                    / logical_cpus,
                    2
                ) if process_cpu else None
        }


# ============================================================
# MEMORY SAFETY
# ============================================================

def check_memory(required_gb, stage):

    available = (
        psutil.virtual_memory().available / GB
    )

    if available < required_gb:

        raise MemoryError(
            f"Insufficient available RAM during {stage}. "
            f"Available: {available:.2f} GB. "
            f"Required threshold: {required_gb:.2f} GB. "
            "Close unnecessary applications and retry."
        )

    return available


# ============================================================
# PREDICTION VALIDATION
# ============================================================

def validate_prediction(prediction):

    label = prediction["sentiment_label"]

    score = float(
        prediction["sentiment_score"]
    )

    confidence = float(
        prediction["confidence"]
    )

    if label not in VALID_LABELS:

        raise ValueError(
            f"Invalid sentiment label: {label}"
        )

    if not math.isfinite(score):

        raise ValueError(
            "Non-finite sentiment score."
        )

    if not -1 <= score <= 1:

        raise ValueError(
            "Sentiment score outside [-1, 1]."
        )

    if not math.isfinite(confidence):

        raise ValueError(
            "Non-finite confidence score."
        )

    if not 0 <= confidence <= 1:

        raise ValueError(
            "Confidence outside [0, 1]."
        )

    probabilities = [
        float(prediction["positive_probability"]),
        float(prediction["neutral_probability"]),
        float(prediction["negative_probability"])
    ]

    if any(
        not math.isfinite(value)
        or not 0 <= value <= 1
        for value in probabilities
    ):

        raise ValueError(
            "Invalid sentiment probability."
        )

    if abs(sum(probabilities) - 1) > 0.001:

        raise ValueError(
            "Sentiment probabilities do not sum to 1."
        )

    if abs(confidence - max(probabilities)) > 0.001:

        raise ValueError(
            "Confidence does not match maximum probability."
        )

    if abs(
        score - (probabilities[0] - probabilities[2])
    ) > 0.001:

        raise ValueError(
            "Sentiment score is inconsistent."
        )


# ============================================================
# SENTIMENT STATISTICS
# ============================================================

def analyze_predictions(predictions):

    labels = [
        item["sentiment_label"]
        for item in predictions
    ]

    confidences = [
        float(item["confidence"])
        for item in predictions
    ]

    scores = [
        float(item["sentiment_score"])
        for item in predictions
    ]

    counts = Counter(labels)

    total = len(predictions)

    distribution = {}

    for label in sorted(VALID_LABELS):

        count = counts.get(label, 0)

        distribution[label] = {
            "count": count,

            "percentage":
                round(count / total * 100, 2)
        }

    return {
        "sentiment_distribution": distribution,

        "average_confidence":
            round(statistics.mean(confidences), 4),

        "median_confidence":
            round(statistics.median(confidences), 4),

        "minimum_confidence":
            round(min(confidences), 4),

        "maximum_confidence":
            round(max(confidences), 4),

        "average_sentiment_score":
            round(statistics.mean(scores), 4),

        "confidence_below_0_60":
            sum(value < 0.60 for value in confidences),

        "confidence_at_least_0_90":
            sum(value >= 0.90 for value in confidences)
    }


# ============================================================
# PREDICTION CONSISTENCY
# ============================================================

def compare_predictions(current_df, baseline_path):

    baseline_df = pd.read_csv(
        baseline_path,
        dtype={"review_id": str},
        keep_default_na=False
    )

    required = {
        "review_id",
        "sentiment_label",
        "sentiment_score"
    }

    if not required.issubset(baseline_df.columns):

        raise ValueError(
            "Baseline prediction columns are missing."
        )

    if not baseline_df["review_id"].is_unique:

        raise ValueError(
            "Baseline contains duplicate review IDs."
        )

    if set(current_df["review_id"]) != set(
        baseline_df["review_id"]
    ):

        raise ValueError(
            "Baseline and current review IDs differ."
        )

    merged = current_df.merge(
        baseline_df[
            [
                "review_id",
                "sentiment_label",
                "sentiment_score"
            ]
        ],
        on="review_id",
        suffixes=("_current", "_baseline"),
        validate="one_to_one"
    )

    matches = (
        merged["sentiment_label_current"]
        == merged["sentiment_label_baseline"]
    )

    differences = (
        merged["sentiment_score_current"].astype(float)
        - merged["sentiment_score_baseline"].astype(float)
    ).abs()

    return {
        "baseline_file": baseline_path.name,

        "compared_reviews": len(merged),

        "matching_labels": int(matches.sum()),

        "different_labels": int((~matches).sum()),

        "label_agreement_percent":
            round(float(matches.mean()) * 100, 2),

        "mean_absolute_score_difference":
            round(float(differences.mean()), 6),

        "maximum_absolute_score_difference":
            round(float(differences.max()), 6)
    }


# ============================================================
# MAIN BENCHMARK EXECUTION
# ============================================================

def run_benchmark(args):

    # Disable online model downloads.
    os.environ["HF_HUB_OFFLINE"] = "1"

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("INSIGHTFLOW AI - NLP PERFORMANCE BENCHMARK")
    print("=" * 70)

    print(f"\nBatch size: {args.batch_size}")

    print(f"CPU threads: {args.cpu_threads}")

    print(f"Maximum tokens: {args.max_length}")

    print(f"Review limit: {args.limit}")

    print("Execution device: CPU")

    print("Offline mode: True")

    initial_available_ram = check_memory(
        MIN_START_RAM_GB,
        "benchmark startup"
    )

    print(
        f"Initial available RAM: "
        f"{initial_available_ram:.2f} GB"
    )

    df, sample_checksum = load_benchmark_dataset(
        args.limit
    )

    comments = df["comment"].tolist()

    # Import the heavyweight NLP dependencies
    # after the initial memory readiness check.

    import torch
    import transformers

    from ai.nlp.sentiment_model import (
        ReviewSentimentModel,
        MODEL_NAME
    )

    check_memory(
        2.0,
        "model initialization"
    )

    # Measure model loading separately.

    loading_monitor = ResourceMonitor()

    loading_monitor.start()

    try:

        loading_start = perf_counter()

        model = ReviewSentimentModel(
            model_name=MODEL_NAME,
            max_length=args.max_length,
            cpu_threads=args.cpu_threads,
            local_files_only=True
        )

        loading_time = (
            perf_counter() - loading_start
        )

    finally:

        loading_monitor.stop()

    loading_resources = loading_monitor.summary()

    print(
        f"\nModel loaded in "
        f"{loading_time:.2f} seconds"
    )

    # Warm-up is excluded from timed inference.

    check_memory(
        MIN_RUNTIME_RAM_GB,
        "model warm-up"
    )

    warmup_count = min(
        WARMUP_REVIEWS,
        len(comments)
    )

    warmup_start = perf_counter()

    warmup_predictions = model.predict_batch(
        comments[:warmup_count],
        batch_size=args.batch_size
    )

    warmup_time = perf_counter() - warmup_start

    if len(warmup_predictions) != warmup_count:

        raise ValueError(
            "Warm-up prediction count mismatch."
        )

    del warmup_predictions

    print(
        f"Warm-up completed in "
        f"{warmup_time:.2f} seconds"
    )

    # Timed benchmark.

    predictions = []

    batch_latencies = []

    inference_monitor = ResourceMonitor()

    inference_monitor.start()

    print("\nRunning benchmark inference...\n")

    inference_start = perf_counter()

    try:

        with tqdm(
            total=len(comments),
            desc="Processing reviews",
            unit="review"
        ) as progress:

            for start in range(
                0,
                len(comments),
                args.batch_size
            ):

                check_memory(
                    MIN_RUNTIME_RAM_GB,
                    "batch inference"
                )

                batch = comments[
                    start:start + args.batch_size
                ]

                batch_start = perf_counter()

                batch_predictions = model.predict_batch(
                    batch,
                    batch_size=args.batch_size
                )

                batch_time = (
                    perf_counter() - batch_start
                )

                if len(batch_predictions) != len(batch):

                    raise ValueError(
                        "Batch prediction count mismatch."
                    )

                for prediction in batch_predictions:

                    validate_prediction(prediction)

                predictions.extend(batch_predictions)

                batch_latencies.append(batch_time)

                progress.update(len(batch))

                progress.set_postfix(
                    ram_gb=round(
                        psutil.virtual_memory().available
                        / GB,
                        2
                    )
                )

    finally:

        inference_time = (
            perf_counter() - inference_start
        )

        inference_monitor.stop()

    inference_resources = (
        inference_monitor.summary()
    )

    if len(predictions) != len(df):

        raise ValueError(
            "Final prediction count mismatch."
        )

    throughput = (
        len(predictions) / inference_time
    )

    estimated_200k_hours = (
        TARGET_REVIEWS / throughput / 3600
    )

    sentiment_statistics = analyze_predictions(
        predictions
    )

    # Exclude raw review text from prediction output.

    prediction_df = pd.DataFrame(predictions)

    prediction_df.insert(
        0,
        "review_id",
        df["review_id"].tolist()
    )

    prediction_df.insert(
        1,
        "rating",
        df["rating"].tolist()
    )

    consistency = None

    if args.baseline is not None:

        consistency = compare_predictions(
            prediction_df,
            args.baseline
        )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    experiment_id = (
        f"b{args.batch_size}_"
        f"t{args.cpu_threads}_"
        f"m{args.max_length}_"
        f"n{len(df)}_"
        f"{timestamp}"
    )

    predictions_path = (
        RESULTS_DIR
        / f"{experiment_id}_predictions.csv"
    )

    metrics_path = (
        RESULTS_DIR
        / f"{experiment_id}_metrics.json"
    )

    peak_observed_rss = max(
        loading_resources[
            "peak_observed_process_rss_mb"
        ],
        inference_resources[
            "peak_observed_process_rss_mb"
        ]
    )

    minimum_available_ram = min(
        loading_resources[
            "minimum_available_ram_gb"
        ],
        inference_resources[
            "minimum_available_ram_gb"
        ]
    )

    metrics = {
        "experiment_id": experiment_id,

        "status": "completed",

        "model": MODEL_NAME,

        "sample_sha256": sample_checksum,

        "hardware": {
            "processor": platform.processor(),

            "physical_cpu_cores":
                psutil.cpu_count(logical=False),

            "logical_cpu_cores":
                psutil.cpu_count(logical=True),

            "total_ram_gb":
                round(
                    psutil.virtual_memory().total / GB,
                    2
                ),

            "device": "cpu"
        },

        "software": {
            "python": platform.python_version(),

            "torch": torch.__version__,

            "transformers": transformers.__version__,

            "psutil": psutil.__version__
        },

        "configuration": {
            "batch_size": args.batch_size,

            "cpu_threads": args.cpu_threads,

            "actual_torch_threads":
                torch.get_num_threads(),

            "max_length": args.max_length,

            "offline": True,

            "review_count": len(df),

            "unique_review_texts":
                int(df["comment"].nunique()),

            "warmup_reviews": warmup_count
        },

        "performance": {
            "model_loading_seconds":
                round(loading_time, 4),

            "warmup_seconds":
                round(warmup_time, 4),

            "inference_seconds":
                round(inference_time, 4),

            "reviews_per_second":
                round(throughput, 4),

            "reviews_per_minute":
                round(throughput * 60, 2),

            "reviews_per_hour":
                round(throughput * 3600, 2),

            "average_batch_latency_seconds":
                round(
                    statistics.mean(batch_latencies),
                    4
                ),

            "p95_batch_latency_seconds":
                round(
                    float(
                        np.percentile(batch_latencies, 95)
                    ),
                    4
                ),

            "maximum_batch_latency_seconds":
                round(max(batch_latencies), 4),

            "estimated_200k_inference_hours":
                round(estimated_200k_hours, 4)
        },

        "resources": {
            "initial_available_ram_gb":
                round(initial_available_ram, 3),

            "peak_observed_process_rss_mb":
                peak_observed_rss,

            "minimum_observed_available_ram_gb":
                minimum_available_ram,

            "model_loading": loading_resources,

            "inference": inference_resources
        },

        "sentiment_statistics":
            sentiment_statistics,

        "prediction_consistency":
            consistency,

        "predictions_filename":
            predictions_path.name
    }

    prediction_df.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    # Final terminal summary.

    print("\n" + "=" * 70)
    print("FINAL BENCHMARK PERFORMANCE SUMMARY")
    print("=" * 70)

    print(f"\nExperiment: {experiment_id}")

    print(f"Batch size: {args.batch_size}")

    print(f"CPU threads: {args.cpu_threads}")

    print(f"Reviews processed: {len(predictions):,}")

    print("\nPERFORMANCE")

    print(
        f"Model loading time: "
        f"{loading_time:.2f} seconds"
    )

    print(
        f"Warm-up time: "
        f"{warmup_time:.2f} seconds"
    )

    print(
        f"Inference time: "
        f"{inference_time:.2f} seconds"
    )

    print(
        f"Throughput: "
        f"{throughput:.4f} reviews/sec"
    )

    print(
        f"Average batch latency: "
        f"{statistics.mean(batch_latencies):.4f} seconds"
    )

    print(
        f"P95 batch latency: "
        f"{np.percentile(batch_latencies, 95):.4f} seconds"
    )

    print("\nSYSTEM RESOURCES")

    print(
        f"Peak observed process RAM: "
        f"{peak_observed_rss:.2f} MB"
    )

    print(
        f"Minimum observed available RAM: "
        f"{minimum_available_ram:.3f} GB"
    )

    print(
        "Average system CPU utilization:",
        inference_resources[
            "average_system_cpu_percent"
        ],
        "%"
    )

    print("\nSENTIMENT DISTRIBUTION")

    for label, values in sentiment_statistics[
        "sentiment_distribution"
    ].items():

        print(
            f"{label}: "
            f"{values['count']} "
            f"({values['percentage']}%)"
        )

    print(
        f"\nAverage confidence: "
        f"{sentiment_statistics['average_confidence']:.2%}"
    )

    print("\nBULK PROCESSING ESTIMATE")

    print(
        f"Estimated 200K inference time: "
        f"{estimated_200k_hours:.2f} hours"
    )

    if consistency is not None:

        print("\nPREDICTION CONSISTENCY")

        print(
            "Label agreement:",
            consistency["label_agreement_percent"],
            "%"
        )

    print(f"\nMetrics saved to: {metrics_path}")

    print(
        f"Predictions saved to: {predictions_path}"
    )

    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("=" * 70)


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark local sentiment model performance."
        )
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=DEFAULT_CPU_THREADS
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_REVIEW_LIMIT
    )

    parser.add_argument(
        "--baseline",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if not 1 <= args.batch_size <= 16:

        parser.error(
            "Batch size must be between 1 and 16."
        )

    available_threads = os.cpu_count() or 1

    if not 1 <= args.cpu_threads <= available_threads:

        parser.error(
            f"CPU threads must be between "
            f"1 and {available_threads}."
        )

    if not 1 <= args.limit <= 1000:

        parser.error(
            "Review limit must be between 1 and 1000."
        )

    if not 1 <= args.max_length <= 128:

        parser.error(
            "Maximum token length must be between 1 and 128."
        )

    if args.baseline is not None:

        if not args.baseline.is_file():

            parser.error(
                "Baseline prediction file does not exist."
            )

    run_benchmark(args)


if __name__ == "__main__":

    main()
