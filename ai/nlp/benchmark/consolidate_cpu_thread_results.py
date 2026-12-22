
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math

import numpy as np
import pandas as pd


# ==========================================================
# 1. Project configuration
# ==========================================================

BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCHMARK_DIR / "results"
REPORTS_DIR = BENCHMARK_DIR / "reports"
OUTPUT_DIR = REPORTS_DIR / "cpu_threads"

MANIFEST_PATH = OUTPUT_DIR / "cpu_thread_manifest.csv"

SELECTION_PATH = (
    REPORTS_DIR
    / "repeatability"
    / "batch_size_selection.json"
)

DATASET_PATH = (
    BENCHMARK_DIR
    / "data"
    / "benchmark_reviews_1000.csv"
)

BASELINE_ID = "b2_t4_m128_n1000_20261220T060154960142Z"

BASELINE_PATH = (
    RESULTS_DIR / f"{BASELINE_ID}_predictions.csv"
)

MODEL_NAME = (
    "cardiffnlp/twitter-xlm-roberta-base-sentiment"
)

EXPECTED_THREADS = {
    "T01": 2,
    "T02": 4,
    "T03": 6,
    "T04": 8,
}

EXPECTED_REVIEW_COUNT = 1000
EXPECTED_UNIQUE_TEXTS = 219
EXPECTED_BATCH_SIZE = 8
EXPECTED_MAX_LENGTH = 128
EXPECTED_WARMUP = 8

NUMERICAL_TOLERANCE = 0.0001
FLOAT_EPSILON = 1e-12

MIN_START_RAM_GIB = 3.0
MIN_RUNTIME_RAM_GIB = 0.75

TARGET_VOLUMES = [100000, 200000, 300000]

EXPECTED_DISTRIBUTION = {
    "positive": 692,
    "negative": 262,
    "neutral": 46,
}

NUMERIC_PREDICTION_COLUMNS = [
    "sentiment_score",
    "confidence",
    "positive_probability",
    "neutral_probability",
    "negative_probability",
]

PROBABILITY_COLUMNS = [
    "positive_probability",
    "neutral_probability",
    "negative_probability",
]

REQUIRED_MANIFEST_COLUMNS = [
    "run",
    "batch_size",
    "cpu_threads",
    "max_length",
    "review_count",
    "experiment_id",
    "metrics_file",
    "predictions_file",
    "metrics_sha256",
    "predictions_sha256",
    "registered_at_utc",
]


# ==========================================================
# 2. General validation utilities
# ==========================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    require(
        path.is_file(),
        f"Required file missing: {path}"
    )

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    require(
        path.is_file(),
        f"JSON file missing: {path}"
    )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def finite_number(value, field):
    try:
        number = float(value)

    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field}: invalid numeric value {value!r}"
        ) from error

    require(
        math.isfinite(number),
        f"{field}: non-finite numeric value"
    )

    return number


def check_equal(actual, expected, field):
    require(
        actual == expected,
        (
            f"{field}: expected {expected!r}, "
            f"received {actual!r}"
        )
    )


def safe_artifact_path(filename):
    require(
        isinstance(filename, str)
        and bool(filename.strip()),
        "Invalid artifact filename"
    )

    path = (RESULTS_DIR / filename).resolve()

    require(
        path.parent == RESULTS_DIR.resolve(),
        f"Artifact outside results directory: {filename}"
    )

    require(
        path.is_file(),
        f"Artifact missing: {filename}"
    )

    return path


def verify_hash(path, expected_hash, context):
    actual_hash = sha256(path)

    check_equal(
        actual_hash,
        str(expected_hash).strip().lower(),
        f"{context} SHA256"
    )

    return actual_hash


# ==========================================================
# 3. Load selected batch configuration
# ==========================================================

def load_selection():
    selection = read_json(SELECTION_PATH)

    check_equal(
        selection["status"],
        "SELECTED_FOR_THREAD_BENCHMARK",
        "Batch selection status"
    )

    check_equal(
        int(selection["selected_batch_size"]),
        EXPECTED_BATCH_SIZE,
        "Selected batch size"
    )

    dataset_hash = verify_hash(
        DATASET_PATH,
        selection["source_hashes"]["dataset_sha256"],
        "Original benchmark dataset"
    )

    baseline_hash = verify_hash(
        BASELINE_PATH,
        selection["source_hashes"]["baseline_sha256"],
        "B01 reference predictions"
    )

    print(
        "[PASS] Selected batch configuration, "
        "dataset and baseline verified"
    )

    return selection, dataset_hash, baseline_hash


# ==========================================================
# 4. Load and validate experiment manifest
# ==========================================================

def load_manifest():
    require(
        MANIFEST_PATH.is_file(),
        "CPU-thread experiment manifest missing"
    )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        dtype=str,
        encoding="utf-8-sig"
    )

    missing = (
        set(REQUIRED_MANIFEST_COLUMNS)
        - set(manifest.columns)
    )

    require(
        not missing,
        f"Manifest columns missing: {sorted(missing)}"
    )

    for column in REQUIRED_MANIFEST_COLUMNS:
        require(
            manifest[column].notna().all(),
            f"Manifest contains missing values: {column}"
        )

        require(
            manifest[column].str.strip().ne("").all(),
            f"Manifest contains blank values: {column}"
        )

    check_equal(
        len(manifest),
        4,
        "Manifest experiment count"
    )

    check_equal(
        manifest["run"].tolist(),
        list(EXPECTED_THREADS),
        "Manifest run sequence"
    )

    for column in [
        "experiment_id",
        "metrics_file",
        "predictions_file",
    ]:
        check_equal(
            manifest[column].nunique(),
            4,
            f"Unique manifest {column}"
        )

    for record in manifest.to_dict("records"):
        run = record["run"]

        expected_config = {
            "batch_size": EXPECTED_BATCH_SIZE,
            "cpu_threads": EXPECTED_THREADS[run],
            "max_length": EXPECTED_MAX_LENGTH,
            "review_count": EXPECTED_REVIEW_COUNT,
        }

        for field, expected in expected_config.items():
            check_equal(
                int(record[field]),
                expected,
                f"{run} manifest {field}"
            )

        experiment_id = record["experiment_id"]

        prefix = (
            f"b{EXPECTED_BATCH_SIZE}"
            f"_t{EXPECTED_THREADS[run]}"
            f"_m{EXPECTED_MAX_LENGTH}"
            f"_n{EXPECTED_REVIEW_COUNT}_"
        )

        require(
            experiment_id.startswith(prefix),
            f"{run}: experiment ID configuration mismatch"
        )

        check_equal(
            record["metrics_file"],
            experiment_id + "_metrics.json",
            f"{run} metrics filename"
        )

        check_equal(
            record["predictions_file"],
            experiment_id + "_predictions.csv",
            f"{run} predictions filename"
        )

    print("[PASS] Manifest structure verified")

    return manifest


# ==========================================================
# 5. Load benchmark dataset
# ==========================================================

def load_dataset():
    dataset = pd.read_csv(
        DATASET_PATH,
        dtype={"review_id": str}
    )

    require(
        {"review_id", "comment"}.issubset(dataset.columns),
        "Dataset required columns missing"
    )

    check_equal(
        len(dataset),
        EXPECTED_REVIEW_COUNT,
        "Benchmark dataset row count"
    )

    require(
        dataset["review_id"].notna().all(),
        "Dataset contains missing review IDs"
    )

    require(
        dataset["review_id"].str.strip().ne("").all(),
        "Dataset contains blank review IDs"
    )

    check_equal(
        dataset["review_id"].nunique(),
        EXPECTED_REVIEW_COUNT,
        "Unique dataset review IDs"
    )

    require(
        dataset["comment"].notna().all(),
        "Dataset contains missing comments"
    )

    comments = dataset["comment"].str.strip()

    require(
        comments.ne("").all(),
        "Dataset contains blank comments"
    )

    check_equal(
        comments.nunique(),
        EXPECTED_UNIQUE_TEXTS,
        "Unique benchmark review texts"
    )

    print("[PASS] Benchmark dataset structure verified")

    return dataset


# ==========================================================
# 6. Validate prediction file structure
# ==========================================================

def load_predictions(path, dataset, context):
    predictions = pd.read_csv(
        path,
        dtype={"review_id": str}
    )

    required = {
        "review_id",
        "sentiment_label",
        "model",
        *NUMERIC_PREDICTION_COLUMNS,
    }

    missing = required - set(predictions.columns)

    require(
        not missing,
        f"{context}: missing columns {sorted(missing)}"
    )

    check_equal(
        len(predictions),
        EXPECTED_REVIEW_COUNT,
        f"{context} prediction count"
    )

    require(
        predictions["review_id"].notna().all(),
        f"{context}: missing review IDs"
    )

    check_equal(
        predictions["review_id"].nunique(),
        EXPECTED_REVIEW_COUNT,
        f"{context} unique review IDs"
    )

    check_equal(
        predictions["review_id"].tolist(),
        dataset["review_id"].tolist(),
        f"{context} review ID order"
    )

    require(
        predictions["model"].eq(MODEL_NAME).all(),
        f"{context}: unexpected model"
    )

    require(
        predictions["sentiment_label"]
        .isin(EXPECTED_DISTRIBUTION)
        .all(),
        f"{context}: invalid sentiment label"
    )

    for column in NUMERIC_PREDICTION_COLUMNS:
        predictions[column] = pd.to_numeric(
            predictions[column],
            errors="raise"
        )

    require(
        np.isfinite(
            predictions[
                NUMERIC_PREDICTION_COLUMNS
            ].to_numpy(dtype=float)
        ).all(),
        f"{context}: non-finite prediction values"
    )

    require(
        predictions["sentiment_score"]
        .between(-1, 1)
        .all(),
        f"{context}: sentiment score outside [-1, 1]"
    )

    require(
        predictions["confidence"]
        .between(0, 1)
        .all(),
        f"{context}: confidence outside [0, 1]"
    )

    probabilities = predictions[
        PROBABILITY_COLUMNS
    ].to_numpy(dtype=float)

    require(
        (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all(),
        f"{context}: probabilities outside [0, 1]"
    )

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1,
            atol=0.0002 + FLOAT_EPSILON,
            rtol=0
        ),
        f"{context}: probability sum mismatch"
    )

    require(
        np.allclose(
            predictions["confidence"],
            probabilities.max(axis=1),
            atol=NUMERICAL_TOLERANCE + FLOAT_EPSILON,
            rtol=0
        ),
        f"{context}: confidence mismatch"
    )

    require(
        np.allclose(
            predictions["sentiment_score"],
            probabilities[:, 0] - probabilities[:, 2],
            atol=0.0002 + FLOAT_EPSILON,
            rtol=0
        ),
        f"{context}: sentiment score mismatch"
    )

    distribution = {
        label: int(count)
        for label, count in (
            predictions["sentiment_label"]
            .value_counts()
            .to_dict()
            .items()
        )
    }

    check_equal(
        distribution,
        EXPECTED_DISTRIBUTION,
        f"{context} sentiment distribution"
    )

    return predictions


# ==========================================================
# 7. Compare predictions against B01
# ==========================================================

def compare_predictions(predictions, baseline, run):
    matching_labels = int(
        (
            predictions["sentiment_label"].to_numpy()
            ==
            baseline["sentiment_label"].to_numpy()
        ).sum()
    )

    agreement = (
        matching_labels / EXPECTED_REVIEW_COUNT * 100
    )

    check_equal(
        matching_labels,
        EXPECTED_REVIEW_COUNT,
        f"{run} matching sentiment labels"
    )

    numerical_details = {}
    maximum_difference = 0.0
    total_violations = 0

    for column in NUMERIC_PREDICTION_COLUMNS:
        differences = np.abs(
            predictions[column].to_numpy(dtype=float)
            -
            baseline[column].to_numpy(dtype=float)
        )

        max_difference = float(differences.max())
        mean_difference = float(differences.mean())

        violations = int(
            (
                differences
                > NUMERICAL_TOLERANCE + FLOAT_EPSILON
            ).sum()
        )

        require(
            violations == 0,
            (
                f"{run}: numerical consistency failed "
                f"for {column}; violations={violations}, "
                f"maximum difference={max_difference}"
            )
        )

        maximum_difference = max(
            maximum_difference,
            max_difference
        )

        total_violations += violations

        numerical_details[column] = {
            "maximum_absolute_difference": max_difference,
            "mean_absolute_difference": mean_difference,
            "tolerance_violations": violations,
        }

    return {
        "matching_labels": matching_labels,
        "label_agreement_percent": agreement,
        "maximum_numerical_difference": maximum_difference,
        "total_tolerance_violations": total_violations,
        "numerical_details": numerical_details,
    }


# ==========================================================
# 8. Validate controlled experiment configuration
# ==========================================================

def validate_configuration(
    metrics,
    run,
    threads,
    dataset_hash
):
    check_equal(
        metrics["status"],
        "completed",
        f"{run} experiment status"
    )

    check_equal(
        str(metrics["sample_sha256"]).lower(),
        dataset_hash,
        f"{run} dataset SHA256"
    )

    config = metrics["configuration"]

    expected = {
        "batch_size": EXPECTED_BATCH_SIZE,
        "cpu_threads": threads,
        "actual_torch_threads": threads,
        "max_length": EXPECTED_MAX_LENGTH,
        "offline": True,
        "review_count": EXPECTED_REVIEW_COUNT,
        "unique_review_texts": EXPECTED_UNIQUE_TEXTS,
        "warmup_reviews": EXPECTED_WARMUP,
    }

    for key, expected_value in expected.items():
        check_equal(
            config.get(key),
            expected_value,
            f"{run} configuration.{key}"
        )

    return config


# ==========================================================
# 9. Extract and validate performance
# ==========================================================

def extract_performance(metrics, run):
    performance = metrics["performance"]

    required_fields = [
        "inference_seconds",
        "reviews_per_second",
        "average_batch_latency_seconds",
        "p95_batch_latency_seconds",
        "maximum_batch_latency_seconds",
    ]

    values = {}

    for field in required_fields:
        value = finite_number(
            performance[field],
            f"{run}.{field}"
        )

        require(
            value > 0,
            f"{run}.{field}: must be positive"
        )

        values[field] = value

    duration = values["inference_seconds"]
    throughput = values["reviews_per_second"]

    require(
        np.isclose(
            throughput,
            EXPECTED_REVIEW_COUNT / duration,
            rtol=0.0001,
            atol=0
        ),
        f"{run}: throughput and duration mismatch"
    )

    average = values["average_batch_latency_seconds"]
    p95 = values["p95_batch_latency_seconds"]
    maximum = values["maximum_batch_latency_seconds"]

    require(
        maximum >= average,
        f"{run}: maximum latency below average"
    )

    require(
        maximum >= p95,
        f"{run}: maximum latency below P95"
    )

    for field in [
        "model_loading_seconds",
        "warmup_seconds"
    ]:
        raw = performance.get(field)

        if raw is None:
            values[field] = None

        else:
            value = finite_number(
                raw,
                f"{run}.{field}"
            )

            require(
                value >= 0,
                f"{run}.{field}: negative duration"
            )

            values[field] = value

    return values


# ==========================================================
# 10. Extract CPU utilization when available
# ==========================================================

def flatten_dictionary(data, prefix=""):
    result = {}

    for key, value in data.items():
        name = (
            f"{prefix}.{key}"
            if prefix
            else str(key)
        )

        if isinstance(value, dict):
            result.update(
                flatten_dictionary(value, name)
            )

        else:
            result[name] = value

    return result


def extract_normalized_cpu(resources, run):
    flattened = flatten_dictionary(resources)

    candidates = []

    for path, value in flattened.items():
        name = path.lower()

        if (
            "inference" in name
            and "process" in name
            and "cpu" in name
            and "normalized" in name
            and (
                "average" in name
                or "mean" in name
                or "avg" in name
            )
        ):
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                candidates.append(
                    (path, float(value))
                )

    if len(candidates) != 1:
        return {
            "value": None,
            "source_field": None,
            "status": (
                "REQUIRES_FIELD_MAPPING_IN_SECTION_H"
            ),
            "candidate_fields": [
                path for path, _ in candidates
            ],
        }

    path, value = candidates[0]

    require(
        math.isfinite(value) and 0 <= value <= 100,
        f"{run}: invalid normalized CPU utilization"
    )

    return {
        "value": value,
        "source_field": path,
        "status": "CANDIDATE_FIELD_IDENTIFIED",
        "candidate_fields": [path],
    }


# ==========================================================
# 11. Validate resource measurements
# ==========================================================

def extract_resources(metrics, run):
    resources = metrics["resources"]

    initial = finite_number(
        resources["initial_available_ram_gb"],
        f"{run} initial available RAM"
    )

    peak = finite_number(
        resources["peak_observed_process_rss_mb"],
        f"{run} peak process RSS"
    )

    minimum = finite_number(
        resources["minimum_observed_available_ram_gb"],
        f"{run} minimum available RAM"
    )

    require(
        initial >= MIN_START_RAM_GIB,
        f"{run}: startup RAM threshold failed"
    )

    require(
        peak > 0,
        f"{run}: invalid peak process memory"
    )

    require(
        minimum >= MIN_RUNTIME_RAM_GIB,
        f"{run}: runtime RAM threshold failed"
    )

    cpu = extract_normalized_cpu(resources, run)

    return {
        "initial_available_ram_gib": initial,
        "peak_process_ram_mib": peak,
        "minimum_available_ram_gib": minimum,

        "runtime_memory_headroom_gib": (
            minimum - MIN_RUNTIME_RAM_GIB
        ),

        "normalized_inference_cpu_percent": cpu["value"],
        "cpu_source_field": cpu["source_field"],
        "cpu_mapping_status": cpu["status"],
        "cpu_candidate_fields": cpu["candidate_fields"],
        "raw_resources": resources,
    }


# ==========================================================
# 12. Process one registered experiment
# ==========================================================

def process_experiment(
    record,
    dataset,
    baseline,
    dataset_hash
):
    run = record["run"]
    threads = EXPECTED_THREADS[run]
    experiment_id = record["experiment_id"]

    metrics_path = safe_artifact_path(
        record["metrics_file"]
    )

    predictions_path = safe_artifact_path(
        record["predictions_file"]
    )

    metrics_hash = verify_hash(
        metrics_path,
        record["metrics_sha256"],
        f"{run} metrics"
    )

    predictions_hash = verify_hash(
        predictions_path,
        record["predictions_sha256"],
        f"{run} predictions"
    )

    metrics = read_json(metrics_path)

    config = validate_configuration(
        metrics,
        run,
        threads,
        dataset_hash
    )

    performance = extract_performance(metrics, run)
    resources = extract_resources(metrics, run)

    predictions = load_predictions(
        predictions_path,
        dataset,
        run
    )

    consistency = compare_predictions(
        predictions,
        baseline,
        run
    )

    throughput = performance["reviews_per_second"]
    duration = performance["inference_seconds"]

    distribution = (
        predictions["sentiment_label"]
        .value_counts()
        .to_dict()
    )

    result = {
        "run": run,
        "experiment_id": experiment_id,
        "batch_size": config["batch_size"],
        "cpu_threads": threads,

        "actual_torch_threads": (
            config["actual_torch_threads"]
        ),

        "max_length": config["max_length"],
        "review_count": config["review_count"],

        "unique_review_texts": (
            config["unique_review_texts"]
        ),

        "warmup_reviews": config["warmup_reviews"],
        "offline": config["offline"],

        "model_loading_seconds": (
            performance["model_loading_seconds"]
        ),

        "warmup_seconds": performance["warmup_seconds"],
        "inference_seconds": duration,
        "reviews_per_second": throughput,
        "reviews_per_minute": throughput * 60,
        "reviews_per_hour": throughput * 3600,

        "reviews_per_second_per_thread": (
            throughput / threads
        ),

        "amortized_review_time_ms": (
            duration / EXPECTED_REVIEW_COUNT * 1000
        ),

        "average_batch_latency_ms": (
            performance["average_batch_latency_seconds"]
            * 1000
        ),

        "p95_batch_latency_ms": (
            performance["p95_batch_latency_seconds"]
            * 1000
        ),

        "maximum_batch_latency_ms": (
            performance["maximum_batch_latency_seconds"]
            * 1000
        ),

        "initial_available_ram_gib": (
            resources["initial_available_ram_gib"]
        ),

        "peak_process_ram_mib": (
            resources["peak_process_ram_mib"]
        ),

        "minimum_available_ram_gib": (
            resources["minimum_available_ram_gib"]
        ),

        "runtime_memory_headroom_gib": (
            resources["runtime_memory_headroom_gib"]
        ),

        "normalized_inference_cpu_percent": (
            resources["normalized_inference_cpu_percent"]
        ),

        "cpu_source_field": resources["cpu_source_field"],

        "cpu_mapping_status": (
            resources["cpu_mapping_status"]
        ),

        "matching_labels": consistency["matching_labels"],

        "label_agreement_percent": (
            consistency["label_agreement_percent"]
        ),

        "maximum_numerical_difference": (
            consistency["maximum_numerical_difference"]
        ),

        "total_tolerance_violations": (
            consistency["total_tolerance_violations"]
        ),

        "average_confidence_percent": float(
            predictions["confidence"].mean() * 100
        ),

        "positive_reviews": int(
            distribution.get("positive", 0)
        ),

        "negative_reviews": int(
            distribution.get("negative", 0)
        ),

        "neutral_reviews": int(
            distribution.get("neutral", 0)
        ),

        "validation_status": "PASS",
    }

    for volume in TARGET_VOLUMES:
        result[
            f"estimated_{volume}_inference_minutes"
        ] = volume / throughput / 60

    provenance = {
        "run": run,
        "experiment_id": experiment_id,
        "metrics_file": metrics_path.name,
        "predictions_file": predictions_path.name,
        "metrics_sha256": metrics_hash,
        "predictions_sha256": predictions_hash,
        "registered_at_utc": record["registered_at_utc"],
    }

    details = {
        "run": run,
        "prediction_consistency": consistency,

        "cpu_candidate_fields": (
            resources["cpu_candidate_fields"]
        ),

        "raw_resources": resources["raw_resources"],
        "raw_performance": metrics["performance"],
        "hardware": metrics.get("hardware"),
        "software": metrics.get("software"),
    }

    print(
        f"[PASS] {run}: "
        f"{threads} threads | "
        f"{throughput:.4f} reviews/sec | "
        f"{consistency['label_agreement_percent']:.2f}% "
        "label agreement"
    )

    return result, provenance, details


# ==========================================================
# 13. Calculate CPU-thread scaling
# ==========================================================

def calculate_scaling(records):
    records = sorted(
        records,
        key=lambda record: record["cpu_threads"]
    )

    reference = records[0]

    reference_throughput = reference["reviews_per_second"]
    reference_duration = reference["inference_seconds"]
    reference_threads = reference["cpu_threads"]
    reference_peak_ram = reference["peak_process_ram_mib"]

    previous = None

    for record in records:
        throughput = record["reviews_per_second"]
        threads = record["cpu_threads"]

        speedup = throughput / reference_throughput

        record["speedup_vs_t01"] = speedup

        record["throughput_gain_vs_t01_percent"] = (
            (speedup - 1) * 100
        )

        record["runtime_reduction_vs_t01_percent"] = (
            (
                1
                - record["inference_seconds"]
                / reference_duration
            ) * 100
        )

        record["scaling_efficiency_vs_t01_percent"] = (
            speedup
            / (threads / reference_threads)
            * 100
        )

        record["peak_ram_change_vs_t01_mib"] = (
            record["peak_process_ram_mib"]
            - reference_peak_ram
        )

        record["peak_ram_change_vs_t01_percent"] = (
            (
                record["peak_process_ram_mib"]
                / reference_peak_ram
                - 1
            ) * 100
        )

        record["estimated_200k_minutes_saved_vs_t01"] = (
            reference["estimated_200000_inference_minutes"]
            -
            record["estimated_200000_inference_minutes"]
        )

        if previous is None:
            record["previous_run"] = None

            record[
                "incremental_throughput_gain_percent"
            ] = None

            record[
                "incremental_scaling_efficiency_percent"
            ] = None

        else:
            previous_speed = previous["reviews_per_second"]

            incremental_speedup = (
                throughput / previous_speed
            )

            record["previous_run"] = previous["run"]

            record[
                "incremental_throughput_gain_percent"
            ] = (
                incremental_speedup - 1
            ) * 100

            record[
                "incremental_scaling_efficiency_percent"
            ] = (
                incremental_speedup
                / (threads / previous["cpu_threads"])
                * 100
            )

        previous = record

    ranked = sorted(
        records,
        key=lambda record: record["reviews_per_second"],
        reverse=True
    )

    for rank, record in enumerate(ranked, start=1):
        record["throughput_rank"] = rank

    return records


# ==========================================================
# 14. Build consolidated summary
# ==========================================================

def build_summary(
    records,
    provenance,
    details,
    dataset_hash,
    baseline_hash
):
    fastest = max(
        records,
        key=lambda row: row["reviews_per_second"]
    )

    lowest_memory = min(
        records,
        key=lambda row: row["peak_process_ram_mib"]
    )

    lowest_latency = min(
        records,
        key=lambda row: row["p95_batch_latency_ms"]
    )

    best_per_thread = max(
        records,
        key=lambda row: row[
            "reviews_per_second_per_thread"
        ]
    )

    return {
        "project": "InsightFlow AI",

        "report_type": (
            "CPU-thread benchmark consolidation"
        ),

        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "model": MODEL_NAME,
        "device": "cpu",

        "dataset": {
            "sha256": dataset_hash,
            "review_count": EXPECTED_REVIEW_COUNT,
            "unique_review_texts": EXPECTED_UNIQUE_TEXTS,

            "repeated_review_texts": (
                EXPECTED_REVIEW_COUNT
                - EXPECTED_UNIQUE_TEXTS
            ),

            "duplicate_text_rate_percent": (
                (
                    1
                    - EXPECTED_UNIQUE_TEXTS
                    / EXPECTED_REVIEW_COUNT
                ) * 100
            ),
        },

        "controlled_configuration": {
            "batch_size": EXPECTED_BATCH_SIZE,
            "cpu_thread_candidates": [2, 4, 6, 8],
            "max_length": EXPECTED_MAX_LENGTH,
            "warmup_reviews": EXPECTED_WARMUP,
            "offline": True,
            "caching": False,
            "baseline_experiment": BASELINE_ID,
        },

        "validation": {
            "status": "PASS",
            "verified_experiments": len(records),

            "verified_artifact_hashes": (
                len(provenance) * 2
            ),

            "total_timed_predictions": sum(
                row["review_count"]
                for row in records
            ),

            "minimum_label_agreement_percent": min(
                row["label_agreement_percent"]
                for row in records
            ),

            "maximum_numerical_difference": max(
                row["maximum_numerical_difference"]
                for row in records
            ),

            "numerical_tolerance": NUMERICAL_TOLERANCE,

            "total_tolerance_violations": sum(
                row["total_tolerance_violations"]
                for row in records
            ),

            "minimum_startup_ram_gib": MIN_START_RAM_GIB,

            "minimum_runtime_ram_gib": MIN_RUNTIME_RAM_GIB,

            "lowest_observed_available_ram_gib": min(
                row["minimum_available_ram_gib"]
                for row in records
            ),
        },

        "observed_leaders": {
            "highest_throughput": {
                "run": fastest["run"],
                "cpu_threads": fastest["cpu_threads"],

                "reviews_per_second": (
                    fastest["reviews_per_second"]
                ),
            },

            "lowest_peak_memory": {
                "run": lowest_memory["run"],

                "cpu_threads": (
                    lowest_memory["cpu_threads"]
                ),

                "peak_process_ram_mib": (
                    lowest_memory["peak_process_ram_mib"]
                ),
            },

            "lowest_p95_latency": {
                "run": lowest_latency["run"],

                "cpu_threads": (
                    lowest_latency["cpu_threads"]
                ),

                "p95_batch_latency_ms": (
                    lowest_latency["p95_batch_latency_ms"]
                ),
            },

            "highest_throughput_per_thread": {
                "run": best_per_thread["run"],

                "cpu_threads": (
                    best_per_thread["cpu_threads"]
                ),

                "reviews_per_second_per_thread": (
                    best_per_thread[
                        "reviews_per_second_per_thread"
                    ]
                ),
            },
        },

        "cpu_utilization": {
            "status": "PENDING_SECTION_H_VERIFICATION",

            "candidate_values_identified": sum(
                row[
                    "normalized_inference_cpu_percent"
                ] is not None
                for row in records
            ),

            "raw_resource_measurements_preserved": True,
        },

        "production_selection": {
            "status": "PENDING_REPEATABILITY",
            "selected_cpu_threads": None,

            "reason": (
                "Initial single-run measurements are "
                "insufficient for final production selection."
            ),
        },

        "source_hashes": {
            "manifest_sha256": sha256(MANIFEST_PATH),

            "batch_selection_sha256": (
                sha256(SELECTION_PATH)
            ),

            "dataset_sha256": dataset_hash,
            "baseline_sha256": baseline_hash,
        },

        "source_artifacts": provenance,
        "experiments": records,
        "experiment_details": details,

        "limitations": [
            "Only one initial timed run per thread configuration.",
            "Benchmark contains 1000 review records.",
            "Only 219 unique review texts in the sample.",
            "Label agreement measures consistency, not accuracy.",
            "Runtime projections exclude production overhead.",
            "Exact-text caching was not used during inference.",
            "Memory measurements are sampled observations.",
            "CPU field semantics require Section H verification.",
            "Sustained thermal and resource stability remain untested.",
            "Final production thread selection remains pending.",
        ],
    }


# ==========================================================
# 15. Generate Markdown engineering report
# ==========================================================

def build_markdown(summary):
    records = summary["experiments"]

    leader = summary[
        "observed_leaders"
    ]["highest_throughput"]

    lines = [
        "# InsightFlow AI",
        "",
        "## CPU-Thread Benchmark Consolidation",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        "### 1. Experimental configuration",
        "",
        f"- Model: {MODEL_NAME}",
        "- Device: CPU",
        "- Batch size: 8",
        "- CPU threads: 2, 4, 6, 8",
        "- Reviews per experiment: 1,000",
        "- Unique review texts: 219",
        "- Maximum token length: 128",
        "- Warm-up reviews: 8",
        "- Offline execution: Yes",
        "- Exact-text caching: Disabled",
        "",
        "### 2. Performance comparison",
        "",
        "| Run | Threads | Inference (s) | Reviews/sec | "
        "P95 latency (ms) | Peak RAM (MiB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in records:
        lines.append(
            f"| {row['run']} "
            f"| {row['cpu_threads']} "
            f"| {row['inference_seconds']:.4f} "
            f"| {row['reviews_per_second']:.4f} "
            f"| {row['p95_batch_latency_ms']:.2f} "
            f"| {row['peak_process_ram_mib']:.2f} |"
        )

    lines.extend([
        "",
        "### 3. CPU-thread scaling",
        "",
        "| Run | Speedup vs T01 | Throughput gain (%) | "
        "Scaling efficiency (%) | Reviews/sec/thread |",
        "|---|---:|---:|---:|---:|",
    ])

    for row in records:
        lines.append(
            f"| {row['run']} "
            f"| {row['speedup_vs_t01']:.4f}x "
            f"| {row['throughput_gain_vs_t01_percent']:.2f} "
            f"| {row['scaling_efficiency_vs_t01_percent']:.2f} "
            f"| {row['reviews_per_second_per_thread']:.4f} |"
        )

    lines.extend([
        "",
        "### 4. Memory and prediction validation",
        "",
        "| Run | Minimum RAM (GiB) | Label agreement (%) | "
        "Maximum numerical difference | Status |",
        "|---|---:|---:|---:|---|",
    ])

    for row in records:
        lines.append(
            f"| {row['run']} "
            f"| {row['minimum_available_ram_gib']:.3f} "
            f"| {row['label_agreement_percent']:.2f} "
            f"| {row['maximum_numerical_difference']:.8f} "
            f"| {row['validation_status']} |"
        )

    lines.extend([
        "",
        "### 5. Large-scale inference projections",
        "",
        "| Run | 100k reviews (min) | 200k reviews (min) | "
        "300k reviews (min) |",
        "|---|---:|---:|---:|",
    ])

    for row in records:
        lines.append(
            f"| {row['run']} "
            f"| {row['estimated_100000_inference_minutes']:.2f} "
            f"| {row['estimated_200000_inference_minutes']:.2f} "
            f"| {row['estimated_300000_inference_minutes']:.2f} |"
        )

    lines.extend([
        "",
        "### 6. Observed throughput leader",
        "",
        f"- Experiment: {leader['run']}",
        f"- CPU threads: {leader['cpu_threads']}",
        f"- Throughput: {leader['reviews_per_second']:.4f} reviews/sec",
        "",
        "This is an observed single-run leader, "
        "not a final production selection.",
        "",
        "### 7. Validation summary",
        "",
        "- Verified experiments: 4",
        "- Verified artifact hashes: 8",
        "- Total timed predictions: 4,000",
        "- Label agreement: 100%",
        "- Numerical tolerance: 0.0001",
        "- Validation status: PASS",
        "",
        "### 8. Limitations",
        "",
    ])

    for limitation in summary["limitations"]:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "### 9. Next steps",
        "",
        "- Analyze throughput and CPU utilization.",
        "- Perform repeatability and resource stability testing.",
        "- Select the final production CPU-thread configuration.",
        "",
        "Production selection status: PENDING_REPEATABILITY",
        "",
    ])

    return "\n".join(lines)


# ==========================================================
# 16. Write consolidated report artifacts
# ==========================================================

def write_reports(records, summary):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        OUTPUT_DIR / "cpu_thread_comparison.csv"
    )

    json_path = (
        OUTPUT_DIR / "cpu_thread_summary.json"
    )

    markdown_path = (
        OUTPUT_DIR / "cpu_thread_report.md"
    )

    dataframe = pd.DataFrame(records)

    csv_temp = csv_path.with_suffix(".csv.tmp")
    json_temp = json_path.with_suffix(".json.tmp")
    markdown_temp = markdown_path.with_suffix(".md.tmp")

    dataframe.to_csv(
        csv_temp,
        index=False,
        encoding="utf-8"
    )

    json_temp.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    markdown_temp.write_text(
        build_markdown(summary),
        encoding="utf-8"
    )

    csv_temp.replace(csv_path)
    json_temp.replace(json_path)
    markdown_temp.replace(markdown_path)

    return csv_path, json_path, markdown_path


# ==========================================================
# 17. Main consolidation workflow
# ==========================================================

def main():
    print("=" * 75)

    print(
        "INSIGHTFLOW AI - CPU-THREAD "
        "BENCHMARK CONSOLIDATION"
    )

    print("=" * 75)

    selection, dataset_hash, baseline_hash = load_selection()

    manifest = load_manifest()
    dataset = load_dataset()

    baseline = load_predictions(
        BASELINE_PATH,
        dataset,
        "B01 baseline"
    )

    print("[PASS] B01 reference predictions verified")

    records = []
    provenance = []
    details = []

    for record in manifest.to_dict("records"):
        result, source, detail = process_experiment(
            record,
            dataset,
            baseline,
            dataset_hash
        )

        records.append(result)
        provenance.append(source)
        details.append(detail)

    records = calculate_scaling(records)

    print("[PASS] CPU-thread scaling calculated")

    summary = build_summary(
        records,
        provenance,
        details,
        dataset_hash,
        baseline_hash
    )

    output_paths = write_reports(
        records,
        summary
    )

    print("\nGENERATED ARTIFACTS")

    for path in output_paths:
        print(
            f"[PASS] {path.name} "
            f"({path.stat().st_size:,} bytes)"
        )

    print("\nCONSOLIDATED PERFORMANCE")

    dataframe = pd.DataFrame(records)

    print(
        dataframe[
            [
                "run",
                "cpu_threads",
                "inference_seconds",
                "reviews_per_second",
                "speedup_vs_t01",
                "peak_process_ram_mib",
                "label_agreement_percent",
                "estimated_200000_inference_minutes",
            ]
        ].to_string(index=False)
    )

    print("\nOBSERVED THROUGHPUT LEADER")

    print(
        json.dumps(
            summary["observed_leaders"][
                "highest_throughput"
            ],
            indent=2
        )
    )

    print("\nVALIDATION SUMMARY")

    print(
        json.dumps(
            summary["validation"],
            indent=2
        )
    )

    print("\n" + "=" * 75)

    print("ALL CPU-THREAD CONSOLIDATION CHECKS PASSED")

    print(
        "PRODUCTION SELECTION: "
        "PENDING REPEATABILITY"
    )

    print("=" * 75)


# ==========================================================
# 18. Script entry point
# ==========================================================

if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print(
            f"\n[FAIL] Consolidation failed: {error}"
        )

        raise
