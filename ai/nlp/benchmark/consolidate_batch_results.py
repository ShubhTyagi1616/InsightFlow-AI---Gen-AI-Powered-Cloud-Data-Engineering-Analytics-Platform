
"""
InsightFlow AI - Batch Size Benchmark Consolidation

Consolidates the four verified CPU sentiment inference
experiments into reproducible analytical reports.

No model inference or external API calls are performed.
"""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import numpy as np
import pandas as pd


# ==========================================================
# 1. PATH CONFIGURATION
# ==========================================================

BENCHMARK_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BENCHMARK_DIR / "results"
REPORTS_DIR = BENCHMARK_DIR / "reports"

DATASET_PATH = (
    BENCHMARK_DIR
    / "data"
    / "benchmark_reviews_1000.csv"
)

CSV_OUTPUT = REPORTS_DIR / "batch_size_comparison.csv"

JSON_OUTPUT = REPORTS_DIR / "batch_size_summary.json"

MARKDOWN_OUTPUT = REPORTS_DIR / "batch_size_report.md"


# ==========================================================
# 2. VERIFIED EXPERIMENT CONFIGURATION
# ==========================================================

EXPERIMENTS = {
    "B01": {
        "batch_size": 2,
        "experiment_id":
            "b2_t4_m128_n1000_20261220T060154960142Z"
    },
    "B02": {
        "batch_size": 4,
        "experiment_id":
            "b4_t4_m128_n1000_20261220T061149842114Z"
    },
    "B03": {
        "batch_size": 8,
        "experiment_id":
            "b8_t4_m128_n1000_20261220T063844398929Z"
    },
    "B04": {
        "batch_size": 16,
        "experiment_id":
            "b16_t4_m128_n1000_20261220T120316390668Z"
    }
}

EXPECTED_DATASET_HASH = (
    "a63c3afb449c4649f857e61fb7b0f01bc"
    "4eb1a149cb07aab6c16243a28a288c5"
)

EXPECTED_REVIEW_COUNT = 1000

EXPECTED_UNIQUE_TEXTS = 219

TARGET_REVIEWS = 200000

CPU_THREADS = 4

MAX_LENGTH = 128

MIN_RUNTIME_RAM_GIB = 0.75

NUMERICAL_TOLERANCE = 0.0001 + 1e-12

MODEL_NAME = (
    "cardiffnlp/twitter-xlm-roberta-base-sentiment"
)

NUMERIC_COLUMNS = [
    "sentiment_score",
    "confidence",
    "positive_probability",
    "neutral_probability",
    "negative_probability"
]

VALID_LABELS = {
    "positive",
    "neutral",
    "negative"
}


# ==========================================================
# 3. VALIDATION HELPERS
# ==========================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


# ==========================================================
# 4. VERIFY ORIGINAL BENCHMARK DATASET
# ==========================================================

def verify_dataset():

    require(
        DATASET_PATH.is_file(),
        "Benchmark dataset missing."
    )

    dataset_hash = sha256_file(DATASET_PATH)

    require(
        dataset_hash == EXPECTED_DATASET_HASH,
        "Benchmark dataset SHA256 mismatch."
    )

    dataset = pd.read_csv(
        DATASET_PATH,
        dtype={"review_id": str}
    )

    require(
        len(dataset) == EXPECTED_REVIEW_COUNT,
        "Unexpected dataset row count."
    )

    require(
        dataset["review_id"].notna().all(),
        "Missing review IDs."
    )

    require(
        dataset["review_id"].nunique()
        == EXPECTED_REVIEW_COUNT,
        "Duplicate review IDs detected."
    )

    require(
        dataset["comment"].notna().all(),
        "Missing review text."
    )

    comments = dataset["comment"].str.strip()

    require(
        comments.ne("").all(),
        "Blank review text detected."
    )

    require(
        comments.nunique() == EXPECTED_UNIQUE_TEXTS,
        "Unexpected unique review text count."
    )

    print("[PASS] Original dataset integrity verified")

    return dataset, dataset_hash


# ==========================================================
# 5. LOAD VERIFIED EXPERIMENTS
# ==========================================================

def load_experiment(name, definition, dataset_hash):

    experiment_id = definition["experiment_id"]

    metrics_path = RESULTS_DIR / (
        experiment_id + "_metrics.json"
    )

    predictions_path = RESULTS_DIR / (
        experiment_id + "_predictions.csv"
    )

    metrics = read_json(metrics_path)

    require(
        predictions_path.is_file(),
        f"{name}: predictions file missing."
    )

    predictions = pd.read_csv(
        predictions_path,
        dtype={"review_id": str}
    )

    require(
        metrics["status"] == "completed",
        f"{name}: experiment incomplete."
    )

    require(
        metrics["sample_sha256"] == dataset_hash,
        f"{name}: dataset hash mismatch."
    )

    expected_config = {
        "batch_size": definition["batch_size"],
        "cpu_threads": CPU_THREADS,
        "actual_torch_threads": CPU_THREADS,
        "max_length": MAX_LENGTH,
        "review_count": EXPECTED_REVIEW_COUNT,
        "unique_review_texts": EXPECTED_UNIQUE_TEXTS,
        "warmup_reviews": 8,
        "offline": True
    }

    configuration = metrics["configuration"]

    for key, expected in expected_config.items():

        require(
            configuration.get(key) == expected,
            f"{name}: configuration mismatch: {key}"
        )

    return {
        "name": name,
        "experiment_id": experiment_id,
        "batch_size": definition["batch_size"],
        "metrics": metrics,
        "predictions": predictions,
        "metrics_sha256": sha256_file(metrics_path),
        "predictions_sha256": sha256_file(
            predictions_path
        )
    }


# ==========================================================
# 6. VALIDATE PREDICTIONS
# ==========================================================

def validate_predictions(experiment, dataset):

    name = experiment["name"]

    predictions = experiment["predictions"]

    require(
        len(predictions) == EXPECTED_REVIEW_COUNT,
        f"{name}: incorrect prediction count."
    )

    require(
        predictions["review_id"].tolist()
        == dataset["review_id"].tolist(),
        f"{name}: review IDs or order mismatch."
    )

    require(
        predictions["sentiment_label"]
        .isin(VALID_LABELS).all(),
        f"{name}: invalid sentiment labels."
    )

    values = predictions[NUMERIC_COLUMNS].to_numpy()

    require(
        np.isfinite(values).all(),
        f"{name}: non-finite prediction values."
    )

    require(
        predictions["sentiment_score"]
        .between(-1, 1).all(),
        f"{name}: invalid sentiment score."
    )

    require(
        predictions["confidence"]
        .between(0, 1).all(),
        f"{name}: invalid confidence."
    )

    probabilities = predictions[
        [
            "positive_probability",
            "neutral_probability",
            "negative_probability"
        ]
    ].to_numpy()

    require(
        ((probabilities >= 0) &
         (probabilities <= 1)).all(),
        f"{name}: invalid probabilities."
    )

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1,
            atol=0.0002,
            rtol=0
        ),
        f"{name}: probability sum mismatch."
    )

    require(
        np.allclose(
            predictions["confidence"],
            probabilities.max(axis=1),
            atol=NUMERICAL_TOLERANCE,
            rtol=0
        ),
        f"{name}: confidence mismatch."
    )

    require(
        np.allclose(
            predictions["sentiment_score"],
            probabilities[:, 0] -
            probabilities[:, 2],
            atol=0.0002 + 1e-12,
            rtol=0
        ),
        f"{name}: sentiment score mismatch."
    )

    require(
        "model" in predictions.columns,
        f"{name}: model identifier missing."
    )

    require(
        predictions["model"].eq(MODEL_NAME).all(),
        f"{name}: unexpected model identifier."
    )

    print(f"[PASS] {name} predictions verified")


# ==========================================================
# 7. BUILD COMPARISON DATASET
# ==========================================================

def build_comparison(experiments):

    baseline = experiments[0]

    baseline_predictions = baseline["predictions"]

    baseline_speed = baseline["metrics"][
        "performance"
    ]["reviews_per_second"]

    baseline_duration = baseline["metrics"][
        "performance"
    ]["inference_seconds"]

    rows = []

    previous_speed = None

    for experiment in experiments:

        name = experiment["name"]

        predictions = experiment["predictions"]

        metrics = experiment["metrics"]

        performance = metrics["performance"]

        resources = metrics["resources"]

        inference_resources = resources["inference"]

        batch_size = experiment["batch_size"]

        speed = performance["reviews_per_second"]

        duration = performance["inference_seconds"]

        peak_ram = resources[
            "peak_observed_process_rss_mb"
        ]

        min_ram = resources[
            "minimum_observed_available_ram_gb"
        ]

        require(
            np.isfinite(
                [speed, duration, peak_ram, min_ram]
            ).all(),
            f"{name}: invalid resource measurements."
        )

        require(
            speed > 0 and duration > 0 and peak_ram > 0,
            f"{name}: invalid performance measurements."
        )

        require(
            np.isclose(
                speed,
                EXPECTED_REVIEW_COUNT / duration,
                rtol=0.0001
            ),
            f"{name}: throughput mismatch."
        )

        require(
            min_ram >= MIN_RUNTIME_RAM_GIB,
            f"{name}: runtime memory threshold failed."
        )

        matching_labels = int(
            (
                predictions["sentiment_label"]
                .to_numpy()
                ==
                baseline_predictions["sentiment_label"]
                .to_numpy()
            ).sum()
        )

        agreement = (
            matching_labels
            / EXPECTED_REVIEW_COUNT
            * 100
        )

        require(
            agreement == 100,
            f"{name}: label consistency failed."
        )

        differences = np.abs(
            predictions[NUMERIC_COLUMNS].to_numpy()
            -
            baseline_predictions[
                NUMERIC_COLUMNS
            ].to_numpy()
        )

        max_difference = float(differences.max())

        require(
            max_difference <= NUMERICAL_TOLERANCE,
            f"{name}: numerical consistency failed."
        )

        distribution = predictions[
            "sentiment_label"
        ].value_counts()

        incremental_gain = (
            0.0
            if previous_speed is None
            else (speed / previous_speed - 1) * 100
        )

        row = {
            "experiment": name,

            "experiment_id":
                experiment["experiment_id"],

            "batch_size": batch_size,

            "cpu_threads": CPU_THREADS,

            "max_length": MAX_LENGTH,

            "review_count": EXPECTED_REVIEW_COUNT,

            "unique_review_texts":
                EXPECTED_UNIQUE_TEXTS,

            "timed_batches":
                (EXPECTED_REVIEW_COUNT + batch_size - 1)
                // batch_size,

            "model_loading_seconds":
                performance["model_loading_seconds"],

            "warmup_seconds":
                performance["warmup_seconds"],

            "inference_seconds": duration,

            "reviews_per_second": speed,

            "reviews_per_minute":
                round(speed * 60, 4),

            "reviews_per_hour":
                round(speed * 3600, 4),

            "average_batch_latency_ms":
                round(
                    performance[
                        "average_batch_latency_seconds"
                    ] * 1000,
                    4
                ),

            "p95_batch_latency_ms":
                round(
                    performance[
                        "p95_batch_latency_seconds"
                    ] * 1000,
                    4
                ),

            "maximum_batch_latency_ms":
                round(
                    performance[
                        "maximum_batch_latency_seconds"
                    ] * 1000,
                    4
                ),

            "initial_available_ram_gib":
                resources["initial_available_ram_gb"],

            "peak_process_ram_mib": peak_ram,

            "minimum_available_ram_gib": min_ram,

            "runtime_memory_headroom_gib":
                round(
                    min_ram - MIN_RUNTIME_RAM_GIB,
                    4
                ),

            "average_system_cpu_percent":
                inference_resources[
                    "average_system_cpu_percent"
                ],

            "normalized_process_cpu_percent":
                inference_resources[
                    "normalized_process_cpu_percent"
                ],

            "matching_labels": matching_labels,

            "label_agreement_percent": agreement,

            "maximum_numerical_difference":
                round(max_difference, 8),

            "average_confidence_percent":
                round(
                    predictions["confidence"].mean()
                    * 100,
                    4
                ),

            "positive_reviews":
                int(distribution.get("positive", 0)),

            "negative_reviews":
                int(distribution.get("negative", 0)),

            "neutral_reviews":
                int(distribution.get("neutral", 0)),

            "speedup_vs_baseline":
                round(speed / baseline_speed, 6),

            "throughput_gain_vs_baseline_percent":
                round(
                    (speed / baseline_speed - 1) * 100,
                    4
                ),

            "incremental_throughput_gain_percent":
                round(incremental_gain, 4),

            "runtime_reduction_vs_baseline_percent":
                round(
                    (1 - duration / baseline_duration)
                    * 100,
                    4
                ),

            "estimated_200k_inference_minutes":
                round(TARGET_REVIEWS / speed / 60, 4),

            "validation_status": "PASS"
        }

        rows.append(row)

        previous_speed = speed

        print(f"[PASS] {name} comparison calculated")

    return pd.DataFrame(rows)


# ==========================================================
# 8. BUILD MACHINE-READABLE SUMMARY
# ==========================================================

def build_summary(comparison, experiments, dataset_hash):

    fastest = comparison.loc[
        comparison["reviews_per_second"].idxmax()
    ]

    lowest_memory = comparison.loc[
        comparison["peak_process_ram_mib"].idxmin()
    ]

    lowest_latency = comparison.loc[
        comparison["p95_batch_latency_ms"].idxmin()
    ]

    duplicate_rate = (
        1 - EXPECTED_UNIQUE_TEXTS
        / EXPECTED_REVIEW_COUNT
    ) * 100

    return {
        "project": "InsightFlow AI",

        "report_type": "batch_size_benchmark",

        "generated_at_utc":
            datetime.now(timezone.utc).isoformat(),

        "model": MODEL_NAME,

        "execution_device": "CPU",

        "dataset": {
            "sha256": dataset_hash,
            "review_count": EXPECTED_REVIEW_COUNT,
            "unique_review_texts": EXPECTED_UNIQUE_TEXTS,
            "duplicate_text_rate_percent":
                round(duplicate_rate, 4)
        },

        "controlled_configuration": {
            "cpu_threads": CPU_THREADS,
            "max_length": MAX_LENGTH,
            "offline": True,
            "warmup_reviews": 8,
            "duplicate_text_caching": False
        },

        "validation": {
            "status": "PASS",
            "verified_experiments": len(experiments),
            "total_timed_predictions":
                len(experiments) * EXPECTED_REVIEW_COUNT,
            "minimum_label_agreement_percent":
                float(
                    comparison[
                        "label_agreement_percent"
                    ].min()
                ),
            "maximum_numerical_difference":
                float(
                    comparison[
                        "maximum_numerical_difference"
                    ].max()
                ),
            "runtime_memory_threshold_gib":
                MIN_RUNTIME_RAM_GIB
        },

        "observed_leaders": {
            "fastest_batch_size":
                int(fastest["batch_size"]),

            "fastest_reviews_per_second":
                float(fastest["reviews_per_second"]),

            "lowest_peak_memory_batch_size":
                int(lowest_memory["batch_size"]),

            "lowest_p95_latency_batch_size":
                int(lowest_latency["batch_size"])
        },

        "production_selection": {
            "status": "pending",
            "reason":
                "Throughput, latency, memory and "
                "repeatability analysis pending."
        },

        "source_artifacts": [
            {
                "experiment": experiment["name"],
                "experiment_id":
                    experiment["experiment_id"],
                "metrics_sha256":
                    experiment["metrics_sha256"],
                "predictions_sha256":
                    experiment["predictions_sha256"]
            }
            for experiment in experiments
        ],

        "experiments":
            json.loads(
                comparison.to_json(orient="records")
            ),

        "limitations": [
            "One measured run per batch size.",
            "Short benchmark does not establish sustained stability.",
            "Prediction agreement is not classification accuracy.",
            "Runtime estimates exclude pipeline overhead.",
            "Full-dataset duplicate rate is not verified.",
            "CPU-thread optimization remains pending."
        ]
    }


# ==========================================================
# 9. GENERATE HUMAN-READABLE REPORT
# ==========================================================

def build_markdown(comparison, summary):

    lines = [
        "# InsightFlow AI - Batch Size Benchmark",
        "",
        "## Experimental configuration",
        "",
        f"- Model: {MODEL_NAME}",
        "- Execution device: CPU",
        f"- CPU threads: {CPU_THREADS}",
        f"- Maximum tokens: {MAX_LENGTH}",
        f"- Reviews per experiment: {EXPECTED_REVIEW_COUNT}",
        "- Batch sizes: 2, 4, 8, 16",
        "- Offline execution: enabled",
        "- Exact-text caching: disabled",
        "",
        "## Performance comparison",
        "",
        "| Experiment | Batch | Seconds | Reviews/sec | "
        "Peak RAM MiB | P95 latency ms | Agreement |",
        "|---|---:|---:|---:|---:|---:|---:|"
    ]

    for row in comparison.to_dict(orient="records"):

        lines.append(
            f"| {row['experiment']} "
            f"| {row['batch_size']} "
            f"| {row['inference_seconds']:.4f} "
            f"| {row['reviews_per_second']:.4f} "
            f"| {row['peak_process_ram_mib']:.2f} "
            f"| {row['p95_batch_latency_ms']:.2f} "
            f"| {row['label_agreement_percent']:.2f}% |"
        )

    leaders = summary["observed_leaders"]

    lines.extend([
        "",
        "## Observed findings",
        "",
        "- Fastest observed batch size: "
        f"{leaders['fastest_batch_size']}",

        "- Highest observed throughput: "
        f"{leaders['fastest_reviews_per_second']:.4f} "
        "reviews/sec",

        "- Lowest peak memory batch size: "
        f"{leaders['lowest_peak_memory_batch_size']}",

        "- Lowest P95 latency batch size: "
        f"{leaders['lowest_p95_latency_batch_size']}",

        "- All four experiment validations passed.",
        "",
        "## Estimated 200,000-review inference runtime",
        "",
        "| Batch size | Estimated minutes |",
        "|---:|---:|"
    ])

    for row in comparison.to_dict(orient="records"):

        lines.append(
            f"| {row['batch_size']} "
            f"| {row['estimated_200k_inference_minutes']:.2f} |"
        )

    lines.extend([
        "",
        "## Production configuration",
        "",
        "Final selection is pending further analysis.",
        "",
        "## Limitations",
        ""
    ])

    for limitation in summary["limitations"]:

        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "## Experiment provenance",
        ""
    ])

    for source in summary["source_artifacts"]:

        lines.append(
            f"- {source['experiment']}: "
            f"`{source['experiment_id']}`"
        )

    return "\n".join(lines) + "\n"


# ==========================================================
# 10. SAVE CONSOLIDATED REPORTS
# ==========================================================

def save_reports(comparison, summary):

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    markdown = build_markdown(
        comparison,
        summary
    )

    comparison.to_csv(
        CSV_OUTPUT,
        index=False
    )

    JSON_OUTPUT.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    MARKDOWN_OUTPUT.write_text(
        markdown,
        encoding="utf-8"
    )

    for path in [
        CSV_OUTPUT,
        JSON_OUTPUT,
        MARKDOWN_OUTPUT
    ]:

        print(f"[SAVED] {path.name}")


# ==========================================================
# 11. MAIN EXECUTION
# ==========================================================

def main():

    print("=" * 75)
    print("INSIGHTFLOW AI - BENCHMARK CONSOLIDATION")
    print("=" * 75)

    dataset, dataset_hash = verify_dataset()

    experiments = []

    for name, definition in EXPERIMENTS.items():

        experiment = load_experiment(
            name,
            definition,
            dataset_hash
        )

        validate_predictions(
            experiment,
            dataset
        )

        experiments.append(experiment)

    comparison = build_comparison(experiments)

    summary = build_summary(
        comparison,
        experiments,
        dataset_hash
    )

    save_reports(comparison, summary)

    print("\nCONSOLIDATED PERFORMANCE COMPARISON")

    print(
        comparison[
            [
                "experiment",
                "batch_size",
                "inference_seconds",
                "reviews_per_second",
                "peak_process_ram_mib",
                "label_agreement_percent"
            ]
        ].to_string(index=False)
    )

    print("\nFastest observed batch size:",
          summary["observed_leaders"][
              "fastest_batch_size"
          ])

    print("Production configuration: PENDING")

    print("\n" + "=" * 75)
    print("BENCHMARK CONSOLIDATION COMPLETED SUCCESSFULLY")
    print("=" * 75)


if __name__ == "__main__":
    main()
