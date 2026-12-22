
"""
InsightFlow AI
Section J - Batch-size repeatability and selection.

Validates six additional benchmark experiments
against the original B01 reference.
"""

from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent

RESULTS = BASE / "results"

REPORTS = BASE / "reports"

OUTPUT = REPORTS / "repeatability"

MANIFEST = OUTPUT / "repeatability_manifest.csv"

DATASET = BASE / "data" / "benchmark_reviews_1000.csv"

BASELINE = RESULTS / (
    "b2_t4_m128_n1000_20261220T060154960142Z"
    "_predictions.csv"
)

EXPECTED_HASH = (
    "a63c3afb449c4649f857e61fb7b0f01bc4"
    "eb1a149cb07aab6c16243a28a288c5"
)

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

EXPECTED_ORDER = [8, 16, 16, 8, 8, 16]

RAM_THRESHOLD = 0.75

CV_THRESHOLD = 5.0

MINIMUM_ADVANTAGE = 3.0

TOLERANCE = 0.0001 + 1e-12


def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def validate_predictions(predictions, baseline):

    require(
        len(predictions) == 1000,
        "Invalid prediction count."
    )

    require(
        predictions["review_id"].notna().all(),
        "Missing review IDs."
    )

    require(
        predictions["review_id"].nunique() == 1000,
        "Duplicate review IDs."
    )

    require(
        predictions["review_id"].tolist()
        == baseline["review_id"].tolist(),
        "Review ID mismatch."
    )

    require(
        predictions["model"].eq(MODEL_NAME).all(),
        "Model identifier mismatch."
    )

    require(
        predictions["sentiment_label"].isin(
            ["positive", "neutral", "negative"]
        ).all(),
        "Invalid sentiment labels."
    )

    require(
        np.isfinite(
            predictions[NUMERIC_COLUMNS].to_numpy()
        ).all(),
        "Invalid numerical predictions."
    )

    require(
        predictions["sentiment_score"]
        .between(-1, 1).all(),
        "Invalid sentiment score."
    )

    require(
        predictions["confidence"]
        .between(0, 1).all(),
        "Invalid confidence."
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
        "Invalid probabilities."
    )

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1,
            atol=0.0002,
            rtol=0
        ),
        "Probability sum mismatch."
    )

    require(
        np.allclose(
            predictions["confidence"],
            probabilities.max(axis=1),
            atol=TOLERANCE,
            rtol=0
        ),
        "Confidence mismatch."
    )

    require(
        np.allclose(
            predictions["sentiment_score"],
            probabilities[:, 0] - probabilities[:, 2],
            atol=0.0002 + 1e-12,
            rtol=0
        ),
        "Sentiment score mismatch."
    )

    agreement = float(
        (
            predictions["sentiment_label"].to_numpy()
            == baseline["sentiment_label"].to_numpy()
        ).mean() * 100
    )

    differences = np.abs(
        predictions[NUMERIC_COLUMNS].to_numpy()
        - baseline[NUMERIC_COLUMNS].to_numpy()
    )

    maximum_difference = float(differences.max())

    return agreement, maximum_difference


def load_experiments():

    require(
        sha256(DATASET) == EXPECTED_HASH,
        "Original dataset hash mismatch."
    )

    manifest = pd.read_csv(MANIFEST)

    require(
        len(manifest) == 6,
        "Expected six repeatability experiments."
    )

    require(
        manifest["run"].tolist()
        == [f"R{i:02d}" for i in range(1, 7)],
        "Unexpected run identifiers."
    )

    require(
        manifest["batch_size"].tolist()
        == EXPECTED_ORDER,
        "Experiment order mismatch."
    )

    require(
        manifest["trial"].tolist()
        == [1, 1, 2, 2, 3, 3],
        "Trial order mismatch."
    )

    require(
        manifest["experiment_id"].nunique() == 6,
        "Duplicate experiment identifiers."
    )

    baseline = pd.read_csv(
        BASELINE,
        dtype={"review_id": str}
    )

    dataset = pd.read_csv(
        DATASET,
        dtype={"review_id": str}
    )

    require(
        len(dataset) == 1000
        and dataset["review_id"].nunique() == 1000,
        "Invalid benchmark dataset."
    )

    require(
        baseline["review_id"].tolist()
        == dataset["review_id"].tolist(),
        "Baseline dataset mismatch."
    )

    validate_predictions(baseline, baseline)

    rows = []

    for record in manifest.to_dict(orient="records"):

        run = record["run"]

        metrics_path = RESULTS / record["metrics_file"]

        prediction_path = (
            RESULTS / record["predictions_file"]
        )

        require(
            sha256(metrics_path)
            == record["metrics_sha256"],
            f"{run}: metrics hash mismatch."
        )

        require(
            sha256(prediction_path)
            == record["predictions_sha256"],
            f"{run}: predictions hash mismatch."
        )

        metrics = read_json(metrics_path)

        config = metrics["configuration"]

        performance = metrics["performance"]

        resources = metrics["resources"]

        expected_config = {
            "batch_size": record["batch_size"],
            "cpu_threads": 4,
            "actual_torch_threads": 4,
            "max_length": 128,
            "offline": True,
            "review_count": 1000,
            "unique_review_texts": 219,
            "warmup_reviews": 8
        }

        for key, expected in expected_config.items():

            require(
                config[key] == expected,
                f"{run}: {key} mismatch."
            )

        require(
            metrics["status"] == "completed",
            f"{run}: incomplete benchmark."
        )

        require(
            metrics["sample_sha256"].lower()
            == EXPECTED_HASH,
            f"{run}: dataset hash mismatch."
        )

        predictions = pd.read_csv(
            prediction_path,
            dtype={"review_id": str}
        )

        agreement, difference = validate_predictions(
            predictions,
            baseline
        )

        duration = float(
            performance["inference_seconds"]
        )

        throughput = float(
            performance["reviews_per_second"]
        )

        peak_ram = float(
            resources["peak_observed_process_rss_mb"]
        )

        min_ram = float(
            resources[
                "minimum_observed_available_ram_gb"
            ]
        )

        p95 = float(
            performance["p95_batch_latency_seconds"]
        ) * 1000

        require(
            all(
                math.isfinite(value)
                for value in [
                    duration, throughput,
                    peak_ram, min_ram, p95
                ]
            ),
            f"{run}: non-finite resource measurements."
        )

        require(
            duration > 0
            and throughput > 0
            and peak_ram > 0
            and min_ram >= 0
            and p95 > 0,
            f"{run}: invalid measurements."
        )

        require(
            np.isclose(
                throughput,
                1000 / duration,
                rtol=0.0001,
                atol=0
            ),
            f"{run}: throughput calculation mismatch."
        )

        passed = (
            agreement == 100
            and difference <= TOLERANCE
            and min_ram >= RAM_THRESHOLD
        )

        rows.append({
            "run": run,
            "trial": record["trial"],
            "experiment_id": record["experiment_id"],
            "batch_size": record["batch_size"],
            "inference_seconds": duration,
            "reviews_per_second": throughput,
            "peak_ram_mib": peak_ram,
            "minimum_available_ram_gib": min_ram,
            "p95_latency_ms": p95,
            "label_agreement_percent": agreement,
            "maximum_numerical_difference": difference,
            "validation_status": (
                "PASS" if passed else "FAIL"
            )
        })

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{run} | Batch {record['batch_size']} | "
            f"{throughput:.4f} reviews/sec"
        )

    return pd.DataFrame(rows)


def summarize_experiments(runs):

    rows = []

    for batch, group in runs.groupby("batch_size"):

        speed = group["reviews_per_second"]

        mean = float(speed.mean())

        median = float(speed.median())

        std = float(speed.std(ddof=1))

        cv = std / mean * 100

        passed = (
            len(group) == 3
            and group["validation_status"].eq("PASS").all()
            and cv <= CV_THRESHOLD
        )

        rows.append({
            "batch_size": int(batch),
            "repeat_count": len(group),
            "mean_throughput": mean,
            "median_throughput": median,
            "standard_deviation": std,
            "coefficient_of_variation_percent": cv,
            "minimum_throughput": float(speed.min()),
            "maximum_throughput": float(speed.max()),
            "maximum_peak_ram_mib": float(
                group["peak_ram_mib"].max()
            ),
            "minimum_available_ram_gib": float(
                group["minimum_available_ram_gib"].min()
            ),
            "median_p95_latency_ms": float(
                group["p95_latency_ms"].median()
            ),
            "minimum_label_agreement_percent": float(
                group["label_agreement_percent"].min()
            ),
            "maximum_numerical_difference": float(
                group["maximum_numerical_difference"].max()
            ),
            "estimated_200k_inference_minutes": (
                200000 / median / 60
            ),
            "eligible": bool(passed)
        })

    return pd.DataFrame(rows)


def select_batch(summary):

    b8 = summary.loc[
        summary["batch_size"] == 8
    ].iloc[0]

    b16 = summary.loc[
        summary["batch_size"] == 16
    ].iloc[0]

    advantage = float(
        (
            b16["median_throughput"]
            / b8["median_throughput"] - 1
        ) * 100
    )

    selected = None

    reason = ""

    if b8["eligible"] and b16["eligible"]:

        if advantage >= MINIMUM_ADVANTAGE:

            selected = 16

            reason = (
                "Both configurations passed. "
                "Batch 16 achieved the required "
                "median throughput advantage."
            )

        else:

            selected = 8

            reason = (
                "Both configurations passed. "
                "Batch 16 did not achieve the required "
                "median throughput advantage."
            )

    elif b8["eligible"]:

        selected = 8

        reason = "Only batch 8 met the selection criteria."

    elif b16["eligible"]:

        selected = 16

        reason = "Only batch 16 met the selection criteria."

    else:

        reason = (
            "Neither configuration met all selection "
            "criteria. Investigation required."
        )

    selected_metrics = None

    if selected is not None:

        selected_metrics = json.loads(
            summary.loc[
                summary["batch_size"] == selected
            ].iloc[0].to_json()
        )

    return {
        "project": "InsightFlow AI",
        "stage": "batch_size_selection",
        "status": (
            "SELECTED_FOR_THREAD_BENCHMARK"
            if selected is not None
            else "INVESTIGATION_REQUIRED"
        ),
        "selected_batch_size": selected,
        "cpu_threads": 4,
        "max_length": 128,
        "model": MODEL_NAME,
        "offline": True,
        "reference_experiment": "B01",
        "repeatability_experiments": 6,
        "timed_predictions": 6000,
        "batch_16_median_advantage_percent": advantage,
        "decision_reason": reason,
        "selected_metrics": selected_metrics,
        "selection_policy": {
            "minimum_throughput_advantage_percent": (
                MINIMUM_ADVANTAGE
            ),
            "maximum_cv_percent": CV_THRESHOLD,
            "minimum_available_ram_gib": RAM_THRESHOLD,
            "required_label_agreement_percent": 100,
            "numerical_tolerance": 0.0001
        },
        "source_hashes": {
            "manifest_sha256": sha256(MANIFEST),
            "baseline_sha256": sha256(BASELINE),
            "dataset_sha256": sha256(DATASET)
        },
        "production_status": "PENDING",
        "limitations": [
            "Three additional runs per configuration.",
            "Decision thresholds are engineering heuristics.",
            "No statistical significance claim.",
            "Only four CPU threads tested at this stage.",
            "Sustained workload stability remains unverified.",
            "Prediction consistency is not model accuracy."
        ]
    }


def generate_charts(runs, summary):

    charts = OUTPUT / "charts"

    charts.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    for batch, color in [
        (8, "#2563EB"),
        (16, "#0D9488")
    ]:

        group = runs.loc[
            runs["batch_size"] == batch
        ].sort_values("trial")

        ax.plot(
            group["trial"],
            group["reviews_per_second"],
            marker="o",
            linewidth=2,
            label=f"Batch {batch}",
            color=color
        )

    ax.set_title("Throughput Repeatability Across Trials")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Reviews per second")
    ax.set_xticks([1, 2, 3])
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        charts / "01_repeatability_throughput.png",
        dpi=200
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        summary["batch_size"].astype(str),
        summary["mean_throughput"],
        yerr=summary["standard_deviation"],
        capsize=8,
        color=["#2563EB", "#0D9488"]
    )

    ax.bar_label(bars, fmt="%.2f", padding=10)

    ax.set_title("Mean Throughput with Sample Standard Deviation")
    ax.set_xlabel("Batch size")
    ax.set_ylabel("Reviews per second")

    ax.set_ylim(
        0,
        (
            summary["mean_throughput"]
            + summary["standard_deviation"]
        ).max() * 1.25
    )

    fig.tight_layout()

    fig.savefig(
        charts / "02_throughput_variability.png",
        dpi=200
    )

    plt.close(fig)


def main():

    print("=" * 75)
    print("INSIGHTFLOW AI - REPEATABILITY ANALYSIS")
    print("=" * 75)

    runs = load_experiments()

    summary = summarize_experiments(runs)

    decision = select_batch(summary)

    runs.to_csv(
        OUTPUT / "repeatability_runs.csv",
        index=False,
        float_format="%.10f"
    )

    summary.to_csv(
        OUTPUT / "repeatability_summary.csv",
        index=False,
        float_format="%.10f"
    )

    (
        OUTPUT / "batch_size_selection.json"
    ).write_text(
        json.dumps(
            decision,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    generate_charts(runs, summary)

    report = [
        "# InsightFlow AI - Batch-size Selection",
        "",
        f"Status: {decision['status']}",
        "",
        f"Selected batch: {decision['selected_batch_size']}",
        "",
        decision["decision_reason"],
        "",
        "## Repeatability statistics",
        "",
        "| Batch | Mean throughput | Median throughput | CV (%) | Eligible |",
        "|---:|---:|---:|---:|---|"
    ]

    for row in summary.to_dict(orient="records"):

        report.append(
            f"| {row['batch_size']} "
            f"| {row['mean_throughput']:.4f} "
            f"| {row['median_throughput']:.4f} "
            f"| {row['coefficient_of_variation_percent']:.4f} "
            f"| {row['eligible']} |"
        )

    report.extend([
        "",
        "## Limitations",
        ""
    ])

    report.extend(
        f"- {item}"
        for item in decision["limitations"]
    )

    (
        OUTPUT / "batch_size_selection_report.md"
    ).write_text(
        "\n".join(report) + "\n",
        encoding="utf-8"
    )

    print("\nINDIVIDUAL REPEATABILITY RESULTS")

    print(runs.round(4).to_string(index=False))

    print("\nREPEATABILITY STATISTICS")

    print(summary.round(4).to_string(index=False))

    print("\nBATCH SIZE SELECTION")

    print(json.dumps(decision, indent=2))

    print("\n" + "=" * 75)

    if decision["selected_batch_size"] is None:

        print("INVESTIGATION REQUIRED")

    else:

        print("BATCH SIZE SELECTION COMPLETED")

    print("=" * 75)


if __name__ == "__main__":
    main()
