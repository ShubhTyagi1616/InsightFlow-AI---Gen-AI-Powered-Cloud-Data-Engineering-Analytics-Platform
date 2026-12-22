
"""
InsightFlow AI
Section H - Throughput and Latency Analysis

Analyzes the verified batch-size benchmark reports.

No model inference, Snowflake connection, or API
requests are performed.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BENCHMARK_DIR = Path(__file__).resolve().parent

REPORTS_DIR = BENCHMARK_DIR / "reports"

INPUT_CSV = (
    REPORTS_DIR / "batch_size_comparison.csv"
)

INPUT_JSON = (
    REPORTS_DIR / "batch_size_summary.json"
)

OUTPUT_DIR = (
    REPORTS_DIR / "throughput_latency"
)

CHARTS_DIR = OUTPUT_DIR / "charts"

EXPECTED_BATCHES = [2, 4, 8, 16]

TARGET_COUNTS = [
    100000,
    200000,
    300000
]

EXPECTED_REVIEW_COUNT = 1000

EXPECTED_EXPERIMENT_IDS = [
    "b2_t4_m128_n1000_20261220T060154960142Z",
    "b4_t4_m128_n1000_20261220T061149842114Z",
    "b8_t4_m128_n1000_20261220T063844398929Z",
    "b16_t4_m128_n1000_20261220T120316390668Z"
]

PRIMARY_COLOR = "#2563EB"
SECONDARY_COLOR = "#0D9488"
ACCENT_COLOR = "#7C3AED"
TEXT_COLOR = "#0F172A"
GRID_COLOR = "#E2E8F0"


# ==========================================================
# 2. VALIDATION HELPERS
# ==========================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ==========================================================
# 3. LOAD CONSOLIDATED BENCHMARK RESULTS
# ==========================================================

def load_results():

    require(
        INPUT_CSV.is_file(),
        "Consolidated CSV report missing."
    )

    require(
        INPUT_JSON.is_file(),
        "Consolidated JSON report missing."
    )

    df = pd.read_csv(INPUT_CSV)

    summary = json.loads(
        INPUT_JSON.read_text(encoding="utf-8")
    )

    require(
        summary["validation"]["status"] == "PASS",
        "Consolidated validation status is not PASS."
    )

    require(
        len(df) == 4,
        "Expected four benchmark experiments."
    )

    df = df.sort_values(
        "batch_size"
    ).reset_index(drop=True)

    require(
        df["batch_size"].tolist() == EXPECTED_BATCHES,
        "Unexpected batch-size configuration."
    )

    require(
        df["experiment_id"].tolist()
        == EXPECTED_EXPERIMENT_IDS,
        "Unexpected experiment identifiers."
    )

    require(
        df["review_count"].eq(
            EXPECTED_REVIEW_COUNT
        ).all(),
        "Unexpected review count."
    )

    require(
        df["cpu_threads"].eq(4).all(),
        "CPU-thread configuration mismatch."
    )

    require(
        df["max_length"].eq(128).all(),
        "Maximum token length mismatch."
    )

    require(
        df["validation_status"].eq("PASS").all(),
        "One or more experiments failed validation."
    )

    require(
        df["label_agreement_percent"].eq(100).all(),
        "Prediction agreement mismatch."
    )

    json_df = pd.DataFrame(
        summary["experiments"]
    ).sort_values(
        "batch_size"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        df,
        json_df,
        check_dtype=False,
        atol=1e-8,
        rtol=1e-8
    )

    required_numeric = [
        "inference_seconds",
        "reviews_per_second",
        "average_batch_latency_ms",
        "p95_batch_latency_ms",
        "maximum_batch_latency_ms"
    ]

    require(
        np.isfinite(
            df[required_numeric].to_numpy()
        ).all(),
        "Non-finite performance measurements."
    )

    require(
        (df[required_numeric] > 0).all().all(),
        "Invalid performance measurements."
    )

    require(
        np.allclose(
            df["reviews_per_second"],
            df["review_count"]
            / df["inference_seconds"],
            rtol=0.0001,
            atol=0
        ),
        "Throughput calculation mismatch."
    )

    require(
        (
            df["maximum_batch_latency_ms"]
            >= df["p95_batch_latency_ms"]
        ).all(),
        "Maximum latency is below P95 latency."
    )

    require(
        (
            df["maximum_batch_latency_ms"]
            >= df["average_batch_latency_ms"]
        ).all(),
        "Maximum latency is below average latency."
    )

    print("[PASS] Consolidated benchmark inputs verified")

    return df, summary


# ==========================================================
# 4. CALCULATE THROUGHPUT AND LATENCY METRICS
# ==========================================================

def calculate_metrics(df):

    analysis = df[
        [
            "experiment",
            "experiment_id",
            "batch_size",
            "cpu_threads",
            "review_count",
            "timed_batches",
            "inference_seconds",
            "reviews_per_second",
            "average_batch_latency_ms",
            "p95_batch_latency_ms",
            "maximum_batch_latency_ms",
            "peak_process_ram_mib",
            "minimum_available_ram_gib",
            "label_agreement_percent"
        ]
    ].copy()

    baseline_speed = analysis.loc[
        0, "reviews_per_second"
    ]

    baseline_duration = analysis.loc[
        0, "inference_seconds"
    ]

    baseline_batch = analysis.loc[
        0, "batch_size"
    ]

    analysis["speedup_vs_b01"] = (
        analysis["reviews_per_second"]
        / baseline_speed
    )

    analysis["throughput_gain_percent"] = (
        analysis["speedup_vs_b01"] - 1
    ) * 100

    analysis["runtime_reduction_percent"] = (
        1 -
        analysis["inference_seconds"]
        / baseline_duration
    ) * 100

    analysis["incremental_throughput_gain_percent"] = (
        analysis["reviews_per_second"]
        .pct_change()
        .fillna(0)
        * 100
    )

    analysis["amortized_review_time_ms"] = (
        analysis["inference_seconds"]
        * 1000
        / analysis["review_count"]
    )

    analysis["reviews_per_minute"] = (
        analysis["reviews_per_second"] * 60
    )

    analysis["reviews_per_hour"] = (
        analysis["reviews_per_second"] * 3600
    )

    # Relative efficiency compared with hypothetical
    # linear scaling from the baseline batch size.
    # This is not CPU utilization.

    analysis["relative_linear_scaling_efficiency_pct"] = (
        analysis["speedup_vs_b01"]
        / (
            analysis["batch_size"]
            / baseline_batch
        )
        * 100
    )

    analysis["p95_to_average_latency_ratio"] = (
        analysis["p95_batch_latency_ms"]
        / analysis["average_batch_latency_ms"]
    )

    analysis["maximum_to_average_latency_ratio"] = (
        analysis["maximum_batch_latency_ms"]
        / analysis["average_batch_latency_ms"]
    )

    print("[PASS] Throughput and latency metrics calculated")

    return analysis


# ==========================================================
# 5. ESTIMATE LARGE-SCALE INFERENCE RUNTIME
# ==========================================================

def calculate_runtime_projections(
    analysis,
    duplicate_rate_percent
):

    rows = []

    for record in analysis.to_dict(orient="records"):

        speed = record["reviews_per_second"]

        for count in TARGET_COUNTS:

            hypothetical_unique = round(
                count
                * (1 - duplicate_rate_percent / 100)
            )

            uncached_minutes = count / speed / 60

            cached_minutes = (
                hypothetical_unique / speed / 60
            )

            rows.append({
                "experiment": record["experiment"],
                "batch_size": record["batch_size"],
                "target_review_count": count,
                "measured_reviews_per_second": speed,

                "uncached_inference_minutes":
                    uncached_minutes,

                "uncached_inference_hours":
                    uncached_minutes / 60,

                "assumed_duplicate_rate_percent":
                    duplicate_rate_percent,

                "hypothetical_model_evaluations":
                    hypothetical_unique,

                "hypothetical_cached_inference_minutes":
                    cached_minutes,

                "hypothetical_inference_minutes_saved":
                    uncached_minutes - cached_minutes
            })

    projections = pd.DataFrame(rows)

    print("[PASS] Large-scale runtime projections calculated")

    return projections


# ==========================================================
# 6. COMPARE B03 AND B04
# ==========================================================

def compare_leading_batches(analysis):

    b03 = analysis.loc[
        analysis["batch_size"] == 8
    ].iloc[0]

    b04 = analysis.loc[
        analysis["batch_size"] == 16
    ].iloc[0]

    throughput_gain = (
        b04["reviews_per_second"]
        / b03["reviews_per_second"]
        - 1
    ) * 100

    runtime_reduction = (
        1 -
        b04["inference_seconds"]
        / b03["inference_seconds"]
    ) * 100

    average_latency_increase = (
        b04["average_batch_latency_ms"]
        / b03["average_batch_latency_ms"]
        - 1
    ) * 100

    p95_latency_increase = (
        b04["p95_batch_latency_ms"]
        / b03["p95_batch_latency_ms"]
        - 1
    ) * 100

    memory_increase = (
        b04["peak_process_ram_mib"]
        - b03["peak_process_ram_mib"]
    )

    b03_minutes = (
        200000 / b03["reviews_per_second"] / 60
    )

    b04_minutes = (
        200000 / b04["reviews_per_second"] / 60
    )

    comparison = {
        "batch_8_throughput":
            float(b03["reviews_per_second"]),

        "batch_16_throughput":
            float(b04["reviews_per_second"]),

        "throughput_gain_percent":
            float(throughput_gain),

        "runtime_reduction_percent":
            float(runtime_reduction),

        "average_batch_latency_increase_percent":
            float(average_latency_increase),

        "p95_batch_latency_increase_percent":
            float(p95_latency_increase),

        "peak_process_ram_increase_mib":
            float(memory_increase),

        "estimated_200k_batch_8_minutes":
            float(b03_minutes),

        "estimated_200k_batch_16_minutes":
            float(b04_minutes),

        "estimated_200k_minutes_saved":
            float(b03_minutes - b04_minutes)
    }

    print("[PASS] Leading batch configurations compared")

    return comparison


# ==========================================================
# 7. CHART HELPERS
# ==========================================================

def configure_chart(ax, title, ylabel):

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
        pad=18
    )

    ax.set_ylabel(
        ylabel,
        color=TEXT_COLOR
    )

    ax.set_xlabel("Batch size")

    ax.grid(
        axis="y",
        color=GRID_COLOR,
        linewidth=0.8
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_chart(fig, filename):

    path = CHARTS_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVED] {filename}")


# ==========================================================
# 8. GENERATE THROUGHPUT CHART
# ==========================================================

def plot_throughput(analysis):

    fig, ax = plt.subplots(figsize=(10, 6))

    labels = analysis["batch_size"].astype(str)

    bars = ax.bar(
        labels,
        analysis["reviews_per_second"],
        color=PRIMARY_COLOR,
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    configure_chart(
        ax,
        "CPU Sentiment Inference Throughput",
        "Reviews per second"
    )

    ax.set_ylim(
        0,
        analysis["reviews_per_second"].max() * 1.2
    )

    save_chart(
        fig,
        "01_throughput_comparison.png"
    )


# ==========================================================
# 9. GENERATE SCALING EFFICIENCY CHART
# ==========================================================

def plot_incremental_gain(analysis):

    fig, ax = plt.subplots(figsize=(10, 6))

    gains = analysis.iloc[1:][
        "incremental_throughput_gain_percent"
    ]

    labels = [
        "2 to 4",
        "4 to 8",
        "8 to 16"
    ]

    bars = ax.bar(
        labels,
        gains,
        color=SECONDARY_COLOR,
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    configure_chart(
        ax,
        "Incremental Throughput Improvement",
        "Throughput gain (%)"
    )

    ax.set_xlabel("Batch-size transition")

    ax.set_ylim(
        min(0, gains.min() * 1.2),
        max(1, gains.max() * 1.25)
    )

    save_chart(
        fig,
        "02_incremental_throughput_gain.png"
    )


# ==========================================================
# 10. GENERATE LATENCY CHART
# ==========================================================

def plot_latency(analysis):

    fig, ax = plt.subplots(figsize=(10, 6))

    labels = analysis["batch_size"].astype(str)

    ax.plot(
        labels,
        analysis["average_batch_latency_ms"],
        marker="o",
        linewidth=2.5,
        color=PRIMARY_COLOR,
        label="Average"
    )

    ax.plot(
        labels,
        analysis["p95_batch_latency_ms"],
        marker="s",
        linewidth=2.5,
        color=SECONDARY_COLOR,
        label="P95"
    )

    ax.plot(
        labels,
        analysis["maximum_batch_latency_ms"],
        marker="^",
        linewidth=2.5,
        color=ACCENT_COLOR,
        label="Maximum"
    )

    configure_chart(
        ax,
        "Batch Latency Comparison",
        "Latency (milliseconds)"
    )

    ax.set_ylim(bottom=0)

    ax.legend(frameon=False)

    save_chart(
        fig,
        "03_batch_latency_comparison.png"
    )


# ==========================================================
# 11. GENERATE AMORTIZED PROCESSING TIME CHART
# ==========================================================

def plot_amortized_time(analysis):

    fig, ax = plt.subplots(figsize=(10, 6))

    labels = analysis["batch_size"].astype(str)

    bars = ax.bar(
        labels,
        analysis["amortized_review_time_ms"],
        color=ACCENT_COLOR,
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f ms",
        padding=5
    )

    configure_chart(
        ax,
        "Amortized Inference Time per Review",
        "Milliseconds per review"
    )

    ax.set_ylim(
        0,
        analysis["amortized_review_time_ms"].max()
        * 1.25
    )

    save_chart(
        fig,
        "04_amortized_review_processing_time.png"
    )


# ==========================================================
# 12. GENERATE RUNTIME PROJECTION CHART
# ==========================================================

def plot_runtime_projections(projections):

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot = projections.pivot(
        index="batch_size",
        columns="target_review_count",
        values="uncached_inference_minutes"
    )

    pivot.columns = [
        f"{count:,} reviews"
        for count in pivot.columns
    ]

    pivot.plot(
        kind="bar",
        ax=ax,
        color=[
            PRIMARY_COLOR,
            SECONDARY_COLOR,
            ACCENT_COLOR
        ],
        width=0.75
    )

    configure_chart(
        ax,
        "Estimated Large-Scale Inference Runtime",
        "Estimated minutes"
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )

    ax.legend(
        title="Target volume",
        frameon=False
    )

    save_chart(
        fig,
        "05_large_scale_runtime_projection.png"
    )


# ==========================================================
# 13. GENERATE MACHINE-READABLE ANALYSIS
# ==========================================================

def build_summary(
    analysis,
    comparison,
    duplicate_rate
):

    fastest = analysis.loc[
        analysis["reviews_per_second"].idxmax()
    ]

    lowest_latency = analysis.loc[
        analysis["p95_batch_latency_ms"].idxmin()
    ]

    return {
        "project": "InsightFlow AI",

        "analysis_type":
            "throughput_and_latency",

        "source_artifacts": {
            "comparison_csv_sha256":
                sha256_file(INPUT_CSV),

            "summary_json_sha256":
                sha256_file(INPUT_JSON)
        },

        "verified_experiments": 4,

        "cpu_threads": 4,

        "review_count_per_experiment": 1000,

        "fastest_observed_batch_size":
            int(fastest["batch_size"]),

        "highest_observed_throughput":
            float(fastest["reviews_per_second"]),

        "lowest_p95_latency_batch_size":
            int(lowest_latency["batch_size"]),

        "leading_batch_comparison": comparison,

        "sample_duplicate_rate_percent":
            duplicate_rate,

        "production_configuration": {
            "status": "pending",

            "provisional_throughput_candidate": 16,

            "alternative_candidate": 8,

            "remaining_requirements": [
                "Memory and consistency analysis",
                "Repeatability assessment",
                "CPU-thread optimization",
                "Sustained workload validation"
            ]
        },

        "limitations": [
            "Only one original measured run per batch size.",
            "Throughput differences may reflect run variability.",
            "Amortized review time is not request latency.",
            "Runtime projections exclude pipeline overhead.",
            "Caching is hypothetical and not implemented.",
            "Full-dataset duplication remains unverified.",
            "Prediction consistency is not model accuracy."
        ]
    }


# ==========================================================
# 14. GENERATE HUMAN-READABLE REPORT
# ==========================================================

def build_report(analysis, projections, summary):

    comparison = summary[
        "leading_batch_comparison"
    ]

    lines = [
        "# InsightFlow AI - Throughput and Latency Analysis",
        "",
        "## Experimental configuration",
        "",
        "- Four verified batch-size experiments.",
        "- CPU threads: 4.",
        "- Maximum token length: 128.",
        "- Reviews per experiment: 1,000.",
        "- Offline CPU inference.",
        "",
        "## Throughput and latency",
        "",
        "| Batch | Reviews/sec | Average ms | "
        "P95 ms | Amortized ms/review |",
        "|---:|---:|---:|---:|---:|"
    ]

    for row in analysis.to_dict(orient="records"):

        lines.append(
            f"| {row['batch_size']} "
            f"| {row['reviews_per_second']:.4f} "
            f"| {row['average_batch_latency_ms']:.2f} "
            f"| {row['p95_batch_latency_ms']:.2f} "
            f"| {row['amortized_review_time_ms']:.4f} |"
        )

    lines.extend([
        "",
        "## Batch size 8 versus batch size 16",
        "",
        "- Throughput gain: "
        f"{comparison['throughput_gain_percent']:.4f}%.",

        "- Runtime reduction: "
        f"{comparison['runtime_reduction_percent']:.4f}%.",

        "- Average batch latency increase: "
        f"{comparison['average_batch_latency_increase_percent']:.4f}%.",

        "- P95 latency increase: "
        f"{comparison['p95_batch_latency_increase_percent']:.4f}%.",

        "- Additional peak process memory: "
        f"{comparison['peak_process_ram_increase_mib']:.2f} MiB.",

        "- Estimated time saved for 200,000 reviews: "
        f"{comparison['estimated_200k_minutes_saved']:.2f} minutes.",
        "",
        "## Large-scale runtime projections",
        "",
        "| Batch | Review count | Uncached minutes | "
        "Hypothetical cached minutes |",
        "|---:|---:|---:|---:|"
    ])

    for row in projections.to_dict(orient="records"):

        lines.append(
            f"| {row['batch_size']} "
            f"| {row['target_review_count']:,} "
            f"| {row['uncached_inference_minutes']:.2f} "
            f"| {row['hypothetical_cached_inference_minutes']:.2f} |"
        )

    lines.extend([
        "",
        "## Preliminary findings",
        "",
        "- Batch size 16 has the highest observed throughput.",
        "- Batch size 8 remains a competitive alternative.",
        "- Incremental throughput gains diminish at larger batches.",
        "- Batch latency increases with batch size.",
        "- Final production selection remains pending.",
        "",
        "## Generated charts",
        ""
    ])

    for path in sorted(CHARTS_DIR.glob("*.png")):

        lines.append(
            f"![{path.stem}](charts/{path.name})"
        )

    lines.extend([
        "",
        "## Limitations",
        ""
    ])

    for limitation in summary["limitations"]:

        lines.append(f"- {limitation}")

    return "\n".join(lines) + "\n"


# ==========================================================
# 15. MAIN EXECUTION
# ==========================================================

def main():

    print("=" * 75)
    print("INSIGHTFLOW AI - THROUGHPUT AND LATENCY ANALYSIS")
    print("=" * 75)

    df, consolidated_summary = load_results()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHARTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    duplicate_rate = float(
        consolidated_summary["dataset"][
            "duplicate_text_rate_percent"
        ]
    )

    require(
        0 <= duplicate_rate < 100,
        "Invalid sample duplicate rate."
    )

    analysis = calculate_metrics(df)

    projections = calculate_runtime_projections(
        analysis,
        duplicate_rate
    )

    comparison = compare_leading_batches(
        analysis
    )

    plot_throughput(analysis)

    plot_incremental_gain(analysis)

    plot_latency(analysis)

    plot_amortized_time(analysis)

    plot_runtime_projections(projections)

    summary = build_summary(
        analysis,
        comparison,
        duplicate_rate
    )

    analysis.to_csv(
        OUTPUT_DIR / "throughput_latency_analysis.csv",
        index=False,
        float_format="%.8f"
    )

    projections.to_csv(
        OUTPUT_DIR / "runtime_projections.csv",
        index=False,
        float_format="%.8f"
    )

    (
        OUTPUT_DIR / "throughput_latency_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    (
        OUTPUT_DIR / "throughput_latency_report.md"
    ).write_text(
        build_report(
            analysis,
            projections,
            summary
        ),
        encoding="utf-8"
    )

    print("\nTHROUGHPUT AND LATENCY COMPARISON")

    print(
        analysis[
            [
                "batch_size",
                "reviews_per_second",
                "speedup_vs_b01",
                "average_batch_latency_ms",
                "p95_batch_latency_ms",
                "amortized_review_time_ms",
                "incremental_throughput_gain_percent"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nBATCH 8 VS BATCH 16")

    print(json.dumps(
        comparison,
        indent=2
    ))

    print("\nLARGE-SCALE RUNTIME PROJECTIONS")

    print(
        projections[
            [
                "batch_size",
                "target_review_count",
                "uncached_inference_minutes",
                "hypothetical_cached_inference_minutes"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nFastest observed batch size:",
          summary["fastest_observed_batch_size"])

    print("Production configuration: PENDING")

    print("\n" + "=" * 75)
    print("THROUGHPUT AND LATENCY ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
