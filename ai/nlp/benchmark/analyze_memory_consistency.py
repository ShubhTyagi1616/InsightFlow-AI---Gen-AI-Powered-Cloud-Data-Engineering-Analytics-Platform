
"""
InsightFlow AI
Section I - Memory and Prediction Consistency Analysis

Analyzes the original verified benchmark experiments.
Produces aggregate resource and prediction reports.

No model inference or external API calls are performed.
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

BASE_DIR = Path(__file__).resolve().parent

RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports"

SOURCE_CSV = REPORTS_DIR / "batch_size_comparison.csv"
SOURCE_JSON = REPORTS_DIR / "batch_size_summary.json"

OUTPUT_DIR = REPORTS_DIR / "memory_consistency"
CHARTS_DIR = OUTPUT_DIR / "charts"

EXPERIMENTS = {
    "B01": "b2_t4_m128_n1000_20261220T060154960142Z",
    "B02": "b4_t4_m128_n1000_20261220T061149842114Z",
    "B03": "b8_t4_m128_n1000_20261220T063844398929Z",
    "B04": "b16_t4_m128_n1000_20261220T120316390668Z"
}

BATCH_SIZES = [2, 4, 8, 16]

REVIEW_COUNT = 1000

RUNTIME_RAM_THRESHOLD = 0.75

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

LABELS = [
    "positive",
    "negative",
    "neutral"
]

BLUE = "#2563EB"
TEAL = "#0D9488"
GREEN = "#16A34A"
RED = "#DC2626"
GRAY = "#94A3B8"
PURPLE = "#7C3AED"
NAVY = "#0F172A"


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


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


# ==========================================================
# 3. LOAD AND VERIFY CONSOLIDATED REPORTS
# ==========================================================

def load_consolidated_results():

    df = pd.read_csv(SOURCE_CSV)

    summary = read_json(SOURCE_JSON)

    require(
        summary["validation"]["status"] == "PASS",
        "Consolidated validation failed."
    )

    require(
        len(df) == 4,
        "Expected four benchmark experiments."
    )

    require(
        df["experiment"].tolist()
        == list(EXPERIMENTS),
        "Unexpected experiment order."
    )

    require(
        df["experiment_id"].tolist()
        == list(EXPERIMENTS.values()),
        "Experiment identifiers mismatch."
    )

    require(
        df["batch_size"].tolist() == BATCH_SIZES,
        "Unexpected batch sizes."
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
        df["review_count"].eq(REVIEW_COUNT).all(),
        "Unexpected review count."
    )

    pd.testing.assert_frame_equal(
        df,
        pd.DataFrame(summary["experiments"]),
        check_dtype=False,
        atol=1e-8,
        rtol=1e-8
    )

    print("[PASS] Consolidated benchmark reports verified")

    return df, summary


# ==========================================================
# 4. LOAD ORIGINAL PREDICTION ARTIFACTS
# ==========================================================

def load_predictions(summary):

    provenance = {
        item["experiment"]: item
        for item in summary["source_artifacts"]
    }

    predictions = {}

    for name, experiment_id in EXPERIMENTS.items():

        metrics_path = RESULTS_DIR / (
            experiment_id + "_metrics.json"
        )

        predictions_path = RESULTS_DIR / (
            experiment_id + "_predictions.csv"
        )

        require(
            metrics_path.is_file(),
            f"{name}: metrics file missing."
        )

        require(
            predictions_path.is_file(),
            f"{name}: predictions file missing."
        )

        require(
            sha256_file(metrics_path)
            == provenance[name]["metrics_sha256"],
            f"{name}: metrics hash mismatch."
        )

        require(
            sha256_file(predictions_path)
            == provenance[name]["predictions_sha256"],
            f"{name}: predictions hash mismatch."
        )

        df = pd.read_csv(
            predictions_path,
            dtype={"review_id": str}
        )

        require(
            len(df) == REVIEW_COUNT,
            f"{name}: prediction count mismatch."
        )

        require(
            df["review_id"].notna().all(),
            f"{name}: missing review IDs."
        )

        require(
            df["review_id"].nunique() == REVIEW_COUNT,
            f"{name}: duplicate review IDs."
        )

        require(
            df["sentiment_label"].isin(LABELS).all(),
            f"{name}: invalid sentiment label."
        )

        require(
            df["model"].eq(MODEL_NAME).all(),
            f"{name}: model identifier mismatch."
        )

        require(
            np.isfinite(
                df[NUMERIC_COLUMNS].to_numpy()
            ).all(),
            f"{name}: invalid numerical values."
        )

        require(
            df["sentiment_score"].between(-1, 1).all(),
            f"{name}: sentiment score out of range."
        )

        require(
            df["confidence"].between(0, 1).all(),
            f"{name}: confidence out of range."
        )

        probabilities = df[
            [
                "positive_probability",
                "neutral_probability",
                "negative_probability"
            ]
        ].to_numpy()

        require(
            ((probabilities >= 0) &
             (probabilities <= 1)).all(),
            f"{name}: probability out of range."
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
                df["confidence"],
                probabilities.max(axis=1),
                atol=NUMERICAL_TOLERANCE,
                rtol=0
            ),
            f"{name}: confidence mismatch."
        )

        require(
            np.allclose(
                df["sentiment_score"],
                probabilities[:, 0] -
                probabilities[:, 2],
                atol=0.0002 + 1e-12,
                rtol=0
            ),
            f"{name}: sentiment score mismatch."
        )

        predictions[name] = df

        print(f"[PASS] {name} original artifacts verified")

    return predictions


# ==========================================================
# 5. ANALYZE MEMORY AND CPU RESOURCES
# ==========================================================

def analyze_memory(source):

    columns = [
        "experiment",
        "experiment_id",
        "batch_size",
        "reviews_per_second",
        "initial_available_ram_gib",
        "peak_process_ram_mib",
        "minimum_available_ram_gib",
        "average_system_cpu_percent",
        "normalized_process_cpu_percent"
    ]

    memory = source[columns].copy()

    numeric = memory.select_dtypes(
        include="number"
    )

    require(
        np.isfinite(numeric.to_numpy()).all(),
        "Invalid resource measurements."
    )

    require(
        memory["peak_process_ram_mib"].gt(0).all(),
        "Invalid peak process memory."
    )

    require(
        memory["reviews_per_second"].gt(0).all(),
        "Invalid throughput."
    )

    require(
        memory["minimum_available_ram_gib"]
        .ge(RUNTIME_RAM_THRESHOLD).all(),
        "Runtime RAM threshold failed."
    )

    for column in [
        "average_system_cpu_percent",
        "normalized_process_cpu_percent"
    ]:

        require(
            memory[column].between(0, 100).all(),
            f"Invalid CPU measurement: {column}"
        )

    baseline_memory = memory.loc[
        0, "peak_process_ram_mib"
    ]

    memory["peak_ram_increase_mib"] = (
        memory["peak_process_ram_mib"]
        - baseline_memory
    )

    memory["peak_ram_increase_percent"] = (
        memory["peak_process_ram_mib"]
        / baseline_memory - 1
    ) * 100

    memory["runtime_threshold_gib"] = (
        RUNTIME_RAM_THRESHOLD
    )

    memory["runtime_headroom_gib"] = (
        memory["minimum_available_ram_gib"]
        - RUNTIME_RAM_THRESHOLD
    )

    memory["peak_process_ram_gib"] = (
        memory["peak_process_ram_mib"] / 1024
    )

    # Descriptive throughput-to-memory ratio.
    # Not a direct measurement of memory bandwidth.

    memory["reviews_per_second_per_gib"] = (
        memory["reviews_per_second"]
        / memory["peak_process_ram_gib"]
    )

    memory["memory_validation_status"] = "PASS"

    print("[PASS] Memory and CPU analysis completed")

    return memory


# ==========================================================
# 6. ANALYZE PREDICTION CONSISTENCY
# ==========================================================

def analyze_consistency(predictions):

    baseline = predictions["B01"]

    rows = []

    for name, current in predictions.items():

        require(
            current["review_id"].tolist()
            == baseline["review_id"].tolist(),
            f"{name}: review IDs or order mismatch."
        )

        matching_labels = int(
            (
                current["sentiment_label"].to_numpy()
                ==
                baseline["sentiment_label"].to_numpy()
            ).sum()
        )

        agreement = (
            matching_labels / REVIEW_COUNT * 100
        )

        require(
            agreement == 100,
            f"{name}: label agreement failed."
        )

        batch_size = BATCH_SIZES[
            list(EXPERIMENTS).index(name)
        ]

        for column in NUMERIC_COLUMNS:

            differences = np.abs(
                current[column].to_numpy()
                -
                baseline[column].to_numpy()
            )

            maximum = float(differences.max())

            mean = float(differences.mean())

            changed_values = int(
                (differences > 1e-12).sum()
            )

            violations = int(
                (
                    differences > NUMERICAL_TOLERANCE
                ).sum()
            )

            require(
                violations == 0,
                f"{name}: {column} tolerance failed."
            )

            rows.append({
                "experiment": name,
                "batch_size": batch_size,
                "reference_experiment": "B01",
                "parameter": column,
                "compared_reviews": REVIEW_COUNT,
                "matching_labels": matching_labels,
                "different_labels":
                    REVIEW_COUNT - matching_labels,
                "label_agreement_percent": agreement,
                "maximum_absolute_difference": maximum,
                "mean_absolute_difference": mean,
                "changed_values": changed_values,
                "tolerance_violations": violations,
                "validation_status": "PASS"
            })

        print(f"[PASS] {name} prediction consistency verified")

    return pd.DataFrame(rows)


# ==========================================================
# 7. ANALYZE SENTIMENT DISTRIBUTION
# ==========================================================

def analyze_distribution(predictions):

    rows = []

    for name, df in predictions.items():

        counts = df[
            "sentiment_label"
        ].value_counts()

        batch_size = BATCH_SIZES[
            list(EXPERIMENTS).index(name)
        ]

        for label in LABELS:

            selected = df.loc[
                df["sentiment_label"] == label
            ]

            count = int(counts.get(label, 0))

            rows.append({
                "experiment": name,
                "batch_size": batch_size,
                "sentiment_label": label,
                "review_count": count,
                "percentage":
                    count / REVIEW_COUNT * 100,
                "average_confidence_percent":
                    float(
                        selected["confidence"].mean()
                        * 100
                    ) if count else None
            })

    distribution = pd.DataFrame(rows)

    pivot = distribution.pivot(
        index="sentiment_label",
        columns="experiment",
        values="review_count"
    )

    for name in EXPERIMENTS:

        require(
            pivot[name].equals(pivot["B01"]),
            f"{name}: sentiment distribution changed."
        )

    print("[PASS] Sentiment distributions verified")

    return distribution


# ==========================================================
# 8. CHART HELPERS
# ==========================================================

def configure_chart(ax, title, ylabel):

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        color=NAVY,
        pad=18
    )

    ax.set_xlabel("Batch size")
    ax.set_ylabel(ylabel)

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_chart(fig, filename):

    fig.tight_layout()

    fig.savefig(
        CHARTS_DIR / filename,
        dpi=200,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVED] {filename}")


# ==========================================================
# 9. GENERATE MEMORY CHARTS
# ==========================================================

def plot_memory(memory):

    labels = memory["batch_size"].astype(str)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        labels,
        memory["peak_process_ram_mib"],
        color=BLUE,
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    configure_chart(
        ax,
        "Peak Observed Process Memory",
        "Memory (MiB)"
    )

    ax.set_ylim(
        0,
        memory["peak_process_ram_mib"].max() * 1.2
    )

    save_chart(
        fig,
        "01_peak_process_memory.png"
    )

    # Available RAM and runtime safety threshold

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        labels,
        memory["minimum_available_ram_gib"],
        color=TEAL,
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=5
    )

    ax.axhline(
        RUNTIME_RAM_THRESHOLD,
        color=RED,
        linestyle="--",
        linewidth=2,
        label="Runtime RAM threshold"
    )

    configure_chart(
        ax,
        "Minimum Available RAM and Safety Threshold",
        "Available system RAM (GiB)"
    )

    ax.set_ylim(
        0,
        memory["minimum_available_ram_gib"].max()
        * 1.25
    )

    ax.legend(frameon=False)

    save_chart(
        fig,
        "02_available_ram_headroom.png"
    )

    # Throughput relative to peak process memory

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        labels,
        memory["reviews_per_second_per_gib"],
        color=PURPLE,
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5
    )

    configure_chart(
        ax,
        "Throughput Relative to Peak Process Memory",
        "Reviews/sec per GiB"
    )

    ax.set_ylim(
        0,
        memory["reviews_per_second_per_gib"].max()
        * 1.2
    )

    save_chart(
        fig,
        "03_memory_throughput_efficiency.png"
    )


# ==========================================================
# 10. GENERATE CONSISTENCY CHARTS
# ==========================================================

def plot_consistency(consistency):

    agreement = consistency.drop_duplicates(
        subset=["experiment"]
    )

    agreement = agreement.loc[
        agreement["experiment"] != "B01"
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        agreement["batch_size"].astype(str),
        agreement["label_agreement_percent"],
        color=GREEN,
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=5
    )

    configure_chart(
        ax,
        "Sentiment Label Agreement Against B01",
        "Label agreement (%)"
    )

    ax.set_ylim(0, 115)

    save_chart(
        fig,
        "04_prediction_consistency.png"
    )

    # Maximum numerical difference matrix

    matrix = consistency.pivot(
        index="parameter",
        columns="experiment",
        values="maximum_absolute_difference"
    )

    matrix = matrix.reindex(
        index=NUMERIC_COLUMNS,
        columns=["B02", "B03", "B04"]
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    image = ax.imshow(
        matrix.to_numpy(),
        cmap="Blues",
        vmin=0,
        vmax=0.0001,
        aspect="auto"
    )

    ax.set_xticks(
        range(len(matrix.columns)),
        labels=matrix.columns
    )

    ax.set_yticks(
        range(len(matrix.index)),
        labels=[
            name.replace("_", " ").title()
            for name in matrix.index
        ]
    )

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            value = matrix.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.4f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value >= 0.00007
                    else NAVY
                )
            )

    ax.set_title(
        "Maximum Numerical Difference Against B01",
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Absolute difference"
    )

    save_chart(
        fig,
        "05_numerical_difference_matrix.png"
    )


# ==========================================================
# 11. GENERATE SENTIMENT DISTRIBUTION CHART
# ==========================================================

def plot_distribution(distribution):

    pivot = distribution.pivot(
        index="batch_size",
        columns="sentiment_label",
        values="review_count"
    )

    pivot = pivot.reindex(columns=LABELS)

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=[GREEN, RED, GRAY],
        width=0.55
    )

    configure_chart(
        ax,
        "Sentiment Distribution Across Batch Sizes",
        "Review records"
    )

    ax.tick_params(
        axis="x",
        rotation=0
    )

    ax.legend(
        title="Sentiment",
        frameon=False
    )

    save_chart(
        fig,
        "06_sentiment_distribution.png"
    )


# ==========================================================
# 12. BUILD SUMMARY
# ==========================================================

def build_summary(
    memory,
    consistency,
    distribution,
    predictions
):

    fastest = memory.loc[
        memory["reviews_per_second"].idxmax()
    ]

    lowest_memory = memory.loc[
        memory["peak_process_ram_mib"].idxmin()
    ]

    alternatives = consistency.loc[
        consistency["experiment"] != "B01"
    ]

    unique_comparisons = alternatives.drop_duplicates(
        subset=["experiment"]
    )

    return {
        "project": "InsightFlow AI",

        "analysis_type":
            "memory_and_prediction_consistency",

        "source_artifacts": {
            "comparison_csv_sha256":
                sha256_file(SOURCE_CSV),
            "summary_json_sha256":
                sha256_file(SOURCE_JSON)
        },

        "experiment_ids": EXPERIMENTS,

        "verified_experiments": 4,

        "memory_analysis": {
            "runtime_threshold_gib":
                RUNTIME_RAM_THRESHOLD,

            "lowest_peak_memory_batch":
                int(lowest_memory["batch_size"]),

            "maximum_observed_peak_ram_mib":
                float(
                    memory["peak_process_ram_mib"].max()
                ),

            "minimum_observed_available_ram_gib":
                float(
                    memory["minimum_available_ram_gib"].min()
                ),

            "minimum_runtime_headroom_gib":
                float(
                    memory["runtime_headroom_gib"].min()
                ),

            "maximum_peak_ram_increase_percent":
                float(
                    memory["peak_ram_increase_percent"].max()
                ),

            "all_memory_checks_passed": True
        },

        "prediction_analysis": {
            "reference_experiment": "B01",

            "total_timed_predictions": 4000,

            "alternative_label_comparisons":
                int(
                    unique_comparisons[
                        "compared_reviews"
                    ].sum()
                ),

            "different_labels":
                int(
                    unique_comparisons[
                        "different_labels"
                    ].sum()
                ),

            "minimum_label_agreement_percent":
                float(
                    alternatives[
                        "label_agreement_percent"
                    ].min()
                ),

            "maximum_numerical_difference":
                float(
                    alternatives[
                        "maximum_absolute_difference"
                    ].max()
                ),

            "numerical_tolerance": 0.0001,

            "tolerance_violations":
                int(
                    alternatives[
                        "tolerance_violations"
                    ].sum()
                ),

            "average_confidence_by_experiment": {
                name: float(
                    df["confidence"].mean() * 100
                )
                for name, df in predictions.items()
            }
        },

        "sentiment_distribution":
            json.loads(
                distribution.to_json(orient="records")
            ),

        "production_selection": {
            "status": "pending",

            "fastest_observed_batch":
                int(fastest["batch_size"]),

            "provisional_candidate": 16,

            "fallback_candidate": 8,

            "final_selection_section": "J"
        },

        "limitations": [
            "Memory measurements are sampled observations.",
            "Short runs do not prove sustained stability.",
            "System memory conditions differ between runs.",
            "Prediction consistency is not classification accuracy.",
            "Numerical comparisons use stored rounded predictions.",
            "One original run per batch size.",
            "CPU-thread optimization remains pending."
        ],

        "validation_status": "PASS"
    }


# ==========================================================
# 13. BUILD HUMAN-READABLE REPORT
# ==========================================================

def build_report(memory, consistency, summary):

    lines = [
        "# InsightFlow AI - Memory and Prediction Consistency",
        "",
        "## Memory analysis",
        "",
        "| Batch | Peak RAM MiB | Minimum available GiB | "
        "Headroom GiB | Status |",
        "|---:|---:|---:|---:|---|"
    ]

    for row in memory.to_dict(orient="records"):

        lines.append(
            f"| {row['batch_size']} "
            f"| {row['peak_process_ram_mib']:.2f} "
            f"| {row['minimum_available_ram_gib']:.3f} "
            f"| {row['runtime_headroom_gib']:.3f} "
            f"| {row['memory_validation_status']} |"
        )

    lines.extend([
        "",
        "## Prediction consistency",
        "",
        "| Experiment | Parameter | Max difference | "
        "Mean difference | Status |",
        "|---|---|---:|---:|---|"
    ])

    for row in consistency.to_dict(orient="records"):

        lines.append(
            f"| {row['experiment']} "
            f"| {row['parameter']} "
            f"| {row['maximum_absolute_difference']:.8f} "
            f"| {row['mean_absolute_difference']:.8f} "
            f"| {row['validation_status']} |"
        )

    lines.extend([
        "",
        "## Findings",
        "",
        "- All four observed memory checks passed.",
        "- All alternative sentiment labels matched B01.",
        "- All numerical differences were within tolerance.",
        "- Batch 16 remains the observed throughput leader.",
        "- Batch 8 remains a competitive alternative.",
        "- Final batch-size selection is pending.",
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
# 14. MAIN EXECUTION
# ==========================================================

def main():

    print("=" * 75)
    print("INSIGHTFLOW AI - MEMORY AND CONSISTENCY ANALYSIS")
    print("=" * 75)

    source, consolidated_summary = (
        load_consolidated_results()
    )

    predictions = load_predictions(
        consolidated_summary
    )

    memory = analyze_memory(source)

    consistency = analyze_consistency(
        predictions
    )

    distribution = analyze_distribution(
        predictions
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHARTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    plot_memory(memory)

    plot_consistency(consistency)

    plot_distribution(distribution)

    summary = build_summary(
        memory,
        consistency,
        distribution,
        predictions
    )

    memory.to_csv(
        OUTPUT_DIR / "memory_analysis.csv",
        index=False,
        float_format="%.10f"
    )

    consistency.to_csv(
        OUTPUT_DIR / "prediction_consistency.csv",
        index=False,
        float_format="%.10f"
    )

    distribution.to_csv(
        OUTPUT_DIR / "sentiment_distribution.csv",
        index=False,
        float_format="%.10f"
    )

    (
        OUTPUT_DIR / "memory_consistency_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    (
        OUTPUT_DIR / "memory_consistency_report.md"
    ).write_text(
        build_report(
            memory,
            consistency,
            summary
        ),
        encoding="utf-8"
    )

    print("\nMEMORY ANALYSIS")

    print(
        memory[
            [
                "experiment",
                "batch_size",
                "peak_process_ram_mib",
                "minimum_available_ram_gib",
                "runtime_headroom_gib",
                "peak_ram_increase_percent",
                "reviews_per_second_per_gib"
            ]
        ].round(4).to_string(index=False)
    )

    print("\nPREDICTION CONSISTENCY")

    print(
        consistency[
            [
                "experiment",
                "parameter",
                "maximum_absolute_difference",
                "changed_values",
                "tolerance_violations",
                "validation_status"
            ]
        ].to_string(index=False)
    )

    print("\nSUMMARY")

    print(json.dumps(
        summary,
        indent=2
    ))

    print("\n" + "=" * 75)
    print("MEMORY AND CONSISTENCY ANALYSIS COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
