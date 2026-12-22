
from pathlib import Path
import argparse
import hashlib
import json
import csv


ROOT = Path(__file__).resolve().parent

REPORTS = ROOT / "reports" / "cpu_threads"
RESULTS = ROOT / "results"

MANIFEST = REPORTS / "cpu_thread_manifest.csv"
COMPARISON = REPORTS / "cpu_thread_comparison.csv"
SUMMARY = REPORTS / "cpu_thread_summary.json"
REPORT = REPORTS / "cpu_thread_report.md"

EXPECTED_RUNS = ["T01", "T02", "T03", "T04"]
EXPECTED_THREADS = [2, 4, 6, 8]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_csv(path):
    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def flatten_dictionary(data, prefix=""):

    for key, value in data.items():

        field = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            yield from flatten_dictionary(value, field)
        else:
            yield field, value


def load_sources():

    for path in [
        MANIFEST,
        COMPARISON,
        SUMMARY,
        REPORT,
    ]:

        require(
            path.is_file() and path.stat().st_size > 0,
            f"Missing or empty artifact: {path}"
        )

    manifest = read_csv(MANIFEST)
    comparison = read_csv(COMPARISON)
    summary = read_json(SUMMARY)

    require(
        [row["run"] for row in manifest] == EXPECTED_RUNS,
        "Manifest experiment sequence mismatch"
    )

    require(
        [row["run"] for row in comparison] == EXPECTED_RUNS,
        "Comparison experiment sequence mismatch"
    )

    require(
        [int(row["cpu_threads"]) for row in manifest]
        == EXPECTED_THREADS,
        "CPU-thread configuration mismatch"
    )

    validation = summary["validation"]

    require(
        validation["status"] == "PASS",
        "Consolidated validation failed"
    )

    require(
        validation["verified_experiments"] == 4,
        "Incorrect experiment count"
    )

    require(
        validation["verified_artifact_hashes"] == 8,
        "Incorrect artifact hash count"
    )

    require(
        validation["total_timed_predictions"] == 4000,
        "Incorrect prediction count"
    )

    require(
        validation["minimum_label_agreement_percent"] == 100,
        "Prediction label agreement failed"
    )

    require(
        validation["total_tolerance_violations"] == 0,
        "Numerical tolerance violations detected"
    )

    require(
        sha256(MANIFEST)
        == summary["source_hashes"]["manifest_sha256"].lower(),
        "Manifest SHA256 mismatch"
    )

    details = summary["experiment_details"]

    require(
        [item["run"] for item in details] == EXPECTED_RUNS,
        "Experiment detail sequence mismatch"
    )

    verified_artifacts = 0

    for record, detail in zip(manifest, details):

        run = record["run"]

        metrics_path = RESULTS / record["metrics_file"]
        predictions_path = RESULTS / record["predictions_file"]

        for path, hash_field in [
            (metrics_path, "metrics_sha256"),
            (predictions_path, "predictions_sha256"),
        ]:

            require(
                path.is_file() and path.stat().st_size > 0,
                f"{run}: missing artifact: {path}"
            )

            require(
                sha256(path) == record[hash_field].lower(),
                f"{run}: artifact hash mismatch"
            )

            verified_artifacts += 1

        metrics = read_json(metrics_path)

        require(
            metrics["status"] == "completed",
            f"{run}: incomplete benchmark"
        )

        require(
            metrics["configuration"]["cpu_threads"]
            == int(record["cpu_threads"]),
            f"{run}: CPU-thread mismatch"
        )

        require(
            metrics["resources"] == detail["raw_resources"],
            f"{run}: resource measurements mismatch"
        )

        require(
            metrics["performance"] == detail["raw_performance"],
            f"{run}: performance measurements mismatch"
        )

        print(f"[PASS] {run}: original artifacts verified")

    require(
        verified_artifacts == 8,
        "Expected eight verified artifacts"
    )

    print("[PASS] All consolidated input artifacts verified")

    return manifest, comparison, summary


def show_cpu_fields(summary):

    print("\n" + "=" * 75)
    print("CPU RESOURCE FIELD INVENTORY")
    print("=" * 75)

    common_fields = None

    for experiment in summary["experiment_details"]:

        run = experiment["run"]

        resources = experiment["raw_resources"]

        fields = dict(
            flatten_dictionary(resources)
        )

        cpu_fields = {
            key: value
            for key, value in fields.items()
            if "cpu" in key.lower()
        }

        print(f"\nEXPERIMENT: {run}")
        print("-" * 75)

        if not cpu_fields:
            print("No CPU-named resource fields found.")

        for field, value in sorted(cpu_fields.items()):
            print(f"{field}: {value}")

        if common_fields is None:
            common_fields = set(cpu_fields)
        else:
            common_fields &= set(cpu_fields)

    print("\n" + "=" * 75)
    print("COMMON CPU FIELDS ACROSS ALL FOUR EXPERIMENTS")
    print("=" * 75)

    for field in sorted(common_fields or []):
        print(field)

    if not common_fields:
        print("WARNING: No common CPU measurement fields found.")

    print("\nCPU FIELD INVENTORY COMPLETED SUCCESSFULLY")

    print(
        "CPU utilization mapping remains pending "
        "measurement implementation verification."
    )


def main():

    parser = argparse.ArgumentParser(
        description="InsightFlow AI CPU throughput analysis"
    )

    parser.add_argument(
        "--list-cpu-fields",
        action="store_true",
        help="Inspect recorded CPU measurement fields"
    )

    args = parser.parse_args()

    if not args.list_cpu_fields:
        parser.error(
            "Use --list-cpu-fields. "
            "Full analytical reporting is not implemented yet."
        )

    manifest, comparison, summary = load_sources()

    show_cpu_fields(summary)



# ============================================================
# CPU THROUGHPUT AND UTILIZATION ANALYSIS
# ============================================================

import math
from datetime import datetime, timezone

import pandas as pd
import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


OUTPUT = REPORTS / "throughput_cpu"
CHARTS = OUTPUT / "charts"

LOGICAL_CPUS = 8
MINIMUM_RUNTIME_RAM_GIB = 0.75

CPU_FIELDS = {
    "raw_process": "inference.average_process_cpu_percent",
    "normalized_process": "inference.normalized_process_cpu_percent",
    "average_system": "inference.average_system_cpu_percent",
    "peak_system": "inference.peak_system_cpu_percent",
}

VOLUMES = [100000, 200000, 300000]


def finite_number(value, name):

    require(
        isinstance(value, (int, float, str))
        and not isinstance(value, bool),
        f"Invalid numeric value: {name}"
    )

    number = float(value)

    require(
        math.isfinite(number),
        f"Non-finite numeric value: {name}"
    )

    return number


def validate_percentage(value, name):

    number = finite_number(value, name)

    require(
        0 <= number <= 100,
        f"Invalid percentage: {name} = {number}"
    )

    return number


def extract_cpu_measurements(detail):

    fields = dict(
        flatten_dictionary(detail["raw_resources"])
    )

    run = detail["run"]

    for field in CPU_FIELDS.values():

        require(
            field in fields,
            f"{run}: missing CPU measurement {field}"
        )

    raw = finite_number(
        fields[CPU_FIELDS["raw_process"]],
        f"{run}: raw process CPU"
    )

    normalized = validate_percentage(
        fields[CPU_FIELDS["normalized_process"]],
        f"{run}: normalized process CPU"
    )

    system_average = validate_percentage(
        fields[CPU_FIELDS["average_system"]],
        f"{run}: average system CPU"
    )

    system_peak = validate_percentage(
        fields[CPU_FIELDS["peak_system"]],
        f"{run}: peak system CPU"
    )

    require(
        0 <= raw <= LOGICAL_CPUS * 100,
        f"{run}: invalid raw process CPU"
    )

    require(
        abs(raw / LOGICAL_CPUS - normalized) <= 0.02,
        f"{run}: CPU normalization mismatch"
    )

    require(
        system_peak >= system_average,
        f"{run}: peak CPU below average CPU"
    )

    return {
        "raw_process_cpu_percent": raw,
        "normalized_process_cpu_percent": normalized,
        "average_system_cpu_percent": system_average,
        "peak_system_cpu_percent": system_peak,
        "equivalent_busy_logical_cores":
            normalized / 100 * LOGICAL_CPUS,
        "average_system_cpu_headroom_percent":
            100 - system_average,
    }


def analyze_experiments(manifest, comparison, summary):

    rows = []

    details = summary["experiment_details"]

    require(
        len(manifest) == len(comparison) == len(details) == 4,
        "Expected four complete experiments"
    )

    config = summary["controlled_configuration"]

    require(
        config["batch_size"] == 8,
        "Selected batch size mismatch"
    )

    require(
        config["max_length"] == 128,
        "Maximum token length mismatch"
    )

    require(
        config["offline"] is True,
        "Offline configuration mismatch"
    )

    for record, consolidated, detail in zip(
        manifest, comparison, details
    ):

        run = record["run"]

        require(
            run == consolidated["run"] == detail["run"],
            "Experiment alignment mismatch"
        )

        threads = int(record["cpu_threads"])

        metrics = read_json(
            RESULTS / record["metrics_file"]
        )

        hardware = metrics["hardware"]
        original_config = metrics["configuration"]

        require(
            hardware["logical_cpu_cores"] == LOGICAL_CPUS,
            f"{run}: logical CPU count mismatch"
        )

        require(
            original_config["actual_torch_threads"] == threads,
            f"{run}: actual Torch thread mismatch"
        )

        require(
            original_config["batch_size"] == 8,
            f"{run}: batch size mismatch"
        )

        require(
            original_config["max_length"] == 128,
            f"{run}: token length mismatch"
        )

        require(
            original_config["offline"] is True,
            f"{run}: offline configuration mismatch"
        )

        performance = detail["raw_performance"]
        resources = detail["raw_resources"]

        review_count = int(consolidated["review_count"])

        require(
            review_count == 1000,
            f"{run}: unexpected review count"
        )

        seconds = finite_number(
            performance["inference_seconds"],
            f"{run}: inference duration"
        )

        throughput = finite_number(
            performance["reviews_per_second"],
            f"{run}: throughput"
        )

        require(
            seconds > 0 and throughput > 0,
            f"{run}: invalid performance measurements"
        )

        require(
            math.isclose(
                throughput,
                review_count / seconds,
                rel_tol=0.0001
            ),
            f"{run}: throughput calculation mismatch"
        )

        for key, value in [
            ("inference_seconds", seconds),
            ("reviews_per_second", throughput),
        ]:

            require(
                math.isclose(
                    float(consolidated[key]),
                    value,
                    rel_tol=0.0001,
                    abs_tol=0.0001
                ),
                f"{run}: consolidated {key} mismatch"
            )

        peak_ram = finite_number(
            resources["peak_observed_process_rss_mb"],
            f"{run}: peak process memory"
        )

        minimum_ram = finite_number(
            resources["minimum_observed_available_ram_gb"],
            f"{run}: minimum available RAM"
        )

        initial_ram = finite_number(
            resources["initial_available_ram_gb"],
            f"{run}: initial available RAM"
        )

        require(
            peak_ram > 0,
            f"{run}: invalid process memory"
        )

        require(
            initial_ram >= 3.0,
            f"{run}: startup RAM threshold failed"
        )

        require(
            minimum_ram >= MINIMUM_RUNTIME_RAM_GIB,
            f"{run}: runtime memory threshold failed"
        )

        label_agreement = finite_number(
            consolidated["label_agreement_percent"],
            f"{run}: label agreement"
        )

        maximum_difference = finite_number(
            consolidated["maximum_numerical_difference"],
            f"{run}: numerical difference"
        )

        require(
            label_agreement == 100,
            f"{run}: prediction agreement failed"
        )

        require(
            0 <= maximum_difference <= 0.0001 + 1e-12,
            f"{run}: numerical tolerance exceeded"
        )

        cpu = extract_cpu_measurements(detail)

        row = {
            "run": run,
            "experiment_id": record["experiment_id"],
            "cpu_threads": threads,
            "batch_size": 8,
            "review_count": review_count,
            "inference_seconds": seconds,
            "reviews_per_second": throughput,
            "reviews_per_minute": throughput * 60,
            "reviews_per_hour": throughput * 3600,
            "reviews_per_second_per_thread":
                throughput / threads,
            "amortized_review_time_ms":
                1000 / throughput,
            "average_batch_latency_ms":
                performance["average_batch_latency_seconds"] * 1000,
            "p95_batch_latency_ms":
                performance["p95_batch_latency_seconds"] * 1000,
            "maximum_batch_latency_ms":
                performance["maximum_batch_latency_seconds"] * 1000,
            "initial_available_ram_gib": initial_ram,
            "peak_process_ram_mib": peak_ram,
            "minimum_available_ram_gib": minimum_ram,
            "runtime_memory_headroom_gib":
                minimum_ram - MINIMUM_RUNTIME_RAM_GIB,
            "label_agreement_percent": label_agreement,
            "maximum_numerical_difference": maximum_difference,
            "validation_status": "PASS",
            **cpu,
        }

        rows.append(row)

    frame = pd.DataFrame(rows)

    baseline = frame.iloc[0]

    frame["speedup_vs_t01"] = (
        frame["reviews_per_second"]
        / baseline["reviews_per_second"]
    )

    frame["throughput_gain_vs_t01_percent"] = (
        frame["speedup_vs_t01"] - 1
    ) * 100

    frame["runtime_reduction_vs_t01_percent"] = (
        1 - frame["inference_seconds"]
        / baseline["inference_seconds"]
    ) * 100

    frame["scaling_efficiency_vs_t01_percent"] = (
        frame["speedup_vs_t01"]
        / (frame["cpu_threads"] / baseline["cpu_threads"])
    ) * 100

    frame["incremental_throughput_gain_percent"] = (
        frame["reviews_per_second"].pct_change() * 100
    )

    frame["incremental_scaling_efficiency_percent"] = (
        frame["reviews_per_second"]
        / frame["reviews_per_second"].shift(1)
        / (
            frame["cpu_threads"]
            / frame["cpu_threads"].shift(1)
        )
    ) * 100

    frame["throughput_rank"] = (
        frame["reviews_per_second"]
        .rank(ascending=False, method="min")
        .astype(int)
    )

    return frame


# ============================================================
# LARGE-SCALE RUNTIME PROJECTIONS
# ============================================================

def build_runtime_projections(frame, summary):

    dataset = summary["dataset"]

    total = int(dataset["review_count"])
    unique = int(dataset["unique_review_texts"])

    require(
        0 < unique <= total,
        "Invalid unique review count"
    )

    unique_ratio = unique / total

    rows = []

    for row in frame.to_dict("records"):

        throughput = row["reviews_per_second"]

        for volume in VOLUMES:

            uncached_seconds = volume / throughput

            hypothetical_unique = volume * unique_ratio

            cached_seconds = (
                hypothetical_unique / throughput
            )

            rows.append({
                "run": row["run"],
                "cpu_threads": row["cpu_threads"],
                "review_volume": volume,
                "reviews_per_second": throughput,
                "uncached_inference_seconds":
                    uncached_seconds,
                "uncached_inference_minutes":
                    uncached_seconds / 60,
                "uncached_inference_hours":
                    uncached_seconds / 3600,
                "sample_unique_text_ratio":
                    unique_ratio,
                "hypothetical_unique_reviews":
                    hypothetical_unique,
                "hypothetical_cached_inference_minutes":
                    cached_seconds / 60,
                "hypothetical_minutes_saved":
                    (uncached_seconds - cached_seconds) / 60,
                "projection_type":
                    "INFERENCE_ONLY",
            })

    return pd.DataFrame(rows)


# ============================================================
# REPEATABILITY CANDIDATES
# ============================================================

def identify_repeatability_candidates(frame):

    ranked = frame.sort_values(
        "reviews_per_second",
        ascending=False
    )

    leader = ranked.iloc[0]

    candidates = set(
        ranked.head(2)["cpu_threads"].astype(int)
    )

    # Include another lower-thread configuration if its
    # throughput is within 5% of the observed leader.

    for row in ranked.to_dict("records"):

        relative_throughput = (
            row["reviews_per_second"]
            / leader["reviews_per_second"]
        )

        if (
            row["cpu_threads"] < leader["cpu_threads"]
            and relative_throughput >= 0.95
        ):
            candidates.add(int(row["cpu_threads"]))

    return sorted(candidates)


# ============================================================
# JSON SUMMARY
# ============================================================

def build_analysis_summary(frame, projections, source):

    leader = frame.loc[
        frame["reviews_per_second"].idxmax()
    ]

    memory_leader = frame.loc[
        frame["peak_process_ram_mib"].idxmin()
    ]

    efficiency_leader = frame.loc[
        frame["reviews_per_second_per_thread"].idxmax()
    ]

    candidates = identify_repeatability_candidates(frame)

    experiments = json.loads(
        frame.to_json(orient="records", double_precision=10)
    )

    runtime_records = json.loads(
        projections.to_json(
            orient="records",
            double_precision=10
        )
    )

    return {
        "project": "InsightFlow AI",
        "report_type": "CPU Throughput and Utilization Analysis",
        "generated_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "validation_status": "PASS",
        "experiment_count": len(frame),
        "verified_artifact_hashes": 8,
        "total_timed_predictions":
            int(frame["review_count"].sum()),
        "batch_size": 8,
        "logical_cpu_cores": LOGICAL_CPUS,
        "dataset": source["dataset"],
        "cpu_measurement": {
            "status": "USER_VERIFIED_SOURCE_MAPPING",
            "normalization_mode": "normalized",
            "logical_cpu_cores": LOGICAL_CPUS,
            "source_fields": CPU_FIELDS,
            "measurement_scope": "timed_inference",
            "normalization_formula":
                "raw_process_cpu_percent / logical_cpu_cores",
            "model_loading_excluded": True,
            "normalized_value_used_directly": True,
        },
        "observed_leaders": {
            "highest_throughput": {
                "run": str(leader["run"]),
                "cpu_threads": int(leader["cpu_threads"]),
                "reviews_per_second":
                    float(leader["reviews_per_second"]),
            },
            "lowest_peak_memory": {
                "run": str(memory_leader["run"]),
                "cpu_threads":
                    int(memory_leader["cpu_threads"]),
                "peak_process_ram_mib":
                    float(memory_leader["peak_process_ram_mib"]),
            },
            "highest_throughput_per_thread": {
                "run": str(efficiency_leader["run"]),
                "cpu_threads":
                    int(efficiency_leader["cpu_threads"]),
                "reviews_per_second_per_thread":
                    float(
                        efficiency_leader[
                            "reviews_per_second_per_thread"
                        ]
                    ),
            },
        },
        "repeatability_candidates": candidates,
        "repeatability_policy": {
            "include_top_two_throughput_configurations": True,
            "additional_lower_thread_within_percent": 5,
        },
        "production_selection": {
            "status": "PENDING_REPEATABILITY",
            "selected_cpu_threads": None,
        },
        "source_hashes": {
            "manifest_sha256": sha256(MANIFEST),
            "consolidated_csv_sha256": sha256(COMPARISON),
            "consolidated_summary_sha256": sha256(SUMMARY),
        },
        "experiments": experiments,
        "runtime_projections": runtime_records,
        "limitations": [
            "Initial CPU experiments are single-run observations.",
            "CPU utilization is a sampled average.",
            "Prediction agreement does not establish accuracy.",
            "Runtime projections exclude non-inference overhead.",
            "Full-dataset duplicate ratio remains unverified.",
            "Production CPU configuration requires repeatability.",
        ],
    }


# ============================================================
# MARKDOWN REPORT
# ============================================================

def build_markdown_report(frame, projections, summary):

    lines = [
        "# InsightFlow AI",
        "## CPU Throughput and Utilization Analysis",
        "",
        "### Controlled configuration",
        "",
        "- Batch size: 8",
        "- CPU-thread candidates: 2, 4, 6, 8",
        "- Logical processors: 8",
        "- Reviews per experiment: 1,000",
        "- Total timed predictions: 4,000",
        "- Inference mode: offline CPU",
        "- Prediction caching: disabled",
        "",
        "### Throughput and CPU utilization",
        "",
        "| Run | Threads | Reviews/sec | Process CPU % | "
        "System CPU % | Peak RAM MiB |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in frame.to_dict("records"):

        lines.append(
            f"| {row['run']} "
            f"| {row['cpu_threads']} "
            f"| {row['reviews_per_second']:.4f} "
            f"| {row['normalized_process_cpu_percent']:.2f} "
            f"| {row['average_system_cpu_percent']:.2f} "
            f"| {row['peak_process_ram_mib']:.2f} |"
        )

    lines.extend([
        "",
        "### CPU scaling efficiency",
        "",
        "| Threads | Speedup | Throughput gain % | "
        "Scaling efficiency % | Reviews/sec/thread |",
        "|---:|---:|---:|---:|---:|",
    ])

    for row in frame.to_dict("records"):

        lines.append(
            f"| {row['cpu_threads']} "
            f"| {row['speedup_vs_t01']:.4f} "
            f"| {row['throughput_gain_vs_t01_percent']:.2f} "
            f"| {row['scaling_efficiency_vs_t01_percent']:.2f} "
            f"| {row['reviews_per_second_per_thread']:.4f} |"
        )

    lines.extend([
        "",
        "### Runtime projections",
        "",
        "| Threads | Reviews | Uncached minutes | "
        "Hypothetical cached minutes |",
        "|---:|---:|---:|---:|",
    ])

    for row in projections.to_dict("records"):

        lines.append(
            f"| {row['cpu_threads']} "
            f"| {row['review_volume']:,} "
            f"| {row['uncached_inference_minutes']:.2f} "
            f"| {row['hypothetical_cached_inference_minutes']:.2f} |"
        )

    leader = summary["observed_leaders"]["highest_throughput"]

    candidates = ", ".join(
        str(value)
        for value in summary["repeatability_candidates"]
    )

    lines.extend([
        "",
        "### Observed findings",
        "",
        f"- Highest throughput: {leader['cpu_threads']} threads.",
        f"- Throughput: {leader['reviews_per_second']:.4f} reviews/sec.",
        f"- Repeatability candidates: {candidates} threads.",
        "- Production configuration: pending repeatability.",
        "",
        "### CPU measurement mapping",
        "",
        "- Uses timed-inference measurements only.",
        "- Normalized process CPU is used directly.",
        "- Raw process CPU divided by 8 is cross-checked.",
        "- Model-loading CPU measurements are excluded.",
        "",
        "### Limitations",
        "",
    ])

    for limitation in summary["limitations"]:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "### Next checkpoint",
        "",
        "Section I — Repeatability and resource stability.",
        "",
    ])

    return "\n".join(lines)


# ============================================================
# VISUALIZATION CHARTS
# ============================================================

def save_chart(fig, filename):

    fig.tight_layout()

    path = CHARTS / filename

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[CREATED] {path.name}")


def generate_charts(frame, projections):

    labels = frame["cpu_threads"].astype(str)

    # Chart 01 — Throughput

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        labels,
        frame["reviews_per_second"]
    )

    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_ylim(
        0,
        frame["reviews_per_second"].max() * 1.15
    )

    ax.set_title("CPU Thread Throughput")
    ax.set_xlabel("CPU threads")
    ax.set_ylabel("Reviews per second")

    save_chart(
        fig,
        "01_cpu_thread_throughput.png"
    )

    # Chart 02 — Incremental throughput gain

    incremental = frame.iloc[1:]

    transitions = [
        f"{previous} to {current}"
        for previous, current in zip(
            frame["cpu_threads"].iloc[:-1],
            frame["cpu_threads"].iloc[1:]
        )
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        transitions,
        incremental[
            "incremental_throughput_gain_percent"
        ]
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=3)

    ax.set_ylim(
        0,
        incremental[
            "incremental_throughput_gain_percent"
        ].max() * 1.2
    )

    ax.set_title("Incremental Throughput Gain")
    ax.set_xlabel("CPU thread transition")
    ax.set_ylabel("Throughput improvement (%)")

    save_chart(
        fig,
        "02_incremental_throughput_gain.png"
    )

    # Chart 03 — CPU utilization

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(frame))
    width = 0.25

    ax.bar(
        x - width,
        frame["normalized_process_cpu_percent"],
        width,
        label="Normalized process CPU"
    )

    ax.bar(
        x,
        frame["average_system_cpu_percent"],
        width,
        label="Average system CPU"
    )

    ax.bar(
        x + width,
        frame["peak_system_cpu_percent"],
        width,
        label="Peak system CPU"
    )

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 110)

    ax.set_title("Timed-Inference CPU Utilization")
    ax.set_xlabel("CPU threads")
    ax.set_ylabel("CPU utilization (%)")
    ax.legend()

    save_chart(
        fig,
        "03_cpu_utilization.png"
    )

    # Chart 04 — Scaling efficiency

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        labels,
        frame["scaling_efficiency_vs_t01_percent"],
        marker="o"
    )

    ax.axhline(
        100,
        linestyle="--",
        label="Ideal scaling"
    )

    ax.set_ylim(0, 110)
    ax.set_title("CPU Scaling Efficiency")
    ax.set_xlabel("CPU threads")
    ax.set_ylabel("Scaling efficiency (%)")
    ax.legend()

    save_chart(
        fig,
        "04_cpu_scaling_efficiency.png"
    )

    # Chart 05 — Throughput per configured thread

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        labels,
        frame["reviews_per_second_per_thread"]
    )

    ax.bar_label(bars, fmt="%.2f", padding=3)

    ax.set_ylim(
        0,
        frame[
            "reviews_per_second_per_thread"
        ].max() * 1.15
    )

    ax.set_title("Throughput per Configured CPU Thread")
    ax.set_xlabel("CPU threads")
    ax.set_ylabel("Reviews/sec/thread")

    save_chart(
        fig,
        "05_throughput_per_thread.png"
    )

    # Chart 06 — Runtime projection

    fig, ax = plt.subplots(figsize=(10, 6))

    for threads in frame["cpu_threads"]:

        subset = projections[
            projections["cpu_threads"] == threads
        ]

        ax.plot(
            subset["review_volume"],
            subset["uncached_inference_minutes"],
            marker="o",
            label=f"{threads} threads"
        )

    ax.set_xticks(
        VOLUMES,
        [f"{volume:,}" for volume in VOLUMES]
    )

    ax.set_title("Large-Scale Inference Runtime Projection")
    ax.set_xlabel("Review volume")
    ax.set_ylabel("Estimated inference minutes")
    ax.legend()

    save_chart(
        fig,
        "06_large_scale_runtime_projection.png"
    )


# ============================================================
# REPORT GENERATION
# ============================================================

def write_analysis_reports(frame, projections, summary):

    OUTPUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)

    frame.to_csv(
        OUTPUT / "cpu_throughput_analysis.csv",
        index=False,
        float_format="%.10f"
    )

    projections.to_csv(
        OUTPUT / "cpu_runtime_projections.csv",
        index=False,
        float_format="%.10f"
    )

    (OUTPUT / "cpu_throughput_summary.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    markdown = build_markdown_report(
        frame,
        projections,
        summary
    )

    (OUTPUT / "cpu_throughput_report.md").write_text(
        markdown,
        encoding="utf-8"
    )

    generate_charts(frame, projections)

    expected = [
        OUTPUT / "cpu_throughput_analysis.csv",
        OUTPUT / "cpu_runtime_projections.csv",
        OUTPUT / "cpu_throughput_summary.json",
        OUTPUT / "cpu_throughput_report.md",
        CHARTS / "01_cpu_thread_throughput.png",
        CHARTS / "02_incremental_throughput_gain.png",
        CHARTS / "03_cpu_utilization.png",
        CHARTS / "04_cpu_scaling_efficiency.png",
        CHARTS / "05_throughput_per_thread.png",
        CHARTS / "06_large_scale_runtime_projection.png",
    ]

    for path in expected:

        require(
            path.is_file() and path.stat().st_size > 0,
            f"Missing or empty analytical artifact: {path}"
        )

    print("\n[PASS] All ten analytical artifacts generated")


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="InsightFlow AI CPU throughput analysis"
    )

    parser.add_argument(
        "--list-cpu-fields",
        action="store_true"
    )

    parser.add_argument(
        "--analyze",
        action="store_true"
    )

    parser.add_argument(
        "--confirm-cpu-mapping",
        action="store_true"
    )

    args = parser.parse_args()

    if args.list_cpu_fields == args.analyze:

        parser.error(
            "Choose exactly one of "
            "--list-cpu-fields or --analyze."
        )

    if args.analyze and not args.confirm_cpu_mapping:

        parser.error(
            "Analysis requires --confirm-cpu-mapping."
        )

    manifest, comparison, source = load_sources()

    if args.list_cpu_fields:

        show_cpu_fields(source)
        return

    frame = analyze_experiments(
        manifest,
        comparison,
        source
    )

    projections = build_runtime_projections(
        frame,
        source
    )

    summary = build_analysis_summary(
        frame,
        projections,
        source
    )

    write_analysis_reports(
        frame,
        projections,
        summary
    )

    print("\n" + "=" * 80)
    print("CPU THROUGHPUT ANALYSIS RESULTS")
    print("=" * 80)

    columns = [
        "run",
        "cpu_threads",
        "reviews_per_second",
        "normalized_process_cpu_percent",
        "average_system_cpu_percent",
        "scaling_efficiency_vs_t01_percent",
    ]

    print(
        frame[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nOBSERVED THROUGHPUT LEADER")

    print(
        json.dumps(
            summary["observed_leaders"]["highest_throughput"],
            indent=2
        )
    )

    print(
        "\nREPEATABILITY CANDIDATES:",
        summary["repeatability_candidates"]
    )

    print(
        "\nPRODUCTION SELECTION:",
        summary["production_selection"]["status"]
    )

    print("\nAnalytical reports:", OUTPUT)
    print("Visualization charts:", CHARTS)

    print("\nCPU THROUGHPUT ANALYSIS COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()

