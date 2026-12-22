
from pathlib import Path
from datetime import datetime, timezone

import csv
import hashlib
import json
import math

import pandas as pd
import numpy as np

from PIL import Image


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results"

REPORTS = ROOT / "reports" / "cpu_threads"

OUTPUT = REPORTS / "throughput_cpu"

CHARTS = OUTPUT / "charts"

MANIFEST = REPORTS / "cpu_thread_manifest.csv"

CONSOLIDATED_CSV = REPORTS / "cpu_thread_comparison.csv"

CONSOLIDATED_JSON = REPORTS / "cpu_thread_summary.json"

ANALYSIS_CSV = OUTPUT / "cpu_throughput_analysis.csv"

RUNTIME_CSV = OUTPUT / "cpu_runtime_projections.csv"

SUMMARY_JSON = OUTPUT / "cpu_throughput_summary.json"

MARKDOWN = OUTPUT / "cpu_throughput_report.md"

VALIDATION_OUTPUT = OUTPUT / "validation"

EXPECTED_RUNS = ["T01", "T02", "T03", "T04"]

EXPECTED_THREADS = [2, 4, 6, 8]

EXPECTED_VOLUMES = [100000, 200000, 300000]

LOGICAL_CPUS = 8

EXPECTED_BATCH = 8

EXPECTED_REVIEWS = 1000

EXPECTED_MAX_LENGTH = 128

NUMERICAL_TOLERANCE = 0.0001 + 1e-12

CHECKS = []


# ============================================================
# INDEPENDENT VALIDATION UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def close(actual, expected, name, tolerance=1e-7):

    actual = float(actual)
    expected = float(expected)

    require(
        math.isfinite(actual)
        and math.isfinite(expected),
        f"{name}: non-finite value"
    )

    require(
        math.isclose(
            actual,
            expected,
            rel_tol=1e-9,
            abs_tol=tolerance
        ),
        f"{name}: actual={actual}, expected={expected}"
    )


def passed(check_id, description):

    CHECKS.append({
        "check_id": check_id,
        "description": description,
        "status": "PASS",
    })

    print(f"[PASS] {check_id} - {description}")


# ============================================================
# V01 - ARTIFACT INVENTORY
# ============================================================

def validate_inventory():

    expected_reports = [
        ANALYSIS_CSV,
        RUNTIME_CSV,
        SUMMARY_JSON,
        MARKDOWN,
    ]

    expected_charts = [
        CHARTS / "01_cpu_thread_throughput.png",
        CHARTS / "02_incremental_throughput_gain.png",
        CHARTS / "03_cpu_utilization.png",
        CHARTS / "04_cpu_scaling_efficiency.png",
        CHARTS / "05_throughput_per_thread.png",
        CHARTS / "06_large_scale_runtime_projection.png",
    ]

    for path in expected_reports + expected_charts:

        require(
            path.is_file()
            and path.stat().st_size > 0,
            f"Missing or empty artifact: {path}"
        )

    for path in expected_charts:

        with Image.open(path) as image:

            require(
                image.format == "PNG",
                f"Invalid image format: {path.name}"
            )

            image.verify()

    require(
        len({
            sha256(path)
            for path in expected_charts
        }) == 6,
        "Duplicate chart contents"
    )

    passed(
        "V01",
        "All ten analytical artifacts verified"
    )

    return expected_reports + expected_charts


# ============================================================
# V02 - SOURCE INTEGRITY
# ============================================================

def validate_source_integrity(summary):

    source_hashes = summary["source_hashes"]

    sources = {
        "manifest_sha256": MANIFEST,
        "consolidated_csv_sha256": CONSOLIDATED_CSV,
        "consolidated_summary_sha256": CONSOLIDATED_JSON,
    }

    for key, path in sources.items():

        require(
            sha256(path).lower()
            == source_hashes[key].lower(),
            f"Source hash mismatch: {path.name}"
        )

    manifest = read_csv(MANIFEST)

    require(
        [row["run"] for row in manifest]
        == EXPECTED_RUNS,
        "Manifest experiment sequence mismatch"
    )

    require(
        [
            int(row["cpu_threads"])
            for row in manifest
        ] == EXPECTED_THREADS,
        "Manifest CPU-thread sequence mismatch"
    )

    originals = {}

    verified_hashes = 0

    for row in manifest:

        run = row["run"]

        metrics_path = RESULTS / row["metrics_file"]

        predictions_path = RESULTS / row["predictions_file"]

        for path, hash_field in [
            (metrics_path, "metrics_sha256"),
            (predictions_path, "predictions_sha256"),
        ]:

            require(
                path.is_file(),
                f"Missing original artifact: {path}"
            )

            require(
                sha256(path).lower()
                == row[hash_field].lower(),
                f"Original artifact hash mismatch: {path.name}"
            )

            verified_hashes += 1

        originals[run] = {
            "metrics": read_json(metrics_path),
            "predictions": pd.read_csv(
                predictions_path,
                dtype={"review_id": str}
            ),
        }

    require(
        verified_hashes == 8,
        "Expected eight original artifact hashes"
    )

    passed(
        "V02",
        "Three source hashes and eight original hashes verified"
    )

    return manifest, originals


# ============================================================
# V03 - ORIGINAL CONFIGURATION
# ============================================================

def validate_configuration(
    analysis,
    manifest,
    originals,
    consolidated
):

    require(
        analysis["run"].tolist() == EXPECTED_RUNS,
        "Analysis experiment sequence mismatch"
    )

    require(
        analysis["cpu_threads"].tolist()
        == EXPECTED_THREADS,
        "Analysis CPU-thread sequence mismatch"
    )

    dataset_hash = consolidated["dataset"]["sha256"]

    for row in manifest:

        run = row["run"]

        metrics = originals[run]["metrics"]

        config = metrics["configuration"]

        threads = int(row["cpu_threads"])

        require(
            metrics["status"] == "completed",
            f"{run}: incomplete original experiment"
        )

        require(
            metrics["sample_sha256"].lower()
            == dataset_hash.lower(),
            f"{run}: benchmark dataset mismatch"
        )

        expected_config = {
            "batch_size": EXPECTED_BATCH,
            "cpu_threads": threads,
            "actual_torch_threads": threads,
            "max_length": EXPECTED_MAX_LENGTH,
            "review_count": EXPECTED_REVIEWS,
            "unique_review_texts": 219,
            "warmup_reviews": 8,
            "offline": True,
        }

        for key, expected in expected_config.items():

            require(
                config[key] == expected,
                f"{run}: configuration mismatch: {key}"
            )

        require(
            metrics["hardware"]["logical_cpu_cores"]
            == LOGICAL_CPUS,
            f"{run}: logical processor mismatch"
        )

        report_row = analysis.loc[
            analysis["run"] == run
        ].iloc[0]

        require(
            report_row["experiment_id"]
            == row["experiment_id"],
            f"{run}: experiment ID mismatch"
        )

        require(
            report_row["batch_size"] == EXPECTED_BATCH
            and report_row["review_count"] == EXPECTED_REVIEWS,
            f"{run}: report configuration mismatch"
        )

    passed(
        "V03",
        "Original controlled benchmark configurations verified"
    )


# ============================================================
# V04 - THROUGHPUT AND LATENCY
# ============================================================

def validate_throughput(analysis, originals):

    for row in analysis.to_dict("records"):

        run = row["run"]

        performance = originals[run][
            "metrics"
        ]["performance"]

        duration = float(
            performance["inference_seconds"]
        )

        throughput = float(
            performance["reviews_per_second"]
        )

        require(
            duration > 0 and throughput > 0,
            f"{run}: invalid original performance"
        )

        close(
            row["inference_seconds"],
            duration,
            f"{run}: inference duration"
        )

        close(
            row["reviews_per_second"],
            throughput,
            f"{run}: original throughput"
        )

        # Original measurements were rounded.
        require(
            math.isclose(
                throughput,
                EXPECTED_REVIEWS / duration,
                rel_tol=0.0001
            ),
            f"{run}: throughput formula mismatch"
        )

        expected = {
            "reviews_per_minute": throughput * 60,
            "reviews_per_hour": throughput * 3600,
            "reviews_per_second_per_thread":
                throughput / row["cpu_threads"],
            "amortized_review_time_ms":
                1000 / throughput,
            "average_batch_latency_ms":
                performance[
                    "average_batch_latency_seconds"
                ] * 1000,
            "p95_batch_latency_ms":
                performance[
                    "p95_batch_latency_seconds"
                ] * 1000,
            "maximum_batch_latency_ms":
                performance[
                    "maximum_batch_latency_seconds"
                ] * 1000,
        }

        for key, value in expected.items():

            close(
                row[key],
                value,
                f"{run}: {key}"
            )

        require(
            row["average_batch_latency_ms"] > 0
            and row["p95_batch_latency_ms"] > 0,
            f"{run}: invalid batch latency"
        )

        require(
            row["maximum_batch_latency_ms"]
            >= max(
                row["average_batch_latency_ms"],
                row["p95_batch_latency_ms"]
            ),
            f"{run}: invalid latency ordering"
        )

    passed(
        "V04",
        "Throughput and latency independently recalculated"
    )


# ============================================================
# V05 - CPU UTILIZATION
# ============================================================

def validate_cpu(analysis, originals, summary):

    mapping = summary["cpu_measurement"]

    require(
        mapping["normalization_mode"] == "normalized"
        and mapping["measurement_scope"] == "timed_inference"
        and mapping["normalized_value_used_directly"] is True
        and mapping["model_loading_excluded"] is True,
        "Incorrect CPU measurement mapping"
    )

    expected_fields = {
        "raw_process":
            "inference.average_process_cpu_percent",
        "normalized_process":
            "inference.normalized_process_cpu_percent",
        "average_system":
            "inference.average_system_cpu_percent",
        "peak_system":
            "inference.peak_system_cpu_percent",
    }

    require(
        mapping["source_fields"] == expected_fields,
        "CPU source-field mapping mismatch"
    )

    for row in analysis.to_dict("records"):

        run = row["run"]

        resources = originals[run][
            "metrics"
        ]["resources"]["inference"]

        raw = resources[
            "average_process_cpu_percent"
        ]

        normalized = resources[
            "normalized_process_cpu_percent"
        ]

        system = resources[
            "average_system_cpu_percent"
        ]

        peak = resources[
            "peak_system_cpu_percent"
        ]

        expected = {
            "raw_process_cpu_percent": raw,
            "normalized_process_cpu_percent": normalized,
            "average_system_cpu_percent": system,
            "peak_system_cpu_percent": peak,
            "equivalent_busy_logical_cores":
                normalized * LOGICAL_CPUS / 100,
            "average_system_cpu_headroom_percent":
                100 - system,
        }

        for key, value in expected.items():

            close(
                row[key],
                value,
                f"{run}: {key}"
            )

        require(
            0 <= normalized <= 100
            and 0 <= system <= peak <= 100,
            f"{run}: invalid CPU percentage"
        )

        close(
            normalized,
            raw / LOGICAL_CPUS,
            f"{run}: CPU normalization",
            tolerance=0.02
        )

    passed(
        "V05",
        "CPU utilization and normalization verified"
    )


# ============================================================
# V06 - MEMORY AND PREDICTION CONSISTENCY
# ============================================================

def validate_memory_predictions(
    analysis,
    originals,
    consolidated
):

    baseline_id = consolidated[
        "controlled_configuration"
    ]["baseline_experiment"]

    baseline_path = RESULTS / (
        f"{baseline_id}_predictions.csv"
    )

    require(
        baseline_path.is_file(),
        "Original prediction baseline not found"
    )

    require(
        sha256(baseline_path).lower()
        == consolidated["source_hashes"][
            "baseline_sha256"
        ].lower(),
        "Original prediction baseline hash mismatch"
    )

    baseline = pd.read_csv(
        baseline_path,
        dtype={"review_id": str}
    )

    numeric_columns = [
        "sentiment_score",
        "confidence",
        "positive_probability",
        "neutral_probability",
        "negative_probability",
    ]

    require(
        len(baseline) == EXPECTED_REVIEWS
        and baseline["review_id"].is_unique
        and baseline["review_id"].notna().all(),
        "Invalid baseline prediction IDs"
    )

    baseline_values = baseline[
        numeric_columns
    ].to_numpy(dtype=float)

    require(
        np.isfinite(baseline_values).all(),
        "Invalid baseline numeric predictions"
    )

    for row in analysis.to_dict("records"):

        run = row["run"]

        resources = originals[run][
            "metrics"
        ]["resources"]

        expected_memory = {
            "initial_available_ram_gib":
                resources["initial_available_ram_gb"],
            "peak_process_ram_mib":
                resources["peak_observed_process_rss_mb"],
            "minimum_available_ram_gib":
                resources["minimum_observed_available_ram_gb"],
            "runtime_memory_headroom_gib":
                resources[
                    "minimum_observed_available_ram_gb"
                ] - 0.75,
        }

        for key, value in expected_memory.items():

            close(
                row[key],
                value,
                f"{run}: {key}"
            )

        require(
            row["initial_available_ram_gib"] >= 3.0,
            f"{run}: startup memory threshold failed"
        )

        require(
            row["minimum_available_ram_gib"] >= 0.75,
            f"{run}: runtime memory threshold failed"
        )

        predictions = originals[run]["predictions"]

        require(
            len(predictions) == EXPECTED_REVIEWS
            and predictions["review_id"].is_unique
            and predictions["review_id"].notna().all(),
            f"{run}: invalid prediction IDs"
        )

        require(
            predictions["review_id"].tolist()
            == baseline["review_id"].tolist(),
            f"{run}: prediction ID alignment mismatch"
        )

        require(
            predictions["model"].tolist()
            == baseline["model"].tolist(),
            f"{run}: prediction model mismatch"
        )

        labels = predictions["sentiment_label"]

        require(
            labels.isin([
                "positive",
                "neutral",
                "negative"
            ]).all(),
            f"{run}: invalid sentiment labels"
        )

        agreement = float(
            (
                labels
                == baseline["sentiment_label"]
            ).mean() * 100
        )

        values = predictions[
            numeric_columns
        ].to_numpy(dtype=float)

        require(
            np.isfinite(values).all(),
            f"{run}: non-finite prediction values"
        )

        require(
            predictions["sentiment_score"]
            .between(-1, 1).all(),
            f"{run}: invalid sentiment score"
        )

        require(
            predictions[numeric_columns[1:]]
            .apply(lambda col: col.between(0, 1))
            .all().all(),
            f"{run}: invalid confidence or probability"
        )

        probabilities = predictions[[
            "positive_probability",
            "neutral_probability",
            "negative_probability",
        ]].to_numpy(dtype=float)

        require(
            np.allclose(
                probabilities.sum(axis=1),
                1,
                atol=0.0002,
                rtol=0
            ),
            f"{run}: probability sum mismatch"
        )

        require(
            np.allclose(
                predictions["confidence"],
                probabilities.max(axis=1),
                atol=0.0001 + 1e-12,
                rtol=0
            ),
            f"{run}: confidence mismatch"
        )

        require(
            np.allclose(
                predictions["sentiment_score"],
                probabilities[:, 0] - probabilities[:, 2],
                atol=0.0002 + 1e-12,
                rtol=0
            ),
            f"{run}: sentiment score mismatch"
        )

        maximum_difference = float(
            np.abs(
                values - baseline_values
            ).max()
        )

        require(
            agreement == 100,
            f"{run}: label agreement failed"
        )

        require(
            maximum_difference <= NUMERICAL_TOLERANCE,
            f"{run}: numerical tolerance exceeded"
        )

        close(
            row["label_agreement_percent"],
            agreement,
            f"{run}: reported label agreement"
        )

        close(
            row["maximum_numerical_difference"],
            maximum_difference,
            f"{run}: reported numerical difference"
        )

        require(
            row["validation_status"] == "PASS",
            f"{run}: invalid validation status"
        )

    passed(
        "V06",
        "Memory and all 4,000 predictions independently verified"
    )


# ============================================================
# V07 - SCALING EFFICIENCY
# ============================================================

def validate_scaling(analysis):

    records = analysis.to_dict("records")

    baseline = records[0]

    ordered = sorted(
        records,
        key=lambda row: row["reviews_per_second"],
        reverse=True
    )

    ranks = {
        row["run"]: index + 1
        for index, row in enumerate(ordered)
    }

    for index, row in enumerate(records):

        run = row["run"]

        speedup = (
            row["reviews_per_second"]
            / baseline["reviews_per_second"]
        )

        expected = {
            "speedup_vs_t01": speedup,
            "throughput_gain_vs_t01_percent":
                (speedup - 1) * 100,
            "runtime_reduction_vs_t01_percent":
                (
                    1 - row["inference_seconds"]
                    / baseline["inference_seconds"]
                ) * 100,
            "scaling_efficiency_vs_t01_percent":
                speedup * 2 / row["cpu_threads"] * 100,
            "throughput_rank": ranks[run],
        }

        for key, value in expected.items():

            close(
                row[key],
                value,
                f"{run}: {key}"
            )

        if index == 0:

            require(
                pd.isna(
                    row["incremental_throughput_gain_percent"]
                ),
                "Baseline incremental gain must be empty"
            )

            require(
                pd.isna(
                    row["incremental_scaling_efficiency_percent"]
                ),
                "Baseline incremental efficiency must be empty"
            )

        else:

            previous = records[index - 1]

            ratio = (
                row["reviews_per_second"]
                / previous["reviews_per_second"]
            )

            close(
                row["incremental_throughput_gain_percent"],
                (ratio - 1) * 100,
                f"{run}: incremental throughput gain"
            )

            close(
                row["incremental_scaling_efficiency_percent"],
                ratio
                * previous["cpu_threads"]
                / row["cpu_threads"]
                * 100,
                f"{run}: incremental scaling efficiency"
            )

    passed(
        "V07",
        "Speedup, throughput gains and scaling efficiency verified"
    )


# ============================================================
# V08 - RUNTIME PROJECTIONS
# ============================================================

def validate_projections(
    analysis,
    runtime,
    consolidated
):

    expected_pairs = {
        (threads, volume)
        for threads in EXPECTED_THREADS
        for volume in EXPECTED_VOLUMES
    }

    actual_pairs = set(
        zip(
            runtime["cpu_threads"],
            runtime["review_volume"]
        )
    )

    require(
        len(runtime) == 12
        and actual_pairs == expected_pairs,
        "Runtime projection coverage mismatch"
    )

    dataset = consolidated["dataset"]

    unique_ratio = (
        dataset["unique_review_texts"]
        / dataset["review_count"]
    )

    require(
        0 < unique_ratio <= 1,
        "Invalid unique-text ratio"
    )

    for row in runtime.to_dict("records"):

        run = row["run"]

        original = analysis.loc[
            analysis["run"] == run
        ].iloc[0]

        require(
            row["cpu_threads"] == original["cpu_threads"],
            f"{run}: projection thread mismatch"
        )

        volume = row["review_volume"]

        throughput = original["reviews_per_second"]

        seconds = volume / throughput

        cached_seconds = (
            volume * unique_ratio / throughput
        )

        expected = {
            "reviews_per_second": throughput,
            "uncached_inference_seconds": seconds,
            "uncached_inference_minutes": seconds / 60,
            "uncached_inference_hours": seconds / 3600,
            "sample_unique_text_ratio": unique_ratio,
            "hypothetical_unique_reviews":
                volume * unique_ratio,
            "hypothetical_cached_inference_minutes":
                cached_seconds / 60,
            "hypothetical_minutes_saved":
                (seconds - cached_seconds) / 60,
        }

        for key, value in expected.items():

            close(
                row[key],
                value,
                f"{run}/{volume}: {key}"
            )

        require(
            row["projection_type"] == "INFERENCE_ONLY",
            f"{run}: incorrect projection classification"
        )

    passed(
        "V08",
        "All twelve runtime projections recalculated"
    )


# ============================================================
# V09 - CSV AND JSON CONSISTENCY
# ============================================================

def compare_records(frame, records, name):

    require(
        len(frame) == len(records),
        f"{name}: record count mismatch"
    )

    for index, (csv_row, json_row) in enumerate(
        zip(frame.to_dict("records"), records)
    ):

        require(
            set(csv_row) == set(json_row),
            f"{name}: column mismatch at row {index}"
        )

        for key, actual in csv_row.items():

            expected = json_row[key]

            if pd.isna(actual):

                require(
                    expected is None,
                    f"{name}: null mismatch: {key}"
                )

            elif isinstance(
                actual,
                (int, float, np.number)
            ):

                close(
                    actual,
                    expected,
                    f"{name}: row {index}: {key}"
                )

            else:

                require(
                    actual == expected,
                    f"{name}: value mismatch: {key}"
                )


def validate_consistency(
    analysis,
    runtime,
    summary
):

    compare_records(
        analysis,
        summary["experiments"],
        "CPU analysis"
    )

    compare_records(
        runtime,
        summary["runtime_projections"],
        "Runtime projections"
    )

    require(
        summary["validation_status"] == "PASS"
        and summary["experiment_count"] == 4
        and summary["verified_artifact_hashes"] == 8
        and summary["total_timed_predictions"] == 4000,
        "JSON validation metadata mismatch"
    )

    require(
        summary["batch_size"] == EXPECTED_BATCH
        and summary["logical_cpu_cores"] == LOGICAL_CPUS,
        "JSON configuration mismatch"
    )

    report = MARKDOWN.read_text(
        encoding="utf-8-sig"
    )

    required_sections = [
        "### Controlled configuration",
        "### Throughput and CPU utilization",
        "### CPU scaling efficiency",
        "### Runtime projections",
        "### Observed findings",
        "### CPU measurement mapping",
        "### Limitations",
        "### Next checkpoint",
    ]

    for section in required_sections:

        require(
            section in report,
            f"Missing Markdown section: {section}"
        )

    for row in analysis.to_dict("records"):

        expected_line = (
            f"| {row['run']} "
            f"| {row['cpu_threads']} "
            f"| {row['reviews_per_second']:.4f} "
            f"| {row['normalized_process_cpu_percent']:.2f} "
            f"| {row['average_system_cpu_percent']:.2f} "
            f"| {row['peak_process_ram_mib']:.2f} |"
        )

        require(
            expected_line in report,
            f"Markdown performance mismatch: {row['run']}"
        )

    passed(
        "V09",
        "CSV, JSON and key Markdown measurements agree"
    )


# ============================================================
# V10 - PERFORMANCE LEADERS AND SELECTION
# ============================================================

def validate_selection(analysis, summary):

    records = analysis.to_dict("records")

    fastest = max(
        records,
        key=lambda row: row["reviews_per_second"]
    )

    memory = min(
        records,
        key=lambda row: row["peak_process_ram_mib"]
    )

    efficient = max(
        records,
        key=lambda row: row[
            "reviews_per_second_per_thread"
        ]
    )

    leaders = summary["observed_leaders"]

    for name, expected, metric in [
        (
            "highest_throughput",
            fastest,
            "reviews_per_second"
        ),
        (
            "lowest_peak_memory",
            memory,
            "peak_process_ram_mib"
        ),
        (
            "highest_throughput_per_thread",
            efficient,
            "reviews_per_second_per_thread"
        ),
    ]:

        actual = leaders[name]

        require(
            actual["run"] == expected["run"]
            and actual["cpu_threads"]
            == expected["cpu_threads"],
            f"Incorrect performance leader: {name}"
        )

        close(
            actual[metric],
            expected[metric],
            f"Leader metric: {name}"
        )

    policy = summary["repeatability_policy"]

    require(
        policy["include_top_two_throughput_configurations"]
        is True
        and policy["additional_lower_thread_within_percent"]
        == 5,
        "Unexpected repeatability selection policy"
    )

    ranked = sorted(
        records,
        key=lambda row: row["reviews_per_second"],
        reverse=True
    )

    candidates = {
        row["cpu_threads"]
        for row in ranked[:2]
    }

    threshold = fastest["reviews_per_second"] * 0.95

    for row in records:

        if (
            row["cpu_threads"] < fastest["cpu_threads"]
            and row["reviews_per_second"] >= threshold
        ):

            candidates.add(row["cpu_threads"])

    candidates = sorted(candidates)

    require(
        summary["repeatability_candidates"] == candidates,
        "Repeatability candidate mismatch"
    )

    require(
        candidates == [6, 8],
        "Unexpected candidates for current measurements"
    )

    production = summary["production_selection"]

    require(
        production["status"] == "PENDING_REPEATABILITY"
        and production["selected_cpu_threads"] is None,
        "Production CPU selection finalized prematurely"
    )

    passed(
        "V10",
        "Performance leaders and repeatability policy verified"
    )

    return candidates


# ============================================================
# VALIDATION REPORT
# ============================================================

def write_validation_report(
    artifacts,
    candidates
):

    VALIDATION_OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    require(
        len(CHECKS) == 10,
        "Expected ten completed validation categories"
    )

    report = {
        "project": "InsightFlow AI",
        "checkpoint": "H.10",
        "report_type": "Independent Analytical Validation",
        "generated_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "validation_status": "PASS",
        "total_checks": len(CHECKS),
        "passed_checks": len(CHECKS),
        "failed_checks": 0,
        "verified_analytical_artifacts": len(artifacts),
        "verified_original_artifact_hashes": 8,
        "verified_consolidated_source_hashes": 3,
        "verified_baseline_prediction_hashes": 1,
        "verified_experiments": 4,
        "verified_predictions": 4000,
        "verified_runtime_projections": 12,
        "repeatability_candidates": candidates,
        "production_selection": "PENDING_REPEATABILITY",
        "checks": CHECKS,
        "artifact_hashes": {
            str(path.relative_to(OUTPUT)): sha256(path)
            for path in artifacts
        },
        "limitations": [
            "Validation does not establish sentiment accuracy.",
            "Chart integrity checks do not verify plotted pixels against source values.",
            "Runtime projections are inference-only estimates.",
            "Production selection requires repeatability testing.",
        ],
    }

    path = (
        VALIDATION_OUTPUT
        / "cpu_independent_validation.json"
    )

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print(f"\nValidation report: {path}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    CHECKS.clear()

    print("=" * 75)
    print("INSIGHTFLOW AI - INDEPENDENT ANALYTICAL VALIDATION")
    print("=" * 75)

    artifacts = validate_inventory()

    analysis = pd.read_csv(ANALYSIS_CSV)

    runtime = pd.read_csv(RUNTIME_CSV)

    summary = read_json(SUMMARY_JSON)

    consolidated = read_json(CONSOLIDATED_JSON)

    manifest, originals = validate_source_integrity(
        summary
    )

    validate_configuration(
        analysis,
        manifest,
        originals,
        consolidated
    )

    validate_throughput(
        analysis,
        originals
    )

    validate_cpu(
        analysis,
        originals,
        summary
    )

    validate_memory_predictions(
        analysis,
        originals,
        consolidated
    )

    validate_scaling(analysis)

    validate_projections(
        analysis,
        runtime,
        consolidated
    )

    validate_consistency(
        analysis,
        runtime,
        summary
    )

    candidates = validate_selection(
        analysis,
        summary
    )

    write_validation_report(
        artifacts,
        candidates
    )

    print("\n" + "=" * 75)
    print("H.10 INDEPENDENT VALIDATION SUMMARY")
    print("=" * 75)

    print("Validation categories: 10/10 PASSED")
    print("Analytical artifacts: 10/10 VERIFIED")
    print("Original artifact hashes: 8/8 VERIFIED")
    print("Consolidated source hashes: 3/3 VERIFIED")
    print("Baseline prediction hash: VERIFIED")
    print("CPU experiments: 4/4 VERIFIED")
    print("Prediction records: 4000/4000 VERIFIED")
    print("Runtime projections: 12/12 VERIFIED")
    print("Repeatability candidates:", candidates)
    print("Production selection: PENDING_REPEATABILITY")

    print("\nH.10 INDEPENDENT VALIDATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
