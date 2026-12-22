
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
import shutil

import numpy as np
import pandas as pd


# ==========================================================
# 1. PATH CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results"

REPORTS = ROOT / "reports" / "cpu_threads"

MANIFEST = REPORTS / "cpu_thread_manifest.csv"

TEMP_MANIFEST = REPORTS / "cpu_thread_manifest.recovery.tmp"

BACKUP_DIR = REPORTS / "manifest_backups"

DATASET = ROOT / "data" / "benchmark_reviews_1000.csv"

SELECTION = (
    ROOT / "reports" / "repeatability" /
    "batch_size_selection.json"
)

BASELINE = RESULTS / (
    "b2_t4_m128_n1000_20261220T060154960142Z_predictions.csv"
)

EXPECTED_EXPERIMENTS = {
    "T01": {
        "threads": 2,
        "id": "b8_t2_m128_n1000_20261220T145026277930Z",
    },
    "T02": {
        "threads": 4,
        "id": "b8_t4_m128_n1000_20261220T150242505542Z",
    },
    "T03": {
        "threads": 6,
        "id": "b8_t6_m128_n1000_20261220T151811274670Z",
    },
    "T04": {
        "threads": 8,
        "id": "b8_t8_m128_n1000_20261220T161945453680Z",
    },
}

COLUMNS = [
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

MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

TOLERANCE = 0.0001 + 1e-12


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_file(path):
    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    require(
        path.stat().st_size > 0,
        f"Empty file: {path}"
    )


def read_json(path):
    verify_file(path)

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def read_manifest(path):
    verify_file(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        require(
            reader.fieldnames == COLUMNS,
            "Unexpected manifest column structure"
        )

        return list(reader)


def write_manifest(path, records):

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS
        )

        writer.writeheader()
        writer.writerows(records)

        file.flush()
        os.fsync(file.fileno())


# ==========================================================
# 3. VERIFY SOURCE DATA
# ==========================================================

def verify_source_data():

    for path in [
        DATASET,
        BASELINE,
        SELECTION,
        MANIFEST,
    ]:
        verify_file(path)

    selection = read_json(SELECTION)

    dataset_hash = sha256(DATASET)
    baseline_hash = sha256(BASELINE)

    require(
        selection["selected_batch_size"] == 8,
        "Selected batch size mismatch"
    )

    require(
        dataset_hash ==
        selection["source_hashes"]["dataset_sha256"].lower(),
        "Dataset hash mismatch"
    )

    require(
        baseline_hash ==
        selection["source_hashes"]["baseline_sha256"].lower(),
        "Baseline hash mismatch"
    )

    dataset = pd.read_csv(
        DATASET,
        dtype={"review_id": str}
    )

    baseline = pd.read_csv(
        BASELINE,
        dtype={"review_id": str}
    )

    require(
        len(dataset) == 1000,
        "Dataset must contain 1000 reviews"
    )

    require(
        dataset["review_id"].notna().all()
        and dataset["review_id"].is_unique,
        "Invalid dataset review IDs"
    )

    require(
        dataset["comment"].notna().all()
        and dataset["comment"].str.strip().ne("").all(),
        "Invalid dataset comments"
    )

    require(
        dataset["comment"].str.strip().nunique() == 219,
        "Unique review text count mismatch"
    )

    require(
        len(baseline) == 1000,
        "Baseline prediction count mismatch"
    )

    require(
        baseline["review_id"].tolist()
        == dataset["review_id"].tolist(),
        "Baseline review IDs mismatch"
    )

    require(
        baseline["model"].eq(MODEL).all(),
        "Baseline model mismatch"
    )

    print("[PASS] Original dataset and baseline verified")

    return dataset, baseline, dataset_hash


# ==========================================================
# 4. VALIDATE INDIVIDUAL EXPERIMENT
# ==========================================================

def validate_experiment(
    run,
    dataset,
    baseline,
    dataset_hash,
    existing_record=None,
):

    expected = EXPECTED_EXPERIMENTS[run]

    threads = expected["threads"]

    experiment_id = expected["id"]

    metrics_file = f"{experiment_id}_metrics.json"

    predictions_file = f"{experiment_id}_predictions.csv"

    metrics_path = RESULTS / metrics_file

    predictions_path = RESULTS / predictions_file

    verify_file(metrics_path)
    verify_file(predictions_path)

    metrics_hash = sha256(metrics_path)

    predictions_hash = sha256(predictions_path)

    # Preserve and verify existing artifact hashes.

    if existing_record is not None:

        expected_fields = {
            "run": run,
            "experiment_id": experiment_id,
            "batch_size": "8",
            "cpu_threads": str(threads),
            "max_length": "128",
            "review_count": "1000",
            "metrics_file": metrics_file,
            "predictions_file": predictions_file,
        }

        for field, expected_value in expected_fields.items():

            require(
                existing_record[field] == expected_value,
                f"{run}: manifest field mismatch: {field}"
            )

        require(
            existing_record["metrics_sha256"].lower()
            == metrics_hash,
            f"{run}: original metrics hash mismatch"
        )

        require(
            existing_record["predictions_sha256"].lower()
            == predictions_hash,
            f"{run}: original predictions hash mismatch"
        )

    metrics = read_json(metrics_path)

    require(
        metrics["status"] == "completed",
        f"{run}: incomplete experiment"
    )

    require(
        metrics["sample_sha256"].lower() == dataset_hash,
        f"{run}: dataset hash mismatch"
    )

    config = metrics["configuration"]

    expected_config = {
        "batch_size": 8,
        "cpu_threads": threads,
        "actual_torch_threads": threads,
        "max_length": 128,
        "review_count": 1000,
        "unique_review_texts": 219,
        "warmup_reviews": 8,
        "offline": True,
    }

    for field, expected_value in expected_config.items():

        require(
            config.get(field) == expected_value,
            f"{run}: configuration mismatch: {field}"
        )

    # Performance validation.

    performance = metrics["performance"]

    duration = float(performance["inference_seconds"])

    throughput = float(performance["reviews_per_second"])

    require(
        math.isfinite(duration) and duration > 0,
        f"{run}: invalid inference duration"
    )

    require(
        math.isfinite(throughput) and throughput > 0,
        f"{run}: invalid throughput"
    )

    require(
        math.isclose(
            throughput,
            1000 / duration,
            rel_tol=0.0001,
            abs_tol=0
        ),
        f"{run}: throughput calculation mismatch"
    )

    if run == "T03":

        require(
            math.isclose(
                throughput,
                54.0989,
                rel_tol=0,
                abs_tol=0.0001
            ),
            "T03 historical throughput mismatch"
        )

    # Resource validation.

    resources = metrics["resources"]

    initial_ram = float(
        resources["initial_available_ram_gb"]
    )

    minimum_ram = float(
        resources["minimum_observed_available_ram_gb"]
    )

    peak_ram = float(
        resources["peak_observed_process_rss_mb"]
    )

    require(
        all(
            math.isfinite(value)
            for value in [
                initial_ram,
                minimum_ram,
                peak_ram
            ]
        ),
        f"{run}: invalid memory measurements"
    )

    require(
        initial_ram >= 3.0,
        f"{run}: startup memory threshold failed"
    )

    require(
        minimum_ram >= 0.75,
        f"{run}: runtime memory threshold failed"
    )

    require(
        peak_ram > 0,
        f"{run}: invalid peak memory"
    )

    # Prediction validation.

    predictions = pd.read_csv(
        predictions_path,
        dtype={"review_id": str}
    )

    require(
        len(predictions) == 1000,
        f"{run}: prediction count mismatch"
    )

    require(
        predictions["review_id"].is_unique,
        f"{run}: duplicate review IDs"
    )

    require(
        predictions["review_id"].tolist()
        == dataset["review_id"].tolist(),
        f"{run}: dataset review IDs mismatch"
    )

    require(
        predictions["review_id"].tolist()
        == baseline["review_id"].tolist(),
        f"{run}: baseline review IDs mismatch"
    )

    require(
        predictions["model"].eq(MODEL).all(),
        f"{run}: model mismatch"
    )

    require(
        predictions["sentiment_label"].tolist()
        == baseline["sentiment_label"].tolist(),
        f"{run}: sentiment label mismatch"
    )

    numeric_columns = [
        "sentiment_score",
        "confidence",
        "positive_probability",
        "neutral_probability",
        "negative_probability",
    ]

    maximum_difference = 0.0

    for column in numeric_columns:

        actual = predictions[column].to_numpy(
            dtype=float
        )

        reference = baseline[column].to_numpy(
            dtype=float
        )

        require(
            np.isfinite(actual).all()
            and np.isfinite(reference).all(),
            f"{run}: non-finite values in {column}"
        )

        lower = -1 if column == "sentiment_score" else 0

        require(
            ((actual >= lower) & (actual <= 1)).all(),
            f"{run}: invalid range in {column}"
        )

        difference = float(
            np.abs(actual - reference).max()
        )

        maximum_difference = max(
            maximum_difference,
            difference
        )

        require(
            difference <= TOLERANCE,
            f"{run}: numerical mismatch in {column}"
        )

    probabilities = predictions[
        [
            "positive_probability",
            "neutral_probability",
            "negative_probability",
        ]
    ].to_numpy(dtype=float)

    require(
        np.allclose(
            probabilities.sum(axis=1),
            1,
            rtol=0,
            atol=0.0002 + 1e-12
        ),
        f"{run}: probability sum mismatch"
    )

    require(
        np.allclose(
            predictions["confidence"],
            probabilities.max(axis=1),
            rtol=0,
            atol=TOLERANCE
        ),
        f"{run}: confidence mismatch"
    )

    require(
        np.allclose(
            predictions["sentiment_score"],
            probabilities[:, 0] - probabilities[:, 2],
            rtol=0,
            atol=0.0002 + 1e-12
        ),
        f"{run}: sentiment score mismatch"
    )

    require(
        predictions["sentiment_label"].value_counts().to_dict()
        == {
            "positive": 692,
            "negative": 262,
            "neutral": 46,
        },
        f"{run}: sentiment distribution mismatch"
    )

    print(
        f"[PASS] {run}: "
        f"threads={threads}, "
        f"throughput={throughput:.4f}, "
        f"predictions=1000, "
        f"label_agreement=100%, "
        f"max_difference={maximum_difference:.8f}"
    )

    # Preserve existing records without modifications.

    if existing_record is not None:
        return existing_record.copy()

    # Construct the missing T03 record.

    return {
        "run": run,
        "batch_size": "8",
        "cpu_threads": str(threads),
        "max_length": "128",
        "review_count": "1000",
        "experiment_id": experiment_id,
        "metrics_file": metrics_file,
        "predictions_file": predictions_file,
        "metrics_sha256": metrics_hash,
        "predictions_sha256": predictions_hash,
        "registered_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }


# ==========================================================
# 5. VERIFY COMPLETE MANIFEST
# ==========================================================

def validate_complete_manifest(records):

    require(
        len(records) == 4,
        "Expected exactly four manifest records"
    )

    require(
        [row["run"] for row in records]
        == ["T01", "T02", "T03", "T04"],
        "Incorrect experiment sequence"
    )

    require(
        [int(row["cpu_threads"]) for row in records]
        == [2, 4, 6, 8],
        "Incorrect CPU-thread configuration"
    )

    require(
        len({
            row["experiment_id"]
            for row in records
        }) == 4,
        "Duplicate experiment identifiers"
    )

    verified_artifacts = 0

    for row in records:

        run = row["run"]

        require(
            row["batch_size"] == "8",
            f"{run}: incorrect batch size"
        )

        require(
            row["max_length"] == "128",
            f"{run}: incorrect maximum length"
        )

        require(
            row["review_count"] == "1000",
            f"{run}: incorrect review count"
        )

        metrics_path = RESULTS / row["metrics_file"]

        predictions_path = RESULTS / row["predictions_file"]

        verify_file(metrics_path)
        verify_file(predictions_path)

        require(
            sha256(metrics_path)
            == row["metrics_sha256"].lower(),
            f"{run}: metrics hash mismatch"
        )

        verified_artifacts += 1

        require(
            sha256(predictions_path)
            == row["predictions_sha256"].lower(),
            f"{run}: predictions hash mismatch"
        )

        verified_artifacts += 1

    require(
        verified_artifacts == 8,
        "Expected eight verified artifacts"
    )

    return verified_artifacts


# ==========================================================
# 6. MAIN RECOVERY PROCESS
# ==========================================================

def main():

    print("=" * 75)
    print("INSIGHTFLOW AI - CPU MANIFEST RECOVERY")
    print("=" * 75)

    print(f"\nActual manifest path:\n{MANIFEST}\n")

    dataset, baseline, dataset_hash = verify_source_data()

    original_hash = sha256(MANIFEST)

    existing_records = read_manifest(MANIFEST)

    existing_runs = [
        row["run"] for row in existing_records
    ]

    print(f"Existing runs: {existing_runs}")

    require(
        len(existing_runs) == len(set(existing_runs)),
        "Duplicate existing run records"
    )

    require(
        set(existing_runs) in [
            {"T01", "T02", "T04"},
            {"T01", "T02", "T03", "T04"},
        ],
        "Unexpected existing manifest records"
    )

    existing_by_run = {
        row["run"]: row
        for row in existing_records
    }

    # Validate all experiments before writing anything.

    updated_records = []

    for run in EXPECTED_EXPERIMENTS:

        record = validate_experiment(
            run,
            dataset,
            baseline,
            dataset_hash,
            existing_by_run.get(run)
        )

        updated_records.append(record)

    validate_complete_manifest(updated_records)

    print("[PASS] All four experiments independently validated")

    # Verify that existing records remain unchanged.

    for row in existing_records:

        recovered = next(
            item for item in updated_records
            if item["run"] == row["run"]
        )

        require(
            recovered == row,
            f"Existing record modified: {row['run']}"
        )

    print("[PASS] Existing records preserved unchanged")

    # Create verified backup.

    BACKUP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    backup_path = BACKUP_DIR / (
        f"cpu_thread_manifest_before_recovery_{timestamp}.csv"
    )

    shutil.copy2(MANIFEST, backup_path)

    require(
        sha256(backup_path) == original_hash,
        "Backup hash mismatch"
    )

    print(f"[PASS] Backup created: {backup_path.name}")

    # Write and validate temporary manifest.

    write_manifest(
        TEMP_MANIFEST,
        updated_records
    )

    temporary_records = read_manifest(
        TEMP_MANIFEST
    )

    require(
        temporary_records == updated_records,
        "Temporary manifest content mismatch"
    )

    validate_complete_manifest(
        temporary_records
    )

    print("[PASS] Temporary manifest validated")

    # Ensure the original has not changed.

    require(
        sha256(MANIFEST) == original_hash,
        "Original manifest changed during recovery"
    )

    expected_new_hash = sha256(TEMP_MANIFEST)

    # Replace the actual manifest on disk.

    os.replace(
        TEMP_MANIFEST,
        MANIFEST
    )

    # Reopen the actual on-disk file.

    final_records = read_manifest(MANIFEST)

    require(
        final_records == updated_records,
        "Final on-disk manifest content mismatch"
    )

    require(
        sha256(MANIFEST) == expected_new_hash,
        "Final manifest hash mismatch"
    )

    verified_artifacts = validate_complete_manifest(
        final_records
    )

    print("\nFINAL ON-DISK MANIFEST")
    print("-" * 75)

    for row in final_records:

        print(
            f"{row['run']} | "
            f"Threads: {row['cpu_threads']} | "
            f"Batch: {row['batch_size']} | "
            f"{row['experiment_id']}"
        )

    print("\nRECOVERY SUMMARY")

    summary = {
        "manifest_path": str(MANIFEST),
        "verified_experiments": len(final_records),
        "verified_artifacts": verified_artifacts,
        "t03_present": any(
            row["run"] == "T03"
            for row in final_records
        ),
        "total_validated_predictions": 4000,
        "manifest_sha256": sha256(MANIFEST),
        "backup_path": str(backup_path),
        "validation_status": "PASS",
    }

    print(json.dumps(summary, indent=2))

    print("\n" + "=" * 75)
    print("T03 MANIFEST RECOVERY SUCCESSFUL")
    print("ALL FOUR EXPERIMENTS VERIFIED")
    print("ALL EIGHT BENCHMARK ARTIFACTS VERIFIED")
    print("=" * 75)


if __name__ == "__main__":
    main()
