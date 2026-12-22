
from pathlib import Path
from datetime import datetime, timezone

import argparse
import hashlib
import json
import csv
import shutil
import subprocess
import sys


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

PROJECT = ROOT.parents[2]

RESULTS = ROOT / "results"

REPORTS = ROOT / "reports" / "cpu_threads"

OUTPUT = REPORTS / "throughput_cpu"

REPRO = OUTPUT / "reproducibility"

ANALYSIS_SCRIPT = ROOT / "analyze_cpu_throughput.py"

VALIDATION = (
    OUTPUT / "validation"
    / "cpu_independent_validation.json"
)

INTERPRETATION = (
    OUTPUT / "interpretation"
    / "cpu_performance_interpretation.md"
)

MANIFEST = REPORTS / "cpu_thread_manifest.csv"

CONSOLIDATED_CSV = (
    REPORTS / "cpu_thread_comparison.csv"
)

CONSOLIDATED_JSON = (
    REPORTS / "cpu_thread_summary.json"
)

EXPECTED_ARTIFACTS = [
    "cpu_throughput_analysis.csv",
    "cpu_runtime_projections.csv",
    "cpu_throughput_summary.json",
    "cpu_throughput_report.md",
    "charts/01_cpu_thread_throughput.png",
    "charts/02_incremental_throughput_gain.png",
    "charts/03_cpu_utilization.png",
    "charts/04_cpu_scaling_efficiency.png",
    "charts/05_throughput_per_thread.png",
    "charts/06_large_scale_runtime_projection.png",
]

EXPECTED_RUNS = ["T01", "T02", "T03", "T04"]


# ============================================================
# UTILITIES
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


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


def timestamp():

    return datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )


def verify_hashes(hashes):

    for path, expected in hashes.items():

        require(
            path.is_file(),
            f"Missing protected file: {path}"
        )

        require(
            sha256(path).lower()
            == expected.lower(),
            f"Protected file changed: {path}"
        )


# ============================================================
# R01 - VERIFY EXISTING ANALYTICAL ARTIFACTS
# ============================================================

def verify_existing_artifacts():

    validation = read_json(VALIDATION)

    require(
        validation["validation_status"] == "PASS"
        and validation["passed_checks"] == 10
        and validation["failed_checks"] == 0,
        "H.10 validation has not passed"
    )

    recorded = {
        Path(name).as_posix().replace("\\", "/"): value
        for name, value in
        validation["artifact_hashes"].items()
    }

    require(
        set(recorded) == set(EXPECTED_ARTIFACTS),
        "Unexpected H.10 artifact inventory"
    )

    hashes = {}

    for name in EXPECTED_ARTIFACTS:

        path = OUTPUT / name

        require(
            path.is_file()
            and path.stat().st_size > 0,
            f"Missing or empty artifact: {name}"
        )

        actual = sha256(path)

        require(
            actual.lower() == recorded[name].lower(),
            f"H.10 artifact hash mismatch: {name}"
        )

        hashes[name] = actual

    print(
        "[PASS] R01 - All ten H.10 artifact "
        "hashes verified"
    )

    return hashes


# ============================================================
# R02 - PROTECT ORIGINAL SOURCE FILES
# ============================================================

def collect_protected_hashes():

    manifest = read_csv(MANIFEST)

    require(
        [row["run"] for row in manifest]
        == EXPECTED_RUNS,
        "Unexpected CPU experiment manifest"
    )

    protected = {}

    for path in [
        MANIFEST,
        CONSOLIDATED_CSV,
        CONSOLIDATED_JSON,
        VALIDATION,
        INTERPRETATION,
        ANALYSIS_SCRIPT,
    ]:

        require(
            path.is_file(),
            f"Missing protected file: {path}"
        )

        protected[path] = sha256(path)

    for row in manifest:

        for file_field, hash_field in [
            ("metrics_file", "metrics_sha256"),
            ("predictions_file", "predictions_sha256"),
        ]:

            path = RESULTS / row[file_field]

            require(
                path.is_file(),
                f"Missing original artifact: {path}"
            )

            actual = sha256(path)

            require(
                actual.lower()
                == row[hash_field].lower(),
                f"Original artifact hash mismatch: {path}"
            )

            protected[path] = actual

    require(
        len(protected) == 14,
        "Unexpected protected file count"
    )

    print(
        "[PASS] R02 - Fourteen protected "
        "source and evidence files recorded"
    )

    return protected


# ============================================================
# R03 - CREATE ORIGINAL ARTIFACT BACKUP
# ============================================================

def create_backup(original_hashes):

    backup = REPRO / f"original_backup_{timestamp()}"

    backup.mkdir(parents=True, exist_ok=False)

    for name, expected_hash in original_hashes.items():

        source = OUTPUT / name

        destination = backup / name

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(source, destination)

        require(
            sha256(destination) == expected_hash,
            f"Backup verification failed: {name}"
        )

    print("[PASS] R03 - Original backup verified")

    print("Backup directory:", backup)

    return backup


# ============================================================
# R04 - REEXECUTE ANALYTICAL PIPELINE
# ============================================================

def rerun_analysis(arguments):

    command = [
        sys.executable,
        str(ANALYSIS_SCRIPT),
        *arguments
    ]

    print("\nExecuting analytical script:")

    print(subprocess.list2cmdline(command))

    subprocess.run(
        command,
        cwd=PROJECT,
        check=True
    )

    print(
        "\n[PASS] R04 - Analytical pipeline "
        "reexecuted successfully"
    )


# ============================================================
# R05 - COMPARE CSV AND CHART ARTIFACTS
# ============================================================

def compare_binary_artifacts(backup):

    names = [
        name
        for name in EXPECTED_ARTIFACTS
        if name.endswith(".csv")
        or name.endswith(".png")
    ]

    comparisons = []

    for name in names:

        original = backup / name

        regenerated = OUTPUT / name

        require(
            regenerated.is_file(),
            f"Missing regenerated artifact: {name}"
        )

        original_hash = sha256(original)

        regenerated_hash = sha256(regenerated)

        require(
            original_hash == regenerated_hash,
            f"Non-reproducible artifact: {name}"
        )

        comparisons.append({
            "artifact": name,
            "comparison_method": "EXACT_SHA256",
            "original_sha256": original_hash,
            "regenerated_sha256": regenerated_hash,
            "status": "PASS",
        })

        print(f"[PASS] Exact match: {name}")

    require(
        len(comparisons) == 8,
        "Expected eight exact artifact comparisons"
    )

    print(
        "[PASS] R05 - Two CSV files and "
        "six charts are byte-identical"
    )

    return comparisons


# ============================================================
# R06 - COMPARE SUMMARY JSON
# ============================================================

def compare_summary(backup):

    name = "cpu_throughput_summary.json"

    original_path = backup / name

    regenerated_path = OUTPUT / name

    original = read_json(original_path)

    regenerated = read_json(regenerated_path)

    original_time = original.pop(
        "generated_at_utc",
        None
    )

    regenerated_time = regenerated.pop(
        "generated_at_utc",
        None
    )

    require(
        original == regenerated,
        "Summary JSON content differs beyond timestamp"
    )

    print(
        "[PASS] R06 - Summary JSON content "
        "is reproducible"
    )

    return {
        "artifact": name,
        "comparison_method":
            "JSON_CONTENT_EXCLUDING_GENERATION_TIMESTAMP",
        "original_sha256": sha256(original_path),
        "regenerated_sha256": sha256(regenerated_path),
        "original_generated_at_utc": original_time,
        "regenerated_generated_at_utc": regenerated_time,
        "status": "PASS",
    }, original_time, regenerated_time


# ============================================================
# R07 - COMPARE MARKDOWN REPORT
# ============================================================

def compare_markdown(
    backup,
    original_time,
    regenerated_time
):

    name = "cpu_throughput_report.md"

    original_path = backup / name

    regenerated_path = OUTPUT / name

    original = original_path.read_text(
        encoding="utf-8-sig"
    )

    regenerated = regenerated_path.read_text(
        encoding="utf-8-sig"
    )

    if original_time and regenerated_time:

        original = original.replace(
            original_time,
            "<GENERATION_TIMESTAMP>"
        )

        regenerated = regenerated.replace(
            regenerated_time,
            "<GENERATION_TIMESTAMP>"
        )

    require(
        original == regenerated,
        "Markdown content differs beyond timestamp"
    )

    print(
        "[PASS] R07 - Markdown report "
        "content is reproducible"
    )

    return {
        "artifact": name,
        "comparison_method":
            "TEXT_EXCLUDING_GENERATION_TIMESTAMP",
        "original_sha256": sha256(original_path),
        "regenerated_sha256": sha256(regenerated_path),
        "status": "PASS",
    }


# ============================================================
# R08 - RESTORE ORIGINAL ANALYTICAL ARTIFACTS
# ============================================================

def restore_originals(backup, original_hashes):

    for name, expected_hash in original_hashes.items():

        source = backup / name

        destination = OUTPUT / name

        require(
            sha256(source) == expected_hash,
            f"Backup integrity failure: {name}"
        )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(source, destination)

        require(
            sha256(destination) == expected_hash,
            f"Restoration verification failed: {name}"
        )

    print(
        "[PASS] R08 - All ten original "
        "analytical artifacts restored"
    )


# ============================================================
# R09 - VERIFY PROTECTED EVIDENCE
# ============================================================

def verify_protected_evidence(
    protected,
    original_hashes
):

    verify_hashes(protected)

    for name, expected_hash in original_hashes.items():

        require(
            sha256(OUTPUT / name) == expected_hash,
            f"Final analytical hash mismatch: {name}"
        )

    print(
        "[PASS] R09 - Original benchmark files "
        "and H.10/H.11 evidence unchanged"
    )


# ============================================================
# R10 - GENERATE REPRODUCIBILITY REPORT
# ============================================================

def write_report(
    comparisons,
    backup,
    protected,
    original_hashes,
    arguments
):

    require(
        len(comparisons) == 10,
        "Expected ten artifact comparisons"
    )

    require(
        all(
            row["status"] == "PASS"
            for row in comparisons
        ),
        "Artifact comparison failure"
    )

    report = {
        "project": "InsightFlow AI",
        "checkpoint": "H.12",
        "generated_at_utc":
            datetime.now(timezone.utc).isoformat(),
        "reproducibility_status": "PASS",
        "total_checks": 10,
        "passed_checks": 10,
        "failed_checks": 0,
        "compared_analytical_artifacts": 10,
        "exact_sha256_comparisons": 8,
        "semantic_content_comparisons": 2,
        "protected_files_verified": len(protected),
        "original_benchmark_artifacts_verified": 8,
        "original_analytical_artifacts_restored": 10,
        "h10_validation_preserved": True,
        "h11_interpretation_preserved": True,
        "new_nlp_inference_executed": False,
        "production_selection":
            "PENDING_REPEATABILITY",
        "repeatability_candidates": [6, 8],
        "analysis_arguments": arguments,
        "backup_directory": str(
            backup.relative_to(OUTPUT)
        ),
        "comparisons": comparisons,
        "restored_artifact_hashes": original_hashes,
        "protected_file_hashes": {
            str(path.relative_to(PROJECT)): value
            for path, value in protected.items()
        },
        "limitations": [
            "Reproducibility was evaluated in the "
            "same local software environment.",
            "Analytical reproducibility does not "
            "establish inference performance repeatability.",
            "Production CPU selection remains pending.",
        ],
    }

    destination = (
        REPRO / "cpu_reproducibility_report.json"
    )

    temporary = destination.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(destination)

    require(
        read_json(destination) == report,
        "Reproducibility report verification failed"
    )

    print(
        "[PASS] R10 - Reproducibility report generated"
    )

    print("\nReport:", destination)


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "analysis_arguments",
        nargs=argparse.REMAINDER
    )

    args = parser.parse_args()

    arguments = args.analysis_arguments

    if arguments and arguments[0] == "--":
        arguments = arguments[1:]

    require(
        "--list-cpu-fields" not in arguments,
        "Inventory mode cannot generate analytical reports"
    )

    REPRO.mkdir(parents=True, exist_ok=True)

    previous_report = (
        REPRO / "cpu_reproducibility_report.json"
    )

    if previous_report.exists():

        archived_report = (
            REPRO / f"previous_report_{timestamp()}.json"
        )

        previous_report.replace(archived_report)

    print("=" * 75)
    print("INSIGHTFLOW AI - REPRODUCIBILITY VERIFICATION")
    print("=" * 75)

    original_hashes = verify_existing_artifacts()

    protected = collect_protected_hashes()

    backup = create_backup(original_hashes)

    comparisons = []

    try:

        rerun_analysis(arguments)

        comparisons.extend(
            compare_binary_artifacts(backup)
        )

        json_result, old_time, new_time = (
            compare_summary(backup)
        )

        comparisons.append(json_result)

        comparisons.append(
            compare_markdown(
                backup,
                old_time,
                new_time
            )
        )

    finally:

        # Restore original artifacts even if
        # analysis or comparison fails.

        restore_originals(
            backup,
            original_hashes
        )

    verify_protected_evidence(
        protected,
        original_hashes
    )

    write_report(
        comparisons,
        backup,
        protected,
        original_hashes,
        arguments
    )

    print("\n" + "=" * 75)
    print("H.12 REPRODUCIBILITY SUMMARY")
    print("=" * 75)

    print("Verification categories: 10/10 PASSED")
    print("Analytical artifacts: 10/10 VERIFIED")
    print("Exact SHA256 matches: 8/8")
    print("Semantic content matches: 2/2")
    print("Protected files: 14/14 UNCHANGED")
    print("Original artifacts restored: 10/10")
    print("New NLP inference: NOT EXECUTED")
    print("Production selection: PENDING_REPEATABILITY")

    print(
        "\nH.12 REPRODUCIBILITY VERIFICATION "
        "COMPLETED SUCCESSFULLY"
    )


if __name__ == "__main__":
    main()
