
$ErrorActionPreference = "Stop"

# ==========================================================
# InsightFlow AI
# Section J - Controlled Repeatability Benchmark
# ==========================================================

$Root = (Resolve-Path (
    Join-Path $PSScriptRoot "..\..\.."
)).Path

Set-Location $Root

$ResultsDir = Join-Path $PSScriptRoot "results"

$ReportsDir = Join-Path `
    $PSScriptRoot "reports\repeatability"

$BenchmarkScript = Join-Path `
    $PSScriptRoot "benchmark_sentiment.py"

$Dataset = Join-Path `
    $PSScriptRoot "data\benchmark_reviews_1000.csv"

$Baseline = Join-Path $ResultsDir `
    "b2_t4_m128_n1000_20261220T060154960142Z_predictions.csv"

$ExpectedHash = `
    "a63c3afb449c4649f857e61fb7b0f01bc4eb1a149cb07aab6c16243a28a288c5"

$Manifest = Join-Path `
    $ReportsDir "repeatability_manifest.csv"

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:TOKENIZERS_PARALLELISM = "false"

# ==========================================================
# 1. Verify environment
# ==========================================================

if (-not $env:VIRTUAL_ENV) {
    throw "Activate .venv-nlp before execution."
}

$ExpectedVenv = Join-Path $Root ".venv-nlp"

if ($env:VIRTUAL_ENV -ne $ExpectedVenv) {
    throw "Unexpected virtual environment."
}

foreach ($Path in @(
    $BenchmarkScript,
    $Dataset,
    $Baseline
)) {
    if (-not (Test-Path $Path)) {
        throw "Required file missing: $Path"
    }
}

$ActualHash = (
    Get-FileHash $Dataset -Algorithm SHA256
).Hash.ToLower()

if ($ActualHash -ne $ExpectedHash) {
    throw "Benchmark dataset hash mismatch."
}

if ((Import-Csv $Baseline | Measure-Object).Count -ne 1000) {
    throw "Invalid B01 baseline."
}

New-Item `
    -ItemType Directory `
    -Path $ReportsDir `
    -Force | Out-Null

if (Test-Path $Manifest) {
    throw "Existing repeatability manifest found. Preserve it before starting a new session."
}

# ==========================================================
# 2. Define experiment matrix
# ==========================================================

$Experiments = @(
    @{ Run = "R01"; Batch = 8;  Trial = 1 },
    @{ Run = "R02"; Batch = 16; Trial = 1 },
    @{ Run = "R03"; Batch = 16; Trial = 2 },
    @{ Run = "R04"; Batch = 8;  Trial = 2 },
    @{ Run = "R05"; Batch = 8;  Trial = 3 },
    @{ Run = "R06"; Batch = 16; Trial = 3 }
)

# ==========================================================
# 3. Resource readiness check
# ==========================================================

function Test-SystemReadiness {

    $ResourceJson = python -c "import psutil,json; print(json.dumps({'available_ram_gib':psutil.virtual_memory().available/1024**3,'cpu_percent':sum(psutil.cpu_percent(interval=1) for _ in range(5))/5}))"

    if ($LASTEXITCODE -ne 0) {
        throw "Resource readiness check failed."
    }

    $Resources = $ResourceJson | ConvertFrom-Json

    Write-Host (
        "Available RAM: {0:N3} GiB" -f `
        $Resources.available_ram_gib
    )

    Write-Host (
        "Average system CPU: {0:N2}%" -f `
        $Resources.cpu_percent
    )

    return (
        $Resources.available_ram_gib -ge 3.0 `
        -and $Resources.cpu_percent -le 20
    )
}

# ==========================================================
# 4. Execute experiments
# ==========================================================

foreach ($Experiment in $Experiments) {

    $Run = $Experiment.Run
    $Batch = $Experiment.Batch
    $Trial = $Experiment.Trial

    Write-Host ""
    Write-Host "=========================================="
    Write-Host "$Run - Batch $Batch - Trial $Trial"
    Write-Host "=========================================="

    Write-Host "Cooling down for 60 seconds..."

    Start-Sleep -Seconds 60

    while (-not (Test-SystemReadiness)) {

        Write-Host `
            "System not ready. Free RAM or reduce CPU usage." `
            -ForegroundColor Yellow

        $Choice = Read-Host `
            "Press Enter to retry or type STOP to abort"

        if ($Choice -eq "STOP") {
            throw "Benchmark session stopped by user."
        }
    }

    $ExistingFiles = @(
        Get-ChildItem $ResultsDir `
            -Filter "*_metrics.json" |
        Select-Object -ExpandProperty Name
    )

    $StartedAt = (
        Get-Date
    ).ToUniversalTime().ToString("o")

    python $BenchmarkScript `
        --batch-size $Batch `
        --cpu-threads 4 `
        --max-length 128 `
        --limit 1000 `
        --baseline $Baseline

    if ($LASTEXITCODE -ne 0) {
        throw "$Run benchmark execution failed."
    }

    $NewMetrics = @(
        Get-ChildItem $ResultsDir `
            -Filter "b${Batch}_t4_m128_n1000_*_metrics.json" |
        Where-Object {
            $_.Name -notin $ExistingFiles
        }
    )

    if ($NewMetrics.Count -ne 1) {
        throw "${Run}: expected exactly one new metrics file."
    }

    $MetricsFile = $NewMetrics[0]

    $Metrics = Get-Content `
        $MetricsFile.FullName -Raw |
        ConvertFrom-Json

    if ($Metrics.status -ne "completed") {
        throw "$Run did not complete successfully."
    }

    $ExperimentId = $MetricsFile.Name.Replace(
        "_metrics.json", ""
    )

    $PredictionFile = Join-Path $ResultsDir `
        "${ExperimentId}_predictions.csv"

    if (-not (Test-Path $PredictionFile)) {
        throw "$Run predictions file missing."
    }

    $Record = [PSCustomObject]@{
        run = $Run
        trial = $Trial
        batch_size = $Batch
        cpu_threads = 4
        max_length = 128
        review_count = 1000
        experiment_id = $ExperimentId
        metrics_file = $MetricsFile.Name
        predictions_file = (
            Split-Path $PredictionFile -Leaf
        )
        metrics_sha256 = (
            Get-FileHash $MetricsFile.FullName `
                -Algorithm SHA256
        ).Hash.ToLower()
        predictions_sha256 = (
            Get-FileHash $PredictionFile `
                -Algorithm SHA256
        ).Hash.ToLower()
        started_at_utc = $StartedAt
        completed_at_utc = (
            Get-Date
        ).ToUniversalTime().ToString("o")
    }

    $Record | Export-Csv `
        -Path $Manifest `
        -NoTypeInformation `
        -Append `
        -Encoding UTF8

    Write-Host "[PASS] $Run recorded in manifest" `
        -ForegroundColor Green
}

# ==========================================================
# 5. Verify completed experiment matrix
# ==========================================================

$Completed = @(Import-Csv $Manifest)

if ($Completed.Count -ne 6) {
    throw "Expected six completed repeatability experiments."
}

$Completed |
    Select-Object run, trial, batch_size, experiment_id |
    Format-Table -AutoSize

Write-Host ""
Write-Host "ALL SIX REPEATABILITY EXPERIMENTS COMPLETED" `
    -ForegroundColor Green
