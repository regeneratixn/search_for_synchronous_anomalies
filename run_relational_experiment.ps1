param(
    [string]$Dataset = "synthetic_sync",
    [string]$OutputDir = "outputs\gdn_sync_experiment",
    [string]$Seeds = "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
    [string]$TrainSeeds = "1,2,3,4,5,6,7,8,9,10",
    [string]$TestSeeds = "11,12,13,14,15",
    [string]$FeatureErrorsSource = "gdn",
    [string]$MainDetector = "prophet",
    [int]$NumFeatures = 60,
    [int]$NumSyncFeatures = 10,
    [int]$NumEvents = 2,
    [int]$SyncFeaturesPerEvent = 10,
    [int]$TrainLength = 5000,
    [int]$TestLength = 2500,
    [int]$TopK = 0,
    [int]$Radius = 8,
    [double]$ThresholdQuantile = 0.95,
    [double]$ProphetIntervalWidth = 0.95,
    [double]$MainAmplitude = 6.0,
    [int]$MainMaxGap = 12,
    [int]$MaxMainIntervals = 2,
    [string]$Device = "cpu",
    [int]$GdnEpochs = 50,
    [int]$GdnTopK = 20,
    [int]$GdnBatch = 64
)

$ErrorActionPreference = "Stop"

function Parse-SeedList([string]$Value) {
    return @(
        $Value.Split(",") |
            ForEach-Object { $_.Trim() } |
            Where-Object { $_ -ne "" } |
            ForEach-Object { [int]$_ }
    )
}

$ProjectRoot = (Get-Location).Path
$OutputFullPath = [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $OutputDir))
if (-not $OutputFullPath.StartsWith($ProjectRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to clean output directory outside project root: $OutputFullPath"
}

if (Test-Path -LiteralPath $OutputFullPath) {
    Remove-Item -LiteralPath $OutputFullPath -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $OutputFullPath | Out-Null

$SeedList = Parse-SeedList $Seeds
if ($SeedList.Count -lt 4) {
    throw "Need at least 4 seeds: train uses first 3 seeds, test uses remaining seeds."
}

if ([string]::IsNullOrWhiteSpace($TrainSeeds)) {
    $TrainSeedList = @($SeedList | Select-Object -First 3)
}
else {
    $TrainSeedList = Parse-SeedList $TrainSeeds
}

if ([string]::IsNullOrWhiteSpace($TestSeeds)) {
    $TestSeedList = @($SeedList | Select-Object -Skip 3)
}
else {
    $TestSeedList = Parse-SeedList $TestSeeds
}

if ($TrainSeedList.Count -eq 0 -or $TestSeedList.Count -eq 0) {
    throw "Both train and test seed lists must be non-empty."
}

if ($TopK -le 0) {
    $EffectiveTopK = $SyncFeaturesPerEvent
}
else {
    $EffectiveTopK = $TopK
}
$ComparisonKs = "5,8,{0}" -f $EffectiveTopK

foreach ($Seed in $SeedList) {
    $RunOutputDir = Join-Path $OutputDir ("runs\seed_{0}" -f $Seed)
    $RunDataset = "{0}_relational_latent_seed_{1}" -f $Dataset, $Seed

    $ArgsList = @(
        "synthetic_benchmark.py",
        "--dataset", $RunDataset,
        "--output-dir", $RunOutputDir,
        "--seed", $Seed,
        "--train-length", $TrainLength,
        "--test-length", $TestLength,
        "--feature-errors-source", $FeatureErrorsSource,
        "--main-detector", $MainDetector,
        "--num-features", $NumFeatures,
        "--num-sync-features", $NumSyncFeatures,
        "--num-events", $NumEvents,
        "--sync-features-per-event", $SyncFeaturesPerEvent,
        "--scenario", "medium",
        "--main-amplitude", $MainAmplitude,
        "--benchmark-kind", "relational_latent",
        "--top-k", $EffectiveTopK,
        "--radius", $Radius,
        "--threshold-quantile", $ThresholdQuantile,
        "--prophet-interval-width", $ProphetIntervalWidth,
        "--max-gap", $MainMaxGap,
        "--max-main-intervals", $MaxMainIntervals,
        "--device", $Device,
        "--gdn-epochs", $GdnEpochs,
        "--gdn-topk", $GdnTopK,
        "--gdn-batch", $GdnBatch,
        "--final-artifacts-only"
    )

    Write-Host "Running seed $Seed -> $RunOutputDir"
    & .\.venv\Scripts\python.exe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "synthetic_benchmark.py failed for seed $Seed with exit code $LASTEXITCODE"
    }
}

$TrainSeedsArg = ($TrainSeedList -join ",")
$TestSeedsArg = ($TestSeedList -join ",")
$ComparisonDir = Join-Path $OutputDir "comparison"

$CompareArgs = @(
    "compare_gdn_sync_head.py",
    "--experiment-root", $OutputDir,
    "--output-dir", $ComparisonDir,
    "--train-seeds", $TrainSeedsArg,
    "--test-seeds", $TestSeedsArg,
    "--ks", $ComparisonKs,
    "--radius", $Radius,
    "--threshold-quantile", $ThresholdQuantile
)

Write-Host "Running final comparison -> $ComparisonDir"
& .\.venv\Scripts\python.exe @CompareArgs
if ($LASTEXITCODE -ne 0) {
    throw "compare_gdn_sync_head.py failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Final summary:"
Write-Host (Join-Path $ComparisonDir "methods_comparison_summary.csv")
