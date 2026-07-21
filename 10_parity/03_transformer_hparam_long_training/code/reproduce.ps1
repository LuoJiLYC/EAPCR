param(
    [ValidateSet('prepare', 'run')][string]$Action = 'prepare',
    [int]$ShardCount = 1,
    [int]$ShardIndex = 0,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$ExperimentRoot = Split-Path -Parent $PSScriptRoot
$env:PARITY_BOUNDARY_ROOT = Join-Path $ExperimentRoot 'data\generated'
$ReproducedRoot = Join-Path $ExperimentRoot 'results\reproduced'
New-Item -ItemType Directory -Path $ReproducedRoot -Force | Out-Null
Push-Location $ExperimentRoot
try {
    if ($Action -eq 'prepare') {
        & $Python '.\code\interaction_supplement_experiment.py' --prepare-only
    } else {
        & $Python '.\code\interaction_supplement_experiment.py' --suites 'T3_transformer_hparam,T4_transformer_long_training' --shard-count $ShardCount --shard-index $ShardIndex --output (Join-Path $ReproducedRoot "reproduced_shard$ShardIndex.csv")
    }
    if ($LASTEXITCODE -ne 0) { throw "Experiment process exited with code $LASTEXITCODE" }
} finally { Pop-Location }
