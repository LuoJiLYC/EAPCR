param(
    [ValidateSet('prepare', 'run')][string]$Action = 'prepare',
    [string]$Experiments = '',
    [int]$ShardCount = 1,
    [int]$ShardIndex = 0,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$ExperimentRoot = Split-Path -Parent $PSScriptRoot
$env:PARITY_REMAINING_ROOT = Join-Path $ExperimentRoot 'data\generated'
$ReproducedRoot = Join-Path $ExperimentRoot 'results\reproduced'
New-Item -ItemType Directory -Path $ReproducedRoot -Force | Out-Null
Push-Location $ExperimentRoot
try {
    if ($Action -eq 'prepare') {
        & $Python '.\code\remaining_eapcr_experiments.py' --prepare-only
    } elseif ([string]::IsNullOrWhiteSpace($Experiments)) {
        & $Python '.\code\remaining_eapcr_experiments.py' --shard-count $ShardCount --shard-index $ShardIndex --output (Join-Path $ReproducedRoot "reproduced_shard$ShardIndex.csv")
    } else {
        & $Python '.\code\remaining_eapcr_experiments.py' --experiments $Experiments --shard-count $ShardCount --shard-index $ShardIndex --output (Join-Path $ReproducedRoot "reproduced_shard$ShardIndex.csv")
    }
    if ($LASTEXITCODE -ne 0) { throw "Experiment process exited with code $LASTEXITCODE" }
} finally { Pop-Location }
