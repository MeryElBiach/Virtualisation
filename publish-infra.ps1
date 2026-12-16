
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Get-ContainerState($name) {
    $result = docker inspect --format '{{json .State}}' $name

    if ($LASTEXITCODE -ne 0) {
        throw "Container not found: $name"
    }

    $state = $result | ConvertFrom-Json

    if ($state.Status -ne "exited" -or $state.ExitCode -ne 0) {
        throw "Training not completed: $name"
    }

    return $state
}

function Convert-Date($value) {
    $value = $value -replace '(\.\d{7})\d+', '$1'
    return [DateTimeOffset]::Parse($value)
}

# Recover container information
$seq = Get-ContainerState "g6-virtualisation-sequential-1"
$w1 = Get-ContainerState "g6-virtualisation-worker1-1"
$w2 = Get-ContainerState "g6-virtualisation-worker2-1"

# Sequential execution time
$seqStart = Convert-Date $seq.StartedAt
$seqEnd = Convert-Date $seq.FinishedAt

$tSeq = ($seqEnd - $seqStart).TotalSeconds

# Parallel execution time
$w1Start = Convert-Date $w1.StartedAt
$w2Start = Convert-Date $w2.StartedAt
$w1End = Convert-Date $w1.FinishedAt
$w2End = Convert-Date $w2.FinishedAt

$parStart = @($w1Start, $w2Start) |
    Sort-Object | Select-Object -First 1

$parEnd = @($w1End, $w2End) |
    Sort-Object | Select-Object -Last 1

$tPar = ($parEnd - $parStart).TotalSeconds

if ($tSeq -le 0 -or $tPar -le 0) {
    throw "Invalid execution time"
}

$culture = [System.Globalization.CultureInfo]::InvariantCulture
$s = $tSeq.ToString("F3", $culture)
$p = $tPar.ToString("F3", $culture)

# Prepare Prometheus metrics
$metrics = @"
# TYPE g6_training_seconds gauge
g6_training_seconds{scenario="sequential"} $s
g6_training_seconds{scenario="parallel"} $p
# TYPE g6_training_models gauge
g6_training_models{scenario="sequential"} 6
g6_training_models{scenario="parallel"} 6
"@

# Save locally before publishing
$metrics | Set-Content "results/infra_metrics.txt" -Encoding ASCII

# Publish to Pushgateway
$body = $metrics.Replace("`r", "").TrimEnd() + "`n"

Invoke-RestMethod `
    -Uri "http://localhost:9091/metrics/job/g6_infra" `
    -Method Put `
    -ContentType "text/plain; version=0.0.4" `
    -Body $body

Write-Host "Sequential: $s seconds"
Write-Host "Parallel: $p seconds"
Write-Host "Speedup: $($tSeq / $tPar)"
Write-Host "Metrics published successfully"
