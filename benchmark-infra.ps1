
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Run-Benchmark {
    param([string[]]$Services)

    $timer = [System.Diagnostics.Stopwatch]::StartNew()

    docker compose up -d --force-recreate --no-build @Services | Out-Host

    if ($LASTEXITCODE -ne 0) {
        throw "Erreur de demarrage"
    }

    $ids = @(docker compose ps -a -q @Services)

    if ($ids.Count -ne $Services.Count) {
        throw "Conteneurs manquants"
    }

    $codes = @(docker wait @ids)
    $timer.Stop()

    if ($LASTEXITCODE -ne 0 -or
        $codes.Count -ne $ids.Count -or
        @($codes | Where-Object { $_ -ne "0" }).Count -gt 0) {
        throw "Echec de l'entrainement"
    }

    return $timer.Elapsed.TotalSeconds
}

# Scenario sequentiel
Write-Host "Starting sequential training..."
$tSeq = Run-Benchmark -Services @("sequential")

# Scenario parallele
Write-Host "Starting parallel training..."
$tPar = Run-Benchmark -Services @("worker1", "worker2")

# Format numerique compatible avec Prometheus
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$seq = $tSeq.ToString("F3", $culture)
$par = $tPar.ToString("F3", $culture)

# Metriques
$metrics = @"
# TYPE g6_training_seconds gauge
g6_training_seconds{scenario="sequential"} $seq
g6_training_seconds{scenario="parallel"} $par
# TYPE g6_training_models gauge
g6_training_models{scenario="sequential"} 6
g6_training_models{scenario="parallel"} 6
"@

# Publication dans Pushgateway
Invoke-RestMethod `
    -Uri "http://localhost:9091/metrics/job/g6_infra" `
    -Method Put `
    -ContentType "text/plain; version=0.0.4" `
    -Body ($metrics + "`n")

Write-Host "Sequential: $seq seconds"
Write-Host "Parallel: $par seconds"
Write-Host "Metrics published successfully"
