
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Mesurer le temps global d'un scenario
function Run-Benchmark {
    param([string[]]$Services)

    $timer = [System.Diagnostics.Stopwatch]::StartNew()

    docker compose up -d --force-recreate @Services
    if ($LASTEXITCODE -ne 0) {
        throw "Erreur de demarrage"
    }

    $ids = @(docker compose ps -a -q @Services)

    if ($ids.Count -ne $Services.Count) {
        throw "Nombre de conteneurs incorrect"
    }

    $codes = @(docker wait @ids)
    $timer.Stop()

    if ($LASTEXITCODE -ne 0 -or
        $codes.Count -ne $ids.Count -or
        @($codes | Where-Object { $_ -ne "0" }).Count -gt 0) {
        throw "Erreur pendant l'entrainement"
    }

    return $timer.Elapsed.TotalSeconds
}

# 1. Entrainement sequentiel
Write-Host "=== SEQUENTIAL ==="
$tSeq = Run-Benchmark -Services @("sequential")

# 2. Entrainement parallele
Write-Host "=== PARALLEL ==="
$tPar = Run-Benchmark -Services @("worker1", "worker2")

# 3. Evaluation des modeles
docker compose run --rm evaluate-seq
if ($LASTEXITCODE -ne 0) {
    throw "Erreur evaluation sequentielle"
}

docker compose run --rm evaluate-par
if ($LASTEXITCODE -ne 0) {
    throw "Erreur evaluation parallele"
}

# 4. Preparation des metriques Prometheus
$culture = [System.Globalization.CultureInfo]::InvariantCulture

function Format-Number($value) {
    return [double]::Parse(
        [string]$value, $culture
    ).ToString("G17", $culture)
}

$metrics = @(
    "# TYPE g6_training_seconds gauge"
    ('g6_training_seconds{scenario="sequential"} ' + $tSeq.ToString("G17", $culture))
    ('g6_training_seconds{scenario="parallel"} ' + $tPar.ToString("G17", $culture))

    "# TYPE g6_training_models gauge"
    'g6_training_models{scenario="sequential"} 6'
    'g6_training_models{scenario="parallel"} 6'

    "# TYPE g6_mae gauge"
    "# TYPE g6_rmse gauge"
    "# TYPE g6_r2 gauge"
    "# TYPE g6_coverage_95 gauge"
    "# TYPE g6_disagreement gauge"
)

# 5. Lire les resultats des evaluations
foreach ($scenario in @("sequential", "parallel")) {

    $path = "results/evaluation/$scenario/metriques.csv"

    $rows = @(Import-Csv $path |
        Where-Object { $_.modele -eq "Ensemble" })

    if ($rows.Count -ne 2) {
        throw "Resultats Ensemble manquants dans $path"
    }

    foreach ($row in $rows) {

        $labels = 'scenario="{0}",test="{1}"' -f $scenario, $row.test

        $metrics += "g6_mae{$labels} $(Format-Number $row.mae)"
        $metrics += "g6_rmse{$labels} $(Format-Number $row.rmse)"
        $metrics += "g6_r2{$labels} $(Format-Number $row.r2)"
        $metrics += "g6_coverage_95{$labels} $(Format-Number $row.couverture_95)"
        $metrics += "g6_disagreement{$labels} $(Format-Number $row.desaccord)"
    }
}

# 6. Envoyer les metriques a Pushgateway
$body = ($metrics -join "`n") + "`n"

Invoke-RestMethod `
    -Uri "http://localhost:9091/metrics/job/g6_benchmark" `
    -Method Put `
    -ContentType "text/plain; version=0.0.4" `
    -Body $body

# 7. Afficher le resume
Write-Host "Sequential: $tSeq seconds"
Write-Host "Parallel: $tPar seconds"
Write-Host "Speedup: $($tSeq / $tPar)"
Write-Host "Metrics published successfully"
