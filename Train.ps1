$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:OMP_NUM_THREADS="2"
$env:OPENBLAS_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
# Preserve the supplied release model and train into an independent directory.
& ".\.venv\Scripts\python.exe" -m ml.train --out artifacts/retrained
if ($LASTEXITCODE -ne 0) { throw "Training failed." }
Write-Host "Training complete. Review artifacts/retrained/reports/metrics.json."
