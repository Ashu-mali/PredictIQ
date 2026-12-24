$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:OMP_NUM_THREADS="2"
$env:OPENBLAS_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
if (!(Test-Path ".\.venv\Scripts\python.exe")) { throw "Run Setup.ps1 first." }
Write-Host "Open http://localhost:8012. Keep this window open."
& ".\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8012
