$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python -c "import sys; sys.exit(0 if sys.version_info[:2] in [(3,11),(3,12)] else 1)"
if ($LASTEXITCODE -ne 0) { throw "Use Python 3.11 or 3.12." }
python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw "Python 3.11 or 3.12 required." }
& ".\.venv\Scripts\python.exe" -m pip install --no-cache-dir -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
Write-Host "Setup complete. Run .\Start.ps1 next."
