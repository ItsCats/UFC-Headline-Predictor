<#
  UFC Headliner Prediction Engine - one-click setup + launch for Windows 11 (PowerShell).

  Usage (from the project folder):
      powershell -ExecutionPolicy Bypass -File .\run.ps1            # set up (first time) and start the web app
      powershell -ExecutionPolicy Bypass -File .\run.ps1 -Refresh   # also download data + backtest + train first
      powershell -ExecutionPolicy Bypass -File .\run.ps1 -DebugMode # start with debug logging / tracebacks
#>
param(
    [switch]$Refresh,
    [switch]$DebugMode,
    [int]$Port = 8000
)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Find-Python {
    foreach ($v in @("3.12", "3.13", "3.11", "3.10")) {
        try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { return ,@("py", "-$v") } } catch {}
    }
    # (the leading comma keeps a 1-element array from being unrolled into a plain string)
    try { & python -c "import sys; assert sys.version_info >= (3, 10)" 2>$null; if ($LASTEXITCODE -eq 0) { return ,@("python") } } catch {}
    throw "Python 3.10-3.13 was not found. Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and re-run."
}

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    $py = Find-Python
    Write-Host "Creating virtual environment (.venv) with $($py -join ' ') ..." -ForegroundColor Cyan
    $exe = $py[0]
    $pyArgs = @()
    if ($py.Length -gt 1) { $pyArgs = $py[1..($py.Length - 1)] }   # (1..0 would count DOWN in PowerShell)
    & $exe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
}
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Write-Host "Installing / checking dependencies ..." -ForegroundColor Cyan
& $venvPy -m pip install --disable-pip-version-check -q --upgrade pip
& $venvPy -m pip install --disable-pip-version-check -q -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed - see the messages above (check your internet connection)." }

$dbg = @()
if ($DebugMode) { $dbg = @("--debug") }

& $venvPy -m ufcpredictor @dbg init
$firstRun = -not (Test-Path ".\data\models\production_bundle.joblib")
if ($Refresh -or $firstRun) {
    Write-Host "Downloading data, running the historical backtest and training the model." -ForegroundColor Cyan
    Write-Host "The first run takes roughly 20-60 minutes (mostly polite, rate-limited downloads); later updates are incremental." -ForegroundColor Yellow
    & $venvPy -m ufcpredictor @dbg refresh
    if ($LASTEXITCODE -ne 0) { Write-Host "Refresh reported a problem (see above). The app will still start; check the Data Sources page." -ForegroundColor Yellow }
}

Write-Host "Starting the web app on http://127.0.0.1:$Port  (Ctrl+C to stop)" -ForegroundColor Green
& $venvPy -m ufcpredictor @dbg serve --port $Port
