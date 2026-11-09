<#
  UFC Headliner Prediction Engine - one-click setup + launch for Windows 11 (PowerShell).

  Usage (from the project folder):
      powershell -ExecutionPolicy Bypass -File .\run.ps1            # set up (first time) and start the web app
      powershell -ExecutionPolicy Bypass -File .\run.ps1 -Refresh   # also download data + backtest + train first
      powershell -ExecutionPolicy Bypass -File .\run.ps1 -DebugMode # start with debug logging / tracebacks

  Works in Windows PowerShell 5.1 and PowerShell 7. Output can be saved for a bug report with
      powershell -ExecutionPolicy Bypass -File .\run.ps1 -DebugMode *> run-log.txt
#>
param(
    [switch]$Refresh,
    [switch]$DebugMode,
    [int]$Port = 8000
)
# "Stop" applies to PowerShell cmdlets. Native programs (python, pip) are run through Invoke-Native and
# checked with $LASTEXITCODE instead: Windows PowerShell 5.1 turns every stderr line of a native program into
# an error record when output is redirected (*> file, 2>&1, | Tee-Object), and with "Stop" the first Python
# log line (logs go to stderr) would abort the script.
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Invoke-Native {
    param([Parameter(Mandatory = $true)][string]$Exe, [string[]]$Arguments = @())
    $ErrorActionPreference = "Continue"   # local to this function
    & $Exe @Arguments
}

function Find-Python {
    foreach ($v in @("3.12", "3.13", "3.11", "3.10")) {
        try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { return ,@("py", "-$v") } } catch {}
    }
    # (the leading comma keeps a 1-element array from being unrolled into a plain string)
    try { & python -c "import sys; assert sys.version_info >= (3, 10)" 2>$null; if ($LASTEXITCODE -eq 0) { return ,@("python") } } catch {}
    throw "Python 3.10-3.13 was not found. Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH') and re-run."
}

$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$created = $false
if (-not (Test-Path $venvPy)) {
    $py = Find-Python
    Write-Host "Creating virtual environment (.venv) with $($py -join ' ') ..." -ForegroundColor Cyan
    $pyArgs = @($py | Select-Object -Skip 1)
    Invoke-Native -Exe $py[0] -Arguments ($pyArgs + @("-m", "venv", ".venv"))
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPy)) { throw "Could not create the virtual environment (.venv)." }
    $created = $true
}

$ver = (Invoke-Native -Exe $venvPy -Arguments @("-c", "import sys; print('%d.%d' % sys.version_info[:2])") | Out-String).Trim()
if ($ver -match '^\d+\.\d+$' -and [version]$ver -ge [version]"3.14") {
    Write-Host "Python $ver is newer than the tested 3.10-3.13; if installation fails, install Python 3.12, delete the .venv folder and re-run." -ForegroundColor Yellow
}

# Install only when needed (new venv or requirements.txt changed), so later launches also work offline.
$reqHash = (Get-FileHash -Algorithm SHA256 -Path (Join-Path $PSScriptRoot "requirements.txt")).Hash
$stamp = Join-Path $PSScriptRoot ".venv\requirements.sha256"
$installed = ""
if (Test-Path $stamp) { $installed = (Get-Content -Path $stamp -Raw).Trim() }
if ($created -or $installed -ne $reqHash) {
    Write-Host "Installing dependencies (a few minutes the first time) ..." -ForegroundColor Cyan
    Invoke-Native -Exe $venvPy -Arguments @("-m", "pip", "install", "--disable-pip-version-check", "-q", "--upgrade", "pip")
    # A package without a pre-built wheel for this Python (only possible on Python >= 3.14) builds without a C compiler.
    $oldWithExt = $env:WITH_EXTENSION
    $env:WITH_EXTENSION = "optional"
    Invoke-Native -Exe $venvPy -Arguments @("-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt")
    $pipExit = $LASTEXITCODE
    $env:WITH_EXTENSION = $oldWithExt
    if ($pipExit -ne 0) { throw "pip install failed - see the messages above (check your internet connection)." }
    Set-Content -Path $stamp -Value $reqHash -Encoding ASCII
}

$dbg = @()
if ($DebugMode) { $dbg = @("--debug") }

Invoke-Native -Exe $venvPy -Arguments (@("-m", "ufcpredictor") + $dbg + @("init"))
if ($LASTEXITCODE -ne 0) { throw "Initialising the database failed - see the messages above (log: data\logs\ufcpredictor.log)." }
$firstRun = -not (Test-Path ".\data\models\production_bundle.joblib")
if ($Refresh -or $firstRun) {
    Write-Host "Downloading data, running the historical backtest and training the model." -ForegroundColor Cyan
    Write-Host "The first run takes roughly 30-90 minutes (mostly polite, rate-limited downloads); later updates are incremental." -ForegroundColor Yellow
    Invoke-Native -Exe $venvPy -Arguments (@("-m", "ufcpredictor") + $dbg + @("refresh"))
    if ($LASTEXITCODE -ne 0) { Write-Host "Refresh reported a problem (see above). The app will still start; check the Data Sources page." -ForegroundColor Yellow }
}

Write-Host "Starting the web app on http://127.0.0.1:$Port  (Ctrl+C to stop)" -ForegroundColor Green
Invoke-Native -Exe $venvPy -Arguments (@("-m", "ufcpredictor") + $dbg + @("serve", "--port", "$Port"))
exit $LASTEXITCODE
