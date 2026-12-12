<# Optional convenience entry point. The equivalent Python command is visible in README.md. #>
param([ValidateSet("all","training","infer","transfer","transfer-loso","cross","analysis","notebook","replay","test","verify")]
      [string]$Stage = "infer", [string]$Slot = "fresh_check")
$ErrorActionPreference = "Stop"
$env:CUDA_VISIBLE_DEVICES = ''
$Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) { throw "Missing project Python. See README.md." }
$env:PYTHONPATH = Join-Path $PSScriptRoot '.local\startup'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:TEMP = Join-Path $PSScriptRoot '.local\tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
& $Python -B -u (Join-Path $PSScriptRoot 'run_cpu.py') $Stage --slot $Slot
if ($LASTEXITCODE -ne 0) { throw "CPU workflow stopped with code $LASTEXITCODE" }
