# Runs the full pipeline (or one stage) and appends all output to logs\pipeline.log.
# Safe to stop at any time (Ctrl+C, sleep, shutdown): re-run the same command and it resumes.
#   .\run_pipeline.ps1            # all stages
#   .\run_pipeline.ps1 rank       # a single stage
param([string]$Stage = "all", [Parameter(ValueFromRemainingArguments = $true)] $Rest)
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null
$env:PYTHONIOENCODING = "utf-8"
& .\.venv\Scripts\python.exe -u scripts\run.py $Stage @Rest 2>&1 | Tee-Object -FilePath logs\pipeline.log -Append
