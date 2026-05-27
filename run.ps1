$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .\.venv\Scripts\ik-mtp-formatter.exe)) {
    throw "Missing local installation. Run .\install.ps1 first."
}
& .\.venv\Scripts\ik-mtp-formatter.exe @args
