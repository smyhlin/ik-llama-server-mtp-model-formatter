$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
  Write-Host "Installing uv for fast isolated Python setup..."
  try {
    irm https://astral.sh/uv/install.ps1 | iex
    $candidate = Join-Path $HOME ".local\bin\uv.exe"
    if (Test-Path $candidate) { $uv = Get-Item $candidate }
    else { $uv = Get-Command uv -ErrorAction SilentlyContinue }
  } catch {
    Write-Warning "uv installation failed; falling back to venv + pip."
  }
}
if ($uv) {
  & $uv.Source venv --python python .venv
  & $uv.Source pip install --python .\.venv\Scripts\python.exe -e .
} else {
  python -m venv .venv
  & .\.venv\Scripts\python.exe -m pip install --upgrade pip wheel setuptools
  & .\.venv\Scripts\python.exe -m pip install -e .
}
Write-Host "`nInstalled. Start the terminal UI with:`n  .\run.ps1`n"
