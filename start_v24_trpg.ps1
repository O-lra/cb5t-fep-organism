# Start Meu v24-TRPG (Bayesian Role-Card Awakening + Spot Spatial-VFE + v22/v23 Cortical Core) on port 8789
Set-Location -Path $PSScriptRoot
Write-Host "Starting Meu v24-TRPG on http://127.0.0.1:8789/trpg ..." -ForegroundColor Cyan
python server_v5.py
