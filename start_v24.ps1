# One-click launcher for Meu v24 (Spot Quadruped Spatial-VFE + Local Cortical Core, Port 8788)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== Meu v24: Spot Quadruped Spatial-VFE Simulator Launcher (Port 8788) ===" -ForegroundColor Cyan

try {
    $null = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
} catch {
    $ollamaExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $ollamaExe) {
        Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 3
    }
}

$kbPath = Join-Path $PSScriptRoot "memories_v24\semantic_kb.db"
if (-not (Test-Path $kbPath)) {
    python expand_kb_v20.py
}

$env:OLLAMA_MODEL = "gemma3:4b"
Write-Host "[INFO] Spot 3D Viewer : http://127.0.0.1:8788/spot" -ForegroundColor Green
Write-Host "[INFO] Pet Game UI    : http://127.0.0.1:8788/pet" -ForegroundColor Green
Write-Host "[INFO] Research UI    : http://127.0.0.1:8788/" -ForegroundColor Green
python -u server_v5.py
