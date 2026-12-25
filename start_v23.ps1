# One-click launcher for CB5T + FEP-AI Cognitive Organism v23 (Local Cortical Slice FEP Core, Port 8787)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== CB5T + FEP-AI Cognitive Organism v23 (Local Cortical Microcircuit Core) Launcher ===" -ForegroundColor Cyan

$ollamaOk = $false
try {
    $null = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
    $ollamaOk = $true
} catch {
    Write-Host "[INFO] Starting local Ollama server..." -ForegroundColor Yellow
    $ollamaExe = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $ollamaExe) {
        Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 3
        $ollamaOk = $true
    } elseif (Get-Command ollama -ErrorAction SilentlyContinue) {
        Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 3
        $ollamaOk = $true
    }
}

$kbPath = Join-Path $PSScriptRoot "memories_v23\semantic_kb.db"
if (-not (Test-Path $kbPath)) {
    Write-Host "[INFO] Building 526-entry Neutral Semantic KB..." -ForegroundColor Yellow
    python expand_kb_v20.py
}

$env:OLLAMA_MODEL = "gemma3:4b"
Write-Host "[INFO] Starting v23 server at http://127.0.0.1:8787/ (Pet UI: http://127.0.0.1:8787/pet)" -ForegroundColor Green
python -u server_v5.py
