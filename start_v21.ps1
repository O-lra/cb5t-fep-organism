# One-click launcher for CB5T + FEP-AI Cognitive Organism v21.2 (Windows PowerShell)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== CB5T + FEP-AI Cognitive Organism v21.2 Launcher ===" -ForegroundColor Cyan

# 1. Check Ollama connectivity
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
    } else {
        Write-Host "[WARN] Ollama not found. Install from https://ollama.com/ (fallback mode will be used)." -ForegroundColor Red
    }
}

# 2. Ensure required models exist
if ($ollamaOk -and (Get-Command ollama -ErrorAction SilentlyContinue)) {
    $models = (ollama list) -join "`n"
    if ($models -notmatch "gemma3:4b") {
        Write-Host "[INFO] Pulling gemma3:4b..." -ForegroundColor Yellow
        ollama pull gemma3:4b
    }
    if ($models -notmatch "paraphrase-multilingual") {
        Write-Host "[INFO] Pulling paraphrase-multilingual..." -ForegroundColor Yellow
        ollama pull paraphrase-multilingual
    }
}

# 3. Build 526-entry Neutral Semantic KB on first run
$kbPath = Join-Path $PSScriptRoot "memories_v21\semantic_kb.db"
if (-not (Test-Path $kbPath)) {
    Write-Host "[INFO] Building 526-entry Neutral Semantic KB (first run only)..." -ForegroundColor Yellow
    python expand_kb_v20.py
}

# 4. Launch v21.2 Web UI & API Server
$env:OLLAMA_MODEL = "gemma3:4b"
Write-Host "[INFO] Starting server at http://127.0.0.1:8785/ ..." -ForegroundColor Green
python -u server_v5.py
