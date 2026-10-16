# ==============================================================================
# CipherFrame Development Startup Script
# Starts FastAPI backend (port 8000) and launches React Vite frontend (port 5173).
# ==============================================================================

$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Starting CipherFrame Development Environment" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Verify virtual environment exists
if (-not (Test-Path $VenvPython)) {
    Write-Host "[ERROR] Python virtual environment not found at: $VenvPython" -ForegroundColor Red
    Write-Host "Please create a virtual environment first: python -m venv .venv" -ForegroundColor Yellow
    exit 1
}

# 2. Start FastAPI Backend in background
Write-Host "[1/3] Starting FastAPI backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
$BackendLog = Join-Path $ProjectRoot "backend.log"
$backendProcess = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --log-level info" `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $BackendLog `
    -RedirectStandardError $BackendLog `
    -PassThru

# 3. Wait for FastAPI to become ready
Write-Host "[2/3] Waiting for backend health check..." -ForegroundColor Yellow
$backendReady = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/health" -Method Get -TimeoutSec 2 -ErrorAction SilentlyContinue
        if ($resp -and $resp.status -eq "ok") {
            $backendReady = $true
            break
        }
    } catch {
        # Retry until timeout
    }

    if ($backendProcess.HasExited) {
        Write-Host "[ERROR] FastAPI process terminated unexpectedly." -ForegroundColor Red
        if (Test-Path $BackendLog) {
            Get-Content $BackendLog | Select-Object -Last 20
        }
        exit 1
    }
}

if (-not $backendReady) {
    Write-Host "[ERROR] FastAPI health check timed out after 15 seconds." -ForegroundColor Red
    if (Test-Path $BackendLog) {
        Get-Content $BackendLog | Select-Object -Last 20
    }
    Stop-Process -Id $backendProcess.Id -Force -ErrorAction SilentlyContinue
    exit 1
}

Write-Host "[SUCCESS] FastAPI backend is live and healthy." -ForegroundColor Green
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " CipherFrame Ready!" -ForegroundColor Green
Write-Host " Open User Interface:  http://localhost:5173" -ForegroundColor Green
Write-Host " Backend API Service:  http://127.0.0.1:8000 (Internal Proxy)" -ForegroundColor DarkGray
Write-Host " Press Ctrl+C in this console to stop both servers." -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# 4. Launch Vite Frontend in foreground and ensure backend cleanup on exit
try {
    Set-Location (Join-Path $ProjectRoot "frontend")
    Write-Host "[3/3] Launching Vite development server..." -ForegroundColor Cyan
    npm run dev -- --host --port 5173
} finally {
    Write-Host ""
    Write-Host "Shutting down background FastAPI server (PID: $($backendProcess.Id))..." -ForegroundColor Yellow
    Stop-Process -Id $backendProcess.Id -Force -ErrorAction SilentlyContinue
    Write-Host "All processes stopped. Goodbye!" -ForegroundColor Cyan
}
