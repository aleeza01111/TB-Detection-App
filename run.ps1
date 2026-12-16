$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

# Ensure Node and Git are available if installed in default user locations
$NodeDir = "$env:LOCALAPPDATA\Programs\nodejs"
if ((Test-Path $NodeDir) -and ($env:PATH -notlike "*$NodeDir*")) {
    $env:PATH = "$NodeDir;$env:PATH"
}

$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

$ModelPath = Join-Path $RootDir "model\tb_model.pth"
if (-not (Test-Path $ModelPath)) {
    Write-Host "Trained model not found at $ModelPath. Running download + training first..." -ForegroundColor Yellow
    & $PythonExe (Join-Path $RootDir "model\download_dataset.py")
    & $PythonExe (Join-Path $RootDir "model\train.py")
}

Write-Host "Starting FastAPI backend on http://localhost:8000 ..." -ForegroundColor Cyan
$BackendProc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000" -WorkingDirectory (Join-Path $RootDir "backend") -PassThru

Write-Host "Starting Vite frontend on http://localhost:5173 ..." -ForegroundColor Cyan
$FrontendDir = Join-Path $RootDir "frontend"
if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Push-Location $FrontendDir
    & npm.cmd install
    Pop-Location
}

try {
    Push-Location $FrontendDir
    & npm.cmd run dev -- --port 5173
}
finally {
    if ($BackendProc -and -not $BackendProc.HasExited) {
        Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
