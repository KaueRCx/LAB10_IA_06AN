# Instala o projeto no Windows (PowerShell): .\setup.ps1
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    Write-Host "Criando ambiente virtual..."
    python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
Write-Host "Instalando PyTorch (CPU)..."
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
Write-Host "Instalando dependências..."
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (-not (Test-Path ".env")) { Copy-Item .env.example .env }

Write-Host ""
Write-Host "Pronto! Para iniciar:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python -m app.cli serve"
Write-Host "Depois abra http://127.0.0.1:8000"
