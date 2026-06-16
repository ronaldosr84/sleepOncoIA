# SleepOncAI MVP - Setup Script PowerShell
# Automatiza a inicialização do projeto SleepOncAI MVP no Windows
# Requisitos: Windows PowerShell 5.1+ ou PowerShell Core 7+

#Requires -Version 5.1

[CmdletBinding()]
param()

# Configuração de tratamento de erros
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# Constantes
$ProjectName = "SleepOncAI MVP"
$PythonMinVersion = [Version]::new(3, 9)
$VenvPath = ".venv"
$EnvFile = ".env"
$RequirementsFile = "requirements.txt"
$Folders = @("data", "logs", "models", "notebooks", "src", "tests", "config")

# Cores para Write-Host
$ColorInfo = "Cyan"
$ColorSuccess = "Green"
$ColorError = "Red"
$ColorWarning = "Yellow"
$ColorDefault = "White"

# Funções utilitárias de log
function Log-Info {
    param([string]$Message)
    Write-Host "[INFO] $Message" -ForegroundColor $ColorInfo
}

function Log-Success {
    param([string]$Message)
    Write-Host "[OK] $Message" -ForegroundColor $ColorSuccess
}

function Log-Error {
    param([string]$Message)
    Write-Host "[ERRO] $Message" -ForegroundColor $ColorError
}

function Log-Warning {
    param([string]$Message)
    Write-Host "[AVISO] $Message" -ForegroundColor $ColorWarning
}

function Show-Header {
    Write-Host ""
    Write-Host "=====================================" -ForegroundColor $ColorInfo
    Write-Host "  Configuração do $ProjectName" -ForegroundColor $ColorInfo
    Write-Host "=====================================" -ForegroundColor $ColorInfo
    Write-Host ""
}

function Show-Footer {
    Write-Host ""
    Write-Host "=====================================" -ForegroundColor $ColorSuccess
    Write-Host "  Projeto configurado com sucesso!" -ForegroundColor $ColorSuccess
    Write-Host "=====================================" -ForegroundColor $ColorSuccess
    Write-Host ""
}

function Test-AdminPrivilege {
    $currentPrincipal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    return $currentPrincipal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Test-ExecutionPolicy {
    try {
        $policy = Get-ExecutionPolicy -Scope Process
        if ($policy -eq 'Restricted' -or $policy -eq 'AllSigned') {
            Log-Warning "Execution Policy atual no escopo Process: $policy"
            Log-Info "Tentando configurar Execution Policy para RemoteSigned (escopo Process)..."
            try {
                Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process -Force
                Log-Success "Execution Policy ajustada para RemoteSigned no escopo Process."
            }
            catch {
                Log-Error "Não foi possível ajustar a Execution Policy. Execute o PowerShell como Administrador ou use: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser"
                throw
            }
        }
        else {
            Log-Success "Execution Policy atual no escopo Process: $policy"
        }
    }
    catch {
        Log-Error "Falha ao verificar/configurar Execution Policy: $_"
        throw
    }
}

function Test-PythonInstalled {
    Log-Info "Verificando instalação do Python..."

    $pythonCommands = @("python", "python3", "py")
    $pythonExec = $null

    foreach ($cmd in $pythonCommands) {
        try {
            $versionOutput = & $cmd --version 2>&1
            if ($LASTEXITCODE -eq 0) {
                $versionString = ($versionOutput -replace "[^0-9.]", "").Trim()
                if (-not $versionString) { continue }
                $version = [Version]$versionString
                if ($version -ge $PythonMinVersion) {
                    $pythonExec = $cmd
                    Log-Success "Python encontrado: $versionOutput ($cmd)"
                    break
                }
                else {
                    Log-Warning "Python encontrado ($version) mas inferior ao requerido ($PythonMinVersion)."
                }
            }
        }
        catch {
            continue
        }
    }

    if (-not $pythonExec) {
        Log-Error "Python $PythonMinVersion ou superior não encontrado."
        Log-Info "Baixe em: https://www.python.org/downloads/"
        throw "Python $PythonMinVersion+ não encontrado"
    }

    return $pythonExec
}

function New-ProjectFolders {
    Log-Info "Criando estrutura de pastas do projeto..."
    foreach ($folder in $Folders) {
        if (-not (Test-Path -Path $folder)) {
            New-Item -ItemType Directory -Path $folder -Force | Out-Null
            Log-Success "Pasta criada: $folder"
        }
        else {
            Log-Info "Pasta já existe: $folder"
        }
    }
}

function New-VirtualEnvironment {
    param([string]$PythonExec)

    Log-Info "Verificando ambiente virtual..."
    if (Test-Path -Path $VenvPath) {
        Log-Info "Ambiente virtual já existe em $VenvPath. Pulando criação."
    }
    else {
        Log-Info "Criando ambiente virtual com $PythonExec..."
        try {
            & $PythonExec -m venv $VenvPath
            if ($LASTEXITCODE -ne 0) { throw "Falha ao criar ambiente virtual" }
            Log-Success "Ambiente virtual criado em $VenvPath"
        }
        catch {
            Log-Error "Erro ao criar ambiente virtual: $_"
            throw
        }
    }
}

function Install-Dependencies {
    Log-Info "Verificando dependências..."
    if (-not (Test-Path -Path $RequirementsFile)) {
        Log-Warning "Arquivo $RequirementsFile não encontrado. Criando arquivo vazio..."
        @"
# Dependências do SleepOncAI MVP
# Adicione suas dependências abaixo, exemplo:
# numpy>=1.24.0
# pandas>=2.0.0
# scikit-learn>=1.3.0
# flask>=2.3.0
# requests>=2.31.0
"@ | Set-Content -Path $RequirementsFile -Encoding UTF8
        Log-Success "Arquivo $RequirementsFile criado."
    }

    $venvPython = Join-Path $VenvPath "Scripts\python.exe"
    if (-not (Test-Path -Path $venvPython)) {
        throw "Executável do Python no ambiente virtual não encontrado: $venvPython"
    }

    try {
        Log-Info "Atualizando pip..."
        & $venvPython -m pip install --upgrade pip | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Falha ao atualizar pip" }
        Log-Success "pip atualizado."

        Log-Info "Instalando dependências do $RequirementsFile..."
        & $venvPython -m pip install -r $RequirementsFile
        if ($LASTEXITCODE -ne 0) { throw "Falha ao instalar dependências" }
        Log-Success "Dependências instaladas."
    }
    catch {
        Log-Error "Erro ao instalar dependências: $_"
        throw
    }
}

function New-EnvFile {
    Log-Info "Verificando arquivo .env..."
    if (Test-Path -Path $EnvFile) {
        Log-Info "Arquivo $EnvFile já existe. Pulando criação."
    }
    else {
        @"
# SleepOncAI MVP - Variáveis de Ambiente
# Configurações do projeto

PROJECT_NAME=SleepOncAI
DEBUG=True
LOG_LEVEL=INFO

# Caminhos de dados e modelos
DATA_PATH=./data
LOGS_PATH=./logs
MODELS_PATH=./models
CONFIG_PATH=./config

# Configurações da API (se houver)
API_HOST=127.0.0.1
API_PORT=8000

# Chaves de API (preencha com valores reais)
# OPENAI_API_KEY=your_openai_api_key_here
# HUGGINGFACE_API_KEY=your_huggingface_api_key_here
"@ | Set-Content -Path $EnvFile -Encoding UTF8
        Log-Success "Arquivo $EnvFile criado."
    }
}

function Show-Instructions {
    Show-Footer
    Log-Info "Próximos passos:"
    Write-Host "  1. Ative o ambiente virtual:" -ForegroundColor $ColorDefault
    Write-Host "     .\$VenvPath\Scripts\Activate.ps1" -ForegroundColor $ColorInfo
    Write-Host ""
    Write-Host "  2. Edite o arquivo $EnvFile com suas configurações." -ForegroundColor $ColorDefault
    Write-Host ""
    Write-Host "  3. Execute o projeto conforme a documentação." -ForegroundColor $ColorDefault
    Write-Host ""
    Write-Host "  4. Para desativar o ambiente virtual:" -ForegroundColor $ColorDefault
    Write-Host "     deactivate" -ForegroundColor $ColorInfo
    Write-Host ""

    if (Test-AdminPrivilege) {
        Log-Warning "Este script está sendo executado com privilégios de administrador."
        Write-Host "  Recomendamos executar o projeto normalmente sem admin, se possível." -ForegroundColor $ColorDefault
    }
    else {
        Log-Info "Script executado sem privilégios de administrador."
    }
}

# Fluxo principal
function Start-Setup {
    Show-Header

    try {
        Test-ExecutionPolicy

        $pythonExec = Test-PythonInstalled
        New-ProjectFolders
        New-VirtualEnvironment -PythonExec $pythonExec
        Install-Dependencies
        New-EnvFile
        Show-Instructions
    }
    catch {
        Log-Error "Setup interrompido: $_"
        exit 1
    }
}

Start-Setup