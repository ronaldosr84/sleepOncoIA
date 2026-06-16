@echo off
setlocal enabledelayedexpansion

REM ============================================
REM SleepOncAI MVP - Setup Script for Windows
REM ============================================

title SleepOncAI MVP Setup

REM Color codes for Windows console (using FINDSTR trick for ANSI-like colors)
REM We use ANSI escape sequences if supported, otherwise fallback to plain text.
for /f "tokens=2 delims=: " %%a in ('ver') do set "WINVER=%%a"

REM Try to enable ANSI escape sequences via registry (for Windows 10+)
reg add HKCU\Console /v VirtualTerminalLevel /t REG_DWORD /d 1 /f >nul 2>&1

set "GREEN=[92m"
set "YELLOW=[93m"
set "RED=[91m"
set "BLUE=[94m"
set "RESET=[0m"

REM Helper functions for colored messages
REM Note: Using ANSI escape sequences directly in batch requires careful handling.
REM We'll use a simple subroutine with echo statements.

goto :main

:log_info
    echo %BLUE%[INFO]%RESET% %~1
    goto :eof

:log_success
    echo %GREEN%[OK]%RESET% %~1
    goto :eof

:log_warning
    echo %YELLOW%[AVISO]%RESET% %~1
    goto :eof

:log_error
    echo %RED%[ERRO]%RESET% %~1
    goto :eof

:main

call :log_info "=========================================="
call :log_info "SleepOncAI MVP - Setup para Windows"
call :log_info "=========================================="

REM ============================================
REM 1. Criar estrutura de pastas
REM ============================================
call :log_info "Passo 1/3: Criando estrutura de pastas..."

set "DIRS=data data/raw data/processed data/features data/metadata models models/checkpoints models/exports notebooks src src/data src/features src/models src/api src/utils config tests logs docs"

for %%d in (%DIRS%) do (
    if not exist "%%d" (
        mkdir "%%d" >nul 2>&1
        if errorlevel 1 (
            call :log_error "Falha ao criar diretorio %%d"
            goto :end_with_error
        ) else (
            call :log_success "Criado diretorio: %%d"
        )
    ) else (
        call :log_warning "Diretorio ja existe: %%d"
    )
)

REM ============================================
REM 2. Verificar Python 3.9+
REM ============================================
call :log_info "Passo 2/3: Verificando Python 3.9+..."

python --version >nul 2>&1
if errorlevel 1 (
    call :log_error "Python nao foi encontrado no PATH."
    call :log_error "Por favor, instale Python 3.9 ou superior: https://www.python.org/downloads/"
    goto :end_with_error
)

for /f "tokens=2" %%v in ('python --version 2^>^&1') do set "PY_VERSION=%%v"

for /f "tokens=1,2 delims=." %%a in ("%PY_VERSION%") do (
    set "PY_MAJOR=%%a"
    set "PY_MINOR=%%b"
)

if %PY_MAJOR% LSS 3 (
    call :log_error "Python %PY_VERSION% encontrado, mas requer Python 3.9+."
    goto :end_with_error
)

if %PY_MAJOR% EQU 3 (
    if %PY_MINOR% LSS 9 (
        call :log_error "Python %PY_VERSION% encontrado, mas requer Python 3.9+."
        goto :end_with_error
    )
)

call :log_success "Python %PY_VERSION% encontrado e compativel."

REM Verificar pip
python -m pip --version >nul 2>&1
if errorlevel 1 (
    call :log_error "pip nao encontrado. Tentando instalar..."
    python -m ensurepip --upgrade
    if errorlevel 1 (
        call :log_error "Falha ao instalar pip. Por favor instale manualmente."
        goto :end_with_error
    )
)
call :log_success "pip encontrado."

REM Criar ambiente virtual
if exist ".venv" (
    call :log_warning "Ambiente virtual .venv ja existe."
) else (
    call :log_info "Criando ambiente virtual (.venv)..."
    python -m venv .venv
    if errorlevel 1 (
        call :log_error "Falha ao criar ambiente virtual."
        goto :end_with_error
    )
    call :log_success "Ambiente virtual .venv criado."
)

REM ============================================
REM 3. Instalar dependencias
REM ============================================
call :log_info "Passo 3/3: Instalando dependencias..."

if not exist "requirements.txt" (
    call :log_warning "Arquivo requirements.txt nao encontrado. Criando template basico..."
    (
        echo # SleepOncAI MVP - Dependencias Python
        echo numpy
        echo pandas
        echo scikit-learn
        echo matplotlib
        echo seaborn
        echo flask
        echo python-dotenv
        echo pytest
        echo requests
        echo joblib
    ) > requirements.txt
    call :log_success "Template requirements.txt criado."
)

REM Atualizar pip dentro do venv
call :log_info "Atualizando pip no ambiente virtual..."
call .venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 (
    call :log_warning "Nao foi possivel atualizar pip, continuando..."
)

REM Instalar dependencias
call :log_info "Instalando pacotes de requirements.txt..."
call .venv\Scripts\pip.exe install -r requirements.txt
if errorlevel 1 (
    call :log_error "Falha ao instalar dependencias."
    goto :end_with_error
)
call :log_success "Dependencias instaladas com sucesso."

REM Criar .env a partir de .env.example
if not exist ".env" (
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        call :log_success "Arquivo .env criado a partir de .env.example"
    ) else (
        call :log_warning "Nenhum .env.example encontrado. Criando .env padrao..."
        (
            echo # SleepOncAI MVP - Configuracoes de Ambiente
            echo DEBUG=true
            echo LOG_LEVEL=INFO
            echo MODEL_PATH=models
            echo DATA_PATH=data
        ) > .env
        call :log_success "Arquivo .env padrao criado."
    )
) else (
    call :log_warning "Arquivo .env ja existe."
)

REM Criar arquivos de dados iniciais vazios (opcional)
if not exist "data\.gitkeep" (
    echo. > "data\.gitkeep"
    echo. > "models\.gitkeep"
    echo. > "logs\.gitkeep"
    call :log_success "Arquivos .gitkeep criados para diretorios vazios."
)

call :log_info "=========================================="
call :log_success "Setup concluido com sucesso!"
call :log_info "Para ativar o ambiente virtual, execute:"
call :log_info "    .venv\\Scripts\\activate.bat"
call :log_info "Para iniciar o projeto, consulte README.md"
call :log_info "=========================================="

goto :end

:end_with_error
call :log_error "=========================================="
call :log_error "Setup interrompido devido a erros."
call :log_error "=========================================="
exit /b 1

:end
endlocal
pause
exit /b 0