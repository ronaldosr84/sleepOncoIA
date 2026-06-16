#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# SleepOncAI - Script de Inicialização do Projeto
# =============================================================================
# Autor: SleepOncAI Team
# Descrição: Automatiza a criação da estrutura inicial, ambiente virtual,
#            instalação de dependências e preparação de diretórios.
# Uso: ./setup.sh
# =============================================================================

# Cores para mensagens no terminal
readonly COLOR_RESET='\033[0m'
readonly COLOR_GREEN='\033[0;32m'
readonly COLOR_YELLOW='\033[1;33m'
readonly COLOR_RED='\033[0;31m'
readonly COLOR_BLUE='\033[0;34m'
readonly COLOR_CYAN='\033[0;36m'

# Diretórios do projeto
readonly PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly VENV_DIR="${PROJECT_ROOT}/.venv"
readonly DATA_DIR="${PROJECT_ROOT}/data"
readonly MODELS_DIR="${PROJECT_ROOT}/models"
readonly LOGS_DIR="${PROJECT_ROOT}/logs"
readonly SRC_DIR="${PROJECT_ROOT}/src"
readonly TESTS_DIR="${PROJECT_ROOT}/tests"
readonly NOTEBOOKS_DIR="${PROJECT_ROOT}/notebooks"
readonly CONFIG_DIR="${PROJECT_ROOT}/config"
readonly ENV_FILE="${PROJECT_ROOT}/.env"
readonly ENV_EXAMPLE_FILE="${PROJECT_ROOT}/.env.example"
readonly REQUIREMENTS_FILE="${PROJECT_ROOT}/requirements.txt"

# =============================================================================
# Funções utilitárias
# =============================================================================

log_info() {
    printf "${COLOR_BLUE}[INFO]${COLOR_RESET} %s\n" "$1"
}

log_success() {
    printf "${COLOR_GREEN}[SUCESSO]${COLOR_RESET} %s\n" "$1"
}

log_warning() {
    printf "${COLOR_YELLOW}[AVISO]${COLOR_RESET} %s\n" "$1"
}

log_error() {
    printf "${COLOR_RED}[ERRO]${COLOR_RESET} %s\n" "$1" >&2
}

log_step() {
    printf "\n${COLOR_CYAN}▶ %s${COLOR_RESET}\n" "$1"
}

command_exists() {
    command -v "$1" >/dev/null 2>&1
}

cleanup_on_error() {
    log_error "Ocorreu uma falha durante a execução do setup."
    log_info "Verifique as mensagens acima e tente novamente."
    exit 1
}

trap cleanup_on_error ERR

# =============================================================================
# Verificações iniciais
# =============================================================================

log_step "Verificando pré-requisitos do sistema"

if ! command_exists python3; then
    log_error "Python 3 não está instalado ou não está no PATH."
    log_info "Instale o Python 3.9+ antes de continuar: https://www.python.org/downloads/"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
log_info "Python detectado: ${PYTHON_VERSION}"

REQUIRED_MAJOR=3
REQUIRED_MINOR=9
MAJOR=$(echo "${PYTHON_VERSION}" | cut -d. -f1)
MINOR=$(echo "${PYTHON_VERSION}" | cut -d. -f2)

if [[ "${MAJOR}" -lt ${REQUIRED_MAJOR} ]] || { [[ "${MAJOR}" -eq ${REQUIRED_MAJOR} ]] && [[ "${MINOR}" -lt ${REQUIRED_MINOR} ]]; }; then
    log_error "Python ${REQUIRED_MAJOR}.${REQUIRED_MINOR}+ é necessário. Versão atual: ${PYTHON_VERSION}"
    exit 1
fi

if ! command_exists pip3; then
    log_error "pip3 não está instalado."
    log_info "Instale o pip3 antes de continuar."
    exit 1
fi

log_success "Pré-requisitos verificados com sucesso."

# =============================================================================
# 1. Criar estrutura de pastas do projeto
# =============================================================================

log_step "Criando estrutura de pastas do projeto SleepOncAI"

directories=(
    "${SRC_DIR}"
    "${SRC_DIR}/sleeponcai"
    "${SRC_DIR}/sleeponcai/data"
    "${SRC_DIR}/sleeponcai/models"
    "${SRC_DIR}/sleeponcai/features"
    "${SRC_DIR}/sleeponcai/training"
    "${SRC_DIR}/sleeponcai/evaluation"
    "${SRC_DIR}/sleeponcai/utils"
    "${TESTS_DIR}"
    "${NOTEBOOKS_DIR}"
    "${CONFIG_DIR}"
    "${DATA_DIR}/raw"
    "${DATA_DIR}/processed"
    "${DATA_DIR}/external"
    "${MODELS_DIR}/trained"
    "${MODELS_DIR}/checkpoints"
    "${LOGS_DIR}"
)

for dir in "${directories[@]}"; do
    if [[ ! -d "${dir}" ]]; then
        mkdir -p "${dir}"
        log_success "Criado: ${dir}"
    else
        log_warning "Já existe: ${dir}"
    fi
done

log_success "Estrutura de pastas criada."

# =============================================================================
# 2. Criar ambiente virtual Python
# =============================================================================

log_step "Criando ambiente virtual Python"

if [[ -d "${VENV_DIR}" ]]; then
    log_warning "Ambiente virtual já existe em: ${VENV_DIR}"
    read -rp "Deseja recriá-lo? [s/N]: " recreate_venv
    if [[ "${recreate_venv}" =~ ^[Ss]$ ]]; then
        log_info "Removendo ambiente virtual antigo..."
        rm -rf "${VENV_DIR}"
        python3 -m venv "${VENV_DIR}"
        log_success "Ambiente virtual recriado em: ${VENV_DIR}"
    else
        log_info "Usando ambiente virtual existente."
    fi
else
    python3 -m venv "${VENV_DIR}"
    log_success "Ambiente virtual criado em: ${VENV_DIR}"
fi

# =============================================================================
# 3. Instalar dependências
# =============================================================================

log_step "Instalando dependências do projeto"

if [[ ! -f "${REQUIREMENTS_FILE}" ]]; then
    log_warning "Arquivo requirements.txt não encontrado. Criando arquivo base..."
    cat > "${REQUIREMENTS_FILE}" <<'EOF'
# SleepOncAI - Dependências do projeto
# Ciência de dados e machine learning
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0

# Utilitários
python-dotenv>=1.0.0
pyyaml>=6.0

# Logging e monitoramento
loguru>=0.7.0

# Testes
pytest>=7.4.0
pytest-cov>=4.1.0

# Qualidade de código
black>=23.0.0
flake8>=6.0.0

# Jupyter (opcional para notebooks)
jupyter>=1.0.0
ipython>=8.14.0
EOF
    log_success "Arquivo requirements.txt criado."
fi

log_info "Atualizando pip no ambiente virtual..."
"${VENV_DIR}/bin/pip" install --upgrade pip setuptools wheel

log_info "Instalando pacotes do requirements.txt..."
if "${VENV_DIR}/bin/pip" install -r "${REQUIREMENTS_FILE}"; then
    log_success "Dependências instaladas com sucesso."
else
    log_error "Falha ao instalar dependências."
    exit 1
fi

# =============================================================================
# 4. Criar arquivo .env a partir de .env.example
# =============================================================================

log_step "Configurando variáveis de ambiente (.env)"

if [[ -f "${ENV_FILE}" ]]; then
    log_warning "Arquivo .env já existe."
else
    if [[ -f "${ENV_EXAMPLE_FILE}" ]]; then
        cp "${ENV_EXAMPLE_FILE}" "${ENV_FILE}"
        log_success "Arquivo .env criado a partir de .env.example."
        log_warning "Edite o arquivo .env com suas configurações reais antes de executar o projeto."
    else
        log_warning "Arquivo .env.example não encontrado. Criando .env padrão..."
        cat > "${ENV_FILE}" <<'EOF'
# SleepOncAI - Variáveis de ambiente
# Edite este arquivo com as configurações do seu ambiente

# Modo de execução: development, staging, production
ENVIRONMENT=development

# Diretórios do projeto
DATA_DIR=./data
MODELS_DIR=./models
LOGS_DIR=./logs

# Configurações de ML
RANDOM_STATE=42
TEST_SIZE=0.2
N_ESTIMATORS=100

# Banco de dados (exemplo)
# DATABASE_URL=sqlite:///./data/sleeponcai.db

# API/Integrações (exemplo)
# API_KEY=sua_chave_aqui
# API_BASE_URL=https://api.exemplo.com/v1

# Logging
LOG_LEVEL=INFO
EOF
        log_success "Arquivo .env padrão criado."
    fi
fi

# =============================================================================
# 5. Criar diretórios de dados e modelos (garantia adicional)
# =============================================================================

log_step "Garantindo diretórios de dados e modelos"

mkdir -p "${DATA_DIR}/raw" "${DATA_DIR}/processed" "${DATA_DIR}/external"
mkdir -p "${MODELS_DIR}/trained" "${MODELS_DIR}/checkpoints"
mkdir -p "${LOGS_DIR}"

log_success "Diretórios de dados, modelos e logs verificados."

# =============================================================================
# 6. Criar arquivos iniciais opcionais (README, .gitignore, etc.)
# =============================================================================

log_step "Criando arquivos iniciais do projeto (se não existirem)"

if [[ ! -f "${PROJECT_ROOT}/.gitignore" ]]; then
    cat > "${PROJECT_ROOT}/.gitignore" <<'EOF'
# Ambiente virtual
.venv/
venv/
env/
ENV/

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Pytest
.pytest_cache/
.coverage
htmlcov/

# Jupyter
.ipynb_checkpoints

# Dados e modelos (grandes arquivos)
data/raw/*
data/processed/*
models/trained/*
models/checkpoints/*
!data/raw/.gitkeep
!data/processed/.gitkeep
!models/trained/.gitkeep
!models/checkpoints/.gitkeep

# Logs
logs/*
!logs/.gitkeep

# Ambiente
.env
.env.local

# IDEs
.vscode/
.idea/
*.swp
*.swo
*~

# Sistema operacional
.DS_Store
Thumbs.db
EOF
    log_success "Arquivo .gitignore criado."
fi

# Criar arquivos .gitkeep para manter diretórios vazios no git
for keep_dir in "${DATA_DIR}/raw" "${DATA_DIR}/processed" "${MODELS_DIR}/trained" "${MODELS_DIR}/checkpoints" "${LOGS_DIR}"; do
    if [[ ! -f "${keep_dir}/.gitkeep" ]]; then
        touch "${keep_dir}/.gitkeep"
        log_success "Criado: ${keep_dir}/.gitkeep"
    fi
done

# Criar __init__.py nos pacotes Python
for pkg in "${SRC_DIR}/sleeponcai" "${SRC_DIR}/sleeponcai/data" "${SRC_DIR}/sleeponcai/models" "${SRC_DIR}/sleeponcai/features" "${SRC_DIR}/sleeponcai/training" "${SRC_DIR}/sleeponcai/evaluation" "${SRC_DIR}/sleeponcai/utils"; do
    if [[ ! -f "${pkg}/__init__.py" ]]; then
        touch "${pkg}/__init__.py"
        log_success "Criado: ${pkg}/__init__.py"
    fi
done

# =============================================================================
# 7. Exibir instruções de próximos passos
# =============================================================================

log_step "Setup concluído com sucesso!"

cat <<EOF

${COLOR_GREEN}✅ SleepOncAI foi inicializado com sucesso!${COLOR_RESET}

${COLOR_CYAN}📁 Estrutura do projeto:${COLOR_RESET}
   - ${SRC_DIR}
   - ${DATA_DIR}
   - ${MODELS_DIR}
   - ${LOGS_DIR}
   - ${TESTS_DIR}
   - ${NOTEBOOKS_DIR}
   - ${CONFIG_DIR}

${COLOR_CYAN}🐍 Ambiente virtual:${COLOR_RESET}
   - ${VENV_DIR}

${COLOR_CYAN}⚙️  Próximos passos:${COLOR_RESET}

   1. Ative o ambiente virtual:
      ${COLOR_YELLOW}source ${VENV_DIR}/bin/activate${COLOR_RESET}

   2. Configure suas variáveis de ambiente:
      ${COLOR_YELLOW}nano ${ENV_FILE}${COLOR_RESET}

   3. Verifique se as dependências estão instaladas:
      ${COLOR_YELLOW}python -m pytest --version${COLOR_RESET}

   4. Execute os testes do projeto:
      ${COLOR_YELLOW}python -m pytest${COLOR_RESET}

   5. Comece a desenvolver no diretório:
      ${COLOR_YELLOW}${SRC_DIR}/sleeponcai/${COLOR_RESET}

${COLOR_YELLOW}💡 Dica:${COLOR_RESET} Para desativar o ambiente virtual, execute: ${COLOR_YELLOW}deactivate${COLOR_RESET}

${COLOR_GREEN}🚀 Boa sorte com o projeto SleepOncAI!${COLOR_RESET}

EOF

exit 0