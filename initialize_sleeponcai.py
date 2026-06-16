"""
SleepOncAI - Complete Project Initialization.

Este arquivo único contém a estrutura completa de inicialização do projeto
SleepOncAI, incluindo aplicação FastAPI, gerador de dados sintéticos,
sistema de logging, inicialização do pacote e Dockerfile.

Os arquivos são apresentados como dicionários, onde cada chave é o caminho
relativo do arquivo e o valor é o conteúdo completo do arquivo. Isso permite
que a estrutura seja escrita automaticamente no sistema de arquivos através do
método ``write_all_files``.
"""

from __future__ import annotations

import os


class ProjectInitializer:
    """Gerencia a estrutura de arquivos do projeto SleepOncAI."""

    def __init__(self, base_dir: str = ".") -> None:
        """Inicializa o gerador de estrutura do projeto.

        Args:
            base_dir: Diretório raiz onde os arquivos serão criados.
        """
        self.base_dir = os.path.abspath(base_dir)
        self.files: dict[str, str] = {
            "src/api/main.py": self._main_py(),
            "src/data/synthetic_generator.py": self._synthetic_generator_py(),
            "src/utils/logger.py": self._logger_py(),
            "src/__init__.py": self._init_py(),
            "Dockerfile": self._dockerfile(),
        }

    def _main_py(self) -> str:
        return '''"""Ponto de entrada da aplicação FastAPI do SleepOncAI.

Este módulo fornece uma factory function para criar e configurar a aplicação
FastAPI com CORS, middlewares e rotas registradas.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from sleeponcai.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    """Gerencia o ciclo de vida da aplicação FastAPI.

    Args:
        app: Instância da aplicação FastAPI.

    Yields:
        None: Controle é transferido para a aplicação durante sua execução.
    """
    logger.info("Inicializando aplicação SleepOncAI...")
    yield
    logger.info("Finalizando aplicação SleepOncAI...")


def create_app() -> FastAPI:
    """Factory function para criar a aplicação FastAPI configurada.

    Returns:
        FastAPI: Aplicação configurada com CORS, middlewares e rotas.
    """
    app = FastAPI(
        title="SleepOncAI API",
        description="API para análise de sono e dados de wearables.",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Middleware para logar todas as requisições recebidas."""
        logger.info("Requisição %s %s", request.method, request.url.path)
        response = await call_next(request)
        logger.info("Resposta %s para %s", response.status_code, request.url.path)
        return response

    @app.get("/health", tags=["Health"])
    async def health_check() -> JSONResponse:
        """Endpoint de verificação de saúde da aplicação.

        Returns:
            JSONResponse: Status da aplicação.
        """
        return JSONResponse({"status": "healthy", "service": "SleepOncAI"})

    @app.get("/", tags=["Root"])
    async def root() -> dict[str, str]:
        """Endpoint raiz da aplicação.

        Returns:
            dict: Mensagem de boas-vindas.
        """
        return {"message": "Bem-vindo à API SleepOncAI"}

    logger.info("Aplicação FastAPI criada com sucesso")
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=8000, reload=True)
'''

    def _synthetic_generator_py(self) -> str:
        return '''"""Gerador de dados sintéticos de wearables para o SleepOncAI.

Este módulo fornece uma classe capaz de gerar dados sintéticos de frequência
cardíaca, SpO2, passos e sono, simulando o comportamento de dispositivos
wearables.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from sleeponcai.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class WearableConfig:
    """Configuração para geração de dados sintéticos de wearables.

    Attributes:
        days: Número de dias de dados a serem gerados.
        samples_per_day: Quantidade de amostras por dia.
        seed: Semente para reprodutibilidade dos dados aleatórios.
    """

    days: int = 7
    samples_per_day: int = 24
    seed: int | None = 42


class SyntheticWearableGenerator:
    """Gera dados sintéticos de wearables para testes e desenvolvimento.

    Attributes:
        config: Configuração de geração de dados.
    """

    def __init__(self, config: WearableConfig | None = None) -> None:
        """Inicializa o gerador com a configuração desejada.

        Args:
            config: Configuração de geração. Se None, usa a configuração padrão.
        """
        self.config = config or WearableConfig()
        if self.config.seed is not None:
            np.random.seed(self.config.seed)
        logger.info("SyntheticWearableGenerator inicializado: %s", self.config)

    def generate(self) -> pd.DataFrame:
        """Gera um DataFrame com dados sintéticos de wearables.

        Returns:
            pd.DataFrame: Dados com colunas timestamp, heart_rate, spo2, steps
            e sleep_stage.
        """
        total_samples = self.config.days * self.config.samples_per_day
        timestamps = [
            datetime.now() - timedelta(hours=i)
            for i in range(total_samples - 1, -1, -1)
        ]

        heart_rate = np.random.normal(loc=70, scale=10, size=total_samples).astype(float)
        heart_rate = np.clip(heart_rate, 50, 120)

        spo2 = np.random.normal(loc=97, scale=1.5, size=total_samples).astype(float)
        spo2 = np.clip(spo2, 90, 100)

        steps = np.random.poisson(lam=500, size=total_samples).astype(int)

        sleep_stages = ["awake", "light", "deep", "rem"]
        sleep_stage = np.random.choice(sleep_stages, size=total_samples).tolist()

        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "heart_rate": heart_rate,
                "spo2": spo2,
                "steps": steps,
                "sleep_stage": sleep_stage,
            }
        )
        logger.info("Dados sintéticos gerados: %d registros", len(df))
        return df

    def to_dict(self) -> dict[str, Any]:
        """Exporta os dados gerados como lista de dicionários.

        Returns:
            dict: Dados serializados com chave 'records'.
        """
        df = self.generate()
        return {"records": df.to_dict(orient="records")}

    def save_csv(self, path: str) -> None:
        """Salva os dados gerados em um arquivo CSV.

        Args:
            path: Caminho do arquivo CSV de destino.
        """
        df = self.generate()
        df.to_csv(path, index=False)
        logger.info("Dados sintéticos salvos em: %s", path)
'''

    def _logger_py(self) -> str:
        return '''"""Sistema de logging estruturado do SleepOncAI.

Este módulo configura um logger centralizado utilizando ``logging`` padrão do
Python, com formatação JSON-like para facilitar o parsing em ambientes de
produção.
"""

from __future__ import annotations

import logging
import sys
from typing import Any


class StructuredFormatter(logging.Formatter):
    """Formatador de logs em formato estruturado.

    Produz mensagens no formato:
    ``[timestamp] [LEVEL] [name] mensagem``.
    """

    def __init__(self) -> None:
        """Inicializa o formatador com o padrão estruturado."""
        super().__init__(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    def format(self, record: logging.LogRecord) -> str:
        """Formata um registro de log.

        Args:
            record: Registro de log a ser formatado.

        Returns:
            str: Mensagem formatada.
        """
        return super().format(record)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Obtém um logger configurado com formatação estruturada.

    Args:
        name: Nome do logger.
        level: Nível mínimo de log (padrão: INFO).

    Returns:
        logging.Logger: Logger configurado.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        handler.setFormatter(StructuredFormatter())
        logger.addHandler(handler)

    logger.propagate = False
    return logger


def configure_root_logger(level: int = logging.INFO) -> None:
    """Configura o logger raiz da aplicação.

    Args:
        level: Nível mínimo de log (padrão: INFO).
    """
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        handler.setFormatter(StructuredFormatter())
        root.addHandler(handler)
'''

    def _init_py(self) -> str:
        return '''"""Pacote raiz do SleepOncAI.

Inicializa o pacote Python e fornece acesso controlado aos submódulos.
"""

from __future__ import annotations

from sleeponcai.utils.logger import configure_root_logger, get_logger

__version__ = "0.1.0"
__all__ = ["get_logger", "configure_root_logger"]

configure_root_logger()
logger = get_logger(__name__)
logger.info("Pacote SleepOncAI v%s inicializado", __version__)
'''

    def _dockerfile(self) -> str:
        return '''# Dockerfile para a aplicação SleepOncAI

FROM python:3.11-slim

LABEL maintainer="SleepOncAI Team" \
      description="Container para API SleepOncAI" \
      version="0.1.0"

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD ["uvicorn", "sleeponcai.api.main:create_app", "--host", "0.0.0.0", "--port", "8000"]
'''

    def write_all_files(self) -> list[str]:
        """Escreve todos os arquivos do projeto no disco.

        Returns:
            list[str]: Lista de caminhos dos arquivos escritos.
        """
        written: list[str] = []
        for relative_path, content in self.files.items():
            full_path = os.path.join(self.base_dir, relative_path)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(content)
            written.append(full_path)
        return written

    def get_files(self) -> dict[str, str]:
        """Retorna o dicionário de arquivos gerados.

        Returns:
            dict[str, str]: Mapeamento de caminho relativo para conteúdo.
        """
        return self.files


def main() -> None:
    """Ponto de entrada para escrita da estrutura do projeto."""
    initializer = ProjectInitializer()
    written = initializer.write_all_files()
    for path in written:
        print(f"Arquivo criado: {path}")


if __name__ == "__main__":
    main()