import logging
import requests
from requests.adapters import HTTPAdapter, Retry
from requests.exceptions import ConnectionError, Timeout, HTTPError, RequestException


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("APIClient")


class APIClient:
    """Cliente HTTP simples com health_check detalhado para diagnóstico de conexão."""

    def __init__(self, base_url: str, timeout: int = 10):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

        # Re-tentativas para erros transientes (ConnectionError, 502/503, etc.)
        retries = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[502, 503, 504],
            allowed_methods=["HEAD", "GET", "OPTIONS"],
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retries))
        self.session.mount("http://", HTTPAdapter(max_retries=retries))

    def health_check(self, endpoint: str = "/health") -> dict:
        """
        Verifica a saúde da API de forma robusta, retornando informações detalhadas
        sobre o sucesso ou falha da conexão.

        Returns:
            dict: Contém 'status' ('ok' ou 'error'), 'status_code', 'message',
                  'url_testada', 'tempo_resposta_s' (se aplicável) e 'erro' (se houver).
        """
        url = f"{self.base_url}{endpoint}"
        result = {
            "status": "error",
            "status_code": None,
            "message": "",
            "url_testada": url,
            "tempo_resposta_s": None,
            "erro": None,
        }

        logger.info("Iniciando health_check para %s", url)

        try:
            response = self.session.get(url, timeout=self.timeout)
            tempo = response.elapsed.total_seconds()
            result["tempo_resposta_s"] = tempo

            # Levanta exceção para status 4xx/5xx
            response.raise_for_status()

            result.update(
                {
                    "status": "ok",
                    "status_code": response.status_code,
                    "message": f"Conexão bem-sucedida. Resposta em {tempo:.3f}s.",
                }
            )
            logger.info("health_check OK: %s", result["message"])
            return result

        except ConnectionError as exc:
            msg = (
                "Falha de conexão. Verifique se a URL está correta, "
                "se o servidor está ativo e se a rede permite o tráfego."
            )
            result.update(
                {
                    "message": msg,
                    "erro": {"tipo": "ConnectionError", "detalhes": str(exc)},
                }
            )
            logger.error("health_check falhou (ConnectionError): %s - %s", url, exc)

        except Timeout as exc:
            msg = (
                f"Tempo limite de {self.timeout}s excedido. "
                "O servidor pode estar lento, inacessível ou a rede está instável."
            )
            result.update(
                {
                    "message": msg,
                    "erro": {"tipo": "Timeout", "detalhes": str(exc)},
                }
            )
            logger.error("health_check falhou (Timeout): %s - %s", url, exc)

        except HTTPError as exc:
            msg = (
                f"O servidor respondeu com status de erro {exc.response.status_code}. "
                "Isso geralmente indica problema interno na API, não na conexão."
            )
            result.update(
                {
                    "status_code": exc.response.status_code,
                    "message": msg,
                    "erro": {"tipo": "HTTPError", "detalhes": str(exc)},
                }
            )
            logger.error("health_check falhou (HTTPError): %s - %s", url, exc)

        except RequestException as exc:
            msg = f"Erro inesperado na requisição: {type(exc).__name__}."
            result.update(
                {
                    "message": msg,
                    "erro": {"tipo": type(exc).__name__, "detalhes": str(exc)},
                }
            )
            logger.error("health_check falhou (RequestException): %s - %s", url, exc)

        except Exception as exc:
            msg = f"Erro não tratado durante o health_check: {type(exc).__name__}."
            result.update(
                {
                    "message": msg,
                    "erro": {"tipo": type(exc).__name__, "detalhes": str(exc)},
                }
            )
            logger.exception("health_check falhou com erro inesperado: %s", url)

        return result


def testar_conexao(url: str = "https://httpbin.org/get", endpoint: str = "/get"):
    """
    Teste simples que pode ser executado para verificar a conexão.
    
    Exemplo de uso:
        python apiclient.py
    """
    client = APIClient(base_url=url)
    resultado = client.health_check(endpoint=endpoint)

    print("\n=== Resultado do Health Check ===")
    for chave, valor in resultado.items():
        print(f"{chave}: {valor}")

    if resultado["status"] == "ok":
        print("\nConexão estabelecida com sucesso!")
    else:
        print("\nFalha na conexão. Verifique os logs acima para mais detalhes.")


if __name__ == "__main__":
    # Altere a URL abaixo para a API que deseja testar.
    testar_conexao(url="http://localhost:8000", endpoint="/health")