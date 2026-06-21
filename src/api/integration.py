import pytest
import requests
import responses
import os
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timedelta

# Supondo que os módulos da aplicação sejam importados assim:
# from app.api_client import APIClient
# from app.uploader import Uploader
# from app.hypnogram import Hypnogram
# from app.metrics import MetricsChart
# from app.pdf_generator import PDFGenerator


# ============================================================
# Fixtures e Setup
# ============================================================

@pytest.fixture(scope="session")
def api_base_url():
    """Retorna a URL base da API para os testes."""
    return "http://localhost:8000"


@pytest.fixture(scope="session")
def api_client(api_base_url):
    """Fixture para cliente API configurado."""
    from app.api_client import APIClient
    client = APIClient(base_url=api_base_url, timeout=5, max_retries=3)
    yield client


@pytest.fixture(scope="function")
def mock_edf_file(tmp_path):
    """Fixture para arquivo EDF mockado."""
    file_path = tmp_path / "mock.edf"
    # Cabeçalho mínimo compatível com EDF: 256 bytes
    header = b"0       "  # version
    header += b"X X X X " * 8  # patient id, recording id etc.
    header += b"01.01.01"  # start date
    header += b"01.01.01"  # start time
    header += b"256" + b" " * 5  # header bytes
    header += b" " * 44  # reserved
    header += b"1" + b" " * 7  # number of data records
    header += b"1" + b" " * 7  # duration of data record
    header += b"1" + b" " * 3  # number of signals
    header += b" " * (256 - len(header))  # padding
    file_path.write_bytes(header)
    yield str(file_path)


@pytest.fixture(scope="function")
def analysis_result():
    """Fixture para resultado de análise."""
    return {
        "patient_id": "P001",
        "exam_id": "E001",
        "sleep_stages": ["W", "N1", "N2", "N3", "REM"],
        "timestamps": [
            "2024-01-01T22:00:00",
            "2024-01-01T22:30:00",
            "2024-01-01T23:00:00",
            "2024-01-01T23:30:00",
            "2024-01-02T00:00:00"
        ],
        "metrics": {
            "total_sleep_time": 480,
            "deep_sleep_percentage": 25.0,
            "rem_percentage": 20.0,
            "awakenings": 3
        }
    }


@pytest.fixture(scope="function")
def metrics_data():
    """Fixture para métricas."""
    return {
        "timestamps": [
            "2024-01-01T22:00:00",
            "2024-01-01T23:00:00",
            "2024-01-02T00:00:00"
        ],
        "values": [85, 78, 92],
        "metric_name": "Sleep Quality Index",
        "unit": "%"
    }


@pytest.fixture(scope="function")
def tmp_output_dir(tmp_path):
    """Fixture para diretório temporário de saída com cleanup."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    yield str(output_dir)
    # cleanup automático via tmp_path


@pytest.fixture(scope="function")
def requests_mock():
    """Fixture para ativar/desativar responses."""
    with responses.RequestsMock() as rsps:
        yield rsps


# ============================================================
# Testes de Conexão com API
# ============================================================

@responses.activate
def test_api_health_check_success(api_client):
    """Testa health check com resposta de sucesso."""
    responses.add(
        responses.GET,
        f"{api_client.base_url}/health",
        json={"status": "healthy"},
        status=200
    )
    result = api_client.health_check()
    assert result is True
    assert len(responses.calls) == 1
    assert responses.calls[0].request.url == f"{api_client.base_url}/health"


@responses.activate
def test_api_health_check_failure(api_client):
    """Testa health check com resposta de erro."""
    responses.add(
        responses.GET,
        f"{api_client.base_url}/health",
        json={"status": "unhealthy"},
        status=503
    )
    result = api_client.health_check()
    assert result is False


@responses.activate
def test_api_connection_timeout(api_client):
    """Testa timeout na conexão com a API."""
    def request_callback(request):
        raise requests.exceptions.Timeout("Connection timed out")

    responses.add_callback(
        responses.GET,
        f"{api_client.base_url}/health",
        callback=request_callback
    )
    with pytest.raises(requests.exceptions.Timeout):
        api_client.health_check()


@responses.activate
def test_api_retry_logic(api_client):
    """Testa lógica de retry em falhas transientes."""
    # Simula 2 falhas seguidas de 503 e depois sucesso
    responses.add(
        responses.GET,
        f"{api_client.base_url}/health",
        json={"status": "error"},
        status=503
    )
    responses.add(
        responses.GET,
        f"{api_client.base_url}/health",
        json={"status": "error"},
        status=503
    )
    responses.add(
        responses.GET,
        f"{api_client.base_url}/health",
        json={"status": "healthy"},
        status=200
    )
    result = api_client.health_check()
    assert result is True
    assert len(responses.calls) == 3


# ============================================================
# Testes de Upload
# ============================================================

@responses.activate
def test_upload_valid_file(api_client, mock_edf_file):
    """Testa upload de arquivo EDF válido."""
    responses.add(
        responses.POST,
        f"{api_client.base_url}/upload",
        json={"file_id": "12345", "status": "uploaded"},
        status=200
    )
    result = api_client.upload_file(mock_edf_file)
    assert result["status"] == "uploaded"
    assert result["file_id"] == "12345"
    assert "mock.edf" in responses.calls[0].request.body.decode("latin-1", errors="ignore")


@responses.activate
def test_upload_file_too_large(api_client, mock_edf_file):
    """Testa upload de arquivo muito grande."""
    responses.add(
        responses.POST,
        f"{api_client.base_url}/upload",
        json={"error": "File too large"},
        status=413
    )
    with pytest.raises(requests.exceptions.HTTPError):
        api_client.upload_file(mock_edf_file)


@responses.activate
def test_upload_invalid_format(api_client, tmp_path):
    """Testa upload de arquivo com formato inválido."""
    invalid_file = tmp_path / "invalid.txt"
    invalid_file.write_text("conteudo invalido")
    responses.add(
        responses.POST,
        f"{api_client.base_url}/upload",
        json={"error": "Invalid file format"},
        status=400
    )
    with pytest.raises(requests.exceptions.HTTPError):
        api_client.upload_file(str(invalid_file))


@responses.activate
def test_upload_corrupted_file(api_client, tmp_path):
    """Testa upload de arquivo corrompido."""
    corrupted_file = tmp_path / "corrupted.edf"
    corrupted_file.write_bytes(b"not a valid edf header")
    responses.add(
        responses.POST,
        f"{api_client.base_url}/upload",
        json={"error": "Corrupted file"},
        status=422
    )
    with pytest.raises(requests.exceptions.HTTPError):
        api_client.upload_file(str(corrupted_file))


@responses.activate
def test_upload_timeout(api_client, mock_edf_file):
    """Testa timeout durante upload."""
    def request_callback(request):
        raise requests.exceptions.Timeout("Upload timed out")

    responses.add_callback(
        responses.POST,
        f"{api_client.base_url}/upload",
        callback=request_callback
    )
    with pytest.raises(requests.exceptions.Timeout):
        api_client.upload_file(mock_edf_file)


# ============================================================
# Testes de Hipnograma
# ============================================================

def test_create_hypnogram_valid_stages(analysis_result):
    """Testa criação de hipnograma com estágios válidos."""
    from app.hypnogram import Hypnogram
    hypnogram = Hypnogram.create(stages=analysis_result["sleep_stages"])
    assert hypnogram is not None
    assert len(hypnogram.stages) == 5
    assert hypnogram.stages == analysis_result["sleep_stages"]


def test_create_hypnogram_with_timestamps(analysis_result):
    """Testa criação de hipnograma com timestamps associados."""
    from app.hypnogram import Hypnogram
    hypnogram = Hypnogram.create(
        stages=analysis_result["sleep_stages"],
        timestamps=analysis_result["timestamps"]
    )
    assert len(hypnogram.timestamps) == 5
    assert hypnogram.timestamps[0] == analysis_result["timestamps"][0]


def test_create_hypnogram_empty_stages():
    """Testa criação de hipnograma com lista vazia de estágios."""
    from app.hypnogram import Hypnogram
    with pytest.raises(ValueError) as exc_info:
        Hypnogram.create(stages=[])
    assert "empty" in str(exc_info.value).lower()


@pytest.mark.parametrize("invalid_stages", [
    ["W", "X", "N2"],  # estágio inválido
    ["W", 123, "N2"],  # tipo inválido
    None,  # nulo
])
def test_create_hypnogram_invalid_stages(invalid_stages):
    """Testa criação de hipnograma com estágios inválidos."""
    from app.hypnogram import Hypnogram
    with pytest.raises((ValueError, TypeError)):
        Hypnogram.create(stages=invalid_stages)


# ============================================================
# Testes de Métricas
# ============================================================

def test_create_metrics_chart_valid_data(metrics_data):
    """Testa criação de gráfico de métricas com dados válidos."""
    from app.metrics import MetricsChart
    chart = MetricsChart.create(
        timestamps=metrics_data["timestamps"],
        values=metrics_data["values"],
        metric_name=metrics_data["metric_name"],
        unit=metrics_data["unit"]
    )
    assert chart is not None
    assert chart.metric_name == "Sleep Quality Index"
    assert len(chart.values) == 3


def test_create_metrics_chart_missing_timestamp(metrics_data):
    """Testa criação de gráfico de métricas sem timestamps."""
    from app.metrics import MetricsChart
    with pytest.raises(ValueError) as exc_info:
        MetricsChart.create(
            timestamps=None,
            values=metrics_data["values"],
            metric_name=metrics_data["metric_name"]
        )
    assert "timestamp" in str(exc_info.value).lower()


@pytest.mark.parametrize("invalid_metrics", [
    {"timestamps": ["2024-01-01"], "values": [1, 2]},  # tamanhos diferentes
    {"timestamps": ["invalid"], "values": [85]},  # timestamp inválido
    {"timestamps": ["2024-01-01"], "values": ["abc"]},  # valor não numérico
])
def test_create_metrics_chart_invalid_metrics(invalid_metrics):
    """Testa criação de gráfico de métricas com dados inválidos."""
    from app.metrics import MetricsChart
    with pytest.raises((ValueError, TypeError)):
        MetricsChart.create(
            timestamps=invalid_metrics["timestamps"],
            values=invalid_metrics["values"],
            metric_name="Test Metric"
        )


def test_create_fatigue_chart_valid_predictions():
    """Testa criação de gráfico de fadiga com predições válidas."""
    from app.metrics import FatigueChart
    predictions = [0.1, 0.4, 0.8, 0.2]
    chart = FatigueChart.create(predictions=predictions)
    assert chart is not None
    assert chart.predictions == predictions
    assert len(chart.risk_levels) == 4


# ============================================================
# Testes de Geração de PDF
# ============================================================

def test_pdf_generation_success(analysis_result, tmp_output_dir):
    """Testa geração de PDF com dados completos."""
    from app.pdf_generator import PDFGenerator
    generator = PDFGenerator(output_dir=tmp_output_dir)
    pdf_path = generator.generate(analysis_result)
    assert os.path.exists(pdf_path)
    assert pdf_path.endswith(".pdf")
    assert os.path.getsize(pdf_path) > 0


def test_pdf_generation_with_all_charts(analysis_result, metrics_data, tmp_output_dir):
    """Testa geração de PDF com todos os gráficos."""
    from app.pdf_generator import PDFGenerator
    generator = PDFGenerator(output_dir=tmp_output_dir)
    analysis_result["metrics_chart"] = metrics_data
    analysis_result["fatigue_chart"] = {"predictions": [0.1, 0.5, 0.9]}
    pdf_path = generator.generate(analysis_result)
    assert os.path.exists(pdf_path)
    assert os.path.getsize(pdf_path) > 0


def test_pdf_generation_missing_data(tmp_output_dir):
    """Testa geração de PDF com dados ausentes."""
    from app.pdf_generator import PDFGenerator
    generator = PDFGenerator(output_dir=tmp_output_dir)
    with pytest.raises(ValueError) as exc_info:
        generator.generate({})
    assert "missing" in str(exc_info.value).lower()


@pytest.mark.parametrize("risk_score,expected_classification", [
    (0.15, "Baixo Risco"),
    (0.45, "Risco Moderado"),
    (0.75, "Alto Risco"),
])
def test_pdf_risk_classification(risk_score, expected_classification, analysis_result, tmp_output_dir):
    """Testa classificação de risco no PDF."""
    from app.pdf_generator import PDFGenerator
    generator = PDFGenerator(output_dir=tmp_output_dir)
    analysis_result["fatigue_risk_score"] = risk_score
    pdf_path = generator.generate(analysis_result)
    assert os.path.exists(pdf_path)
    # Verifica se classificação foi processada corretamente
    assert generator.last_risk_classification == expected_classification


# ============================================================
# Testes E2E (End-to-End)
# ============================================================

@responses.activate
def test_full_workflow_upload_to_pdf(api_client, mock_edf_file, analysis_result, tmp_output_dir):
    """Testa workflow completo: upload, análise, geração de PDF."""
    from app.pdf_generator import PDFGenerator
    # Mock upload
    responses.add(
        responses.POST,
        f"{api_client.base_url}/upload",
        json={"file_id": "12345", "status": "uploaded"},
        status=200
    )
    # Mock análise
    responses.add(
        responses.POST,
        f"{api_client.base_url}/analyze/12345",
        json=analysis_result,
        status=200
    )
    upload_result = api_client.upload_file(mock_edf_file)
    analysis = api_client.analyze(upload_result["file_id"])
    generator = PDFGenerator(output_dir=tmp_output_dir)
    pdf_path = generator.generate(analysis)
    assert os.path.exists(pdf_path)
    assert len(responses.calls) == 2


@responses.activate
def test_full_workflow_with_api_failure(api_client, mock_edf_file, analysis_result, tmp_output_dir):
    """Testa workflow completo com falha na API."""
    from app.pdf_generator import PDFGenerator
    responses.add(
        responses.POST,
        f"{api_client.base_url}/upload",
        json={"error": "Internal Server Error"},
        status=500
    )
    with pytest.raises(requests.exceptions.HTTPError):
        api_client.upload_file(mock_edf_file)
    # Verifica que PDF não foi gerado
    generator = PDFGenerator(output_dir=tmp_output_dir)
    assert len(os.listdir(tmp_output_dir)) == 0


@responses.activate
def test_full_workflow_with_mock_data(api_client, analysis_result, tmp_output_dir):
    """Testa workflow completo com dados mockados sem upload real."""
    from app.pdf_generator import PDFGenerator
    responses.add(
        responses.POST,
        f"{api_client.base_url}/analyze/mock",
        json=analysis_result,
        status=200
    )
    analysis = api_client.analyze("mock")
    generator = PDFGenerator(output_dir=tmp_output_dir)
    pdf_path = generator.generate(analysis)
    assert os.path.exists(pdf_path)


# ============================================================
# Testes de Tratamento de Erro
# ============================================================

@responses.activate
def test_error_handling_invalid_json(api_client):
    """Testa tratamento de resposta JSON inválida."""
    responses.add(
        responses.GET,
        f"{api_client.base_url}/health",
        body="not json",
        status=200
    )
    with pytest.raises(json.JSONDecodeError):
        api_client.health_check()


@responses.activate
def test_error_handling_network_error(api_client):
    """Testa tratamento de erro de rede."""
    def request_callback(request):
        raise requests.exceptions.ConnectionError("Network error")

    responses.add_callback(
        responses.GET,
        f"{api_client.base_url}/health",
        callback=request_callback
    )
    with pytest.raises(requests.exceptions.ConnectionError):
        api_client.health_check()


@responses.activate
def test_error_handling_malformed_response(api_client):
    """Testa tratamento de resposta malformada."""
    responses.add(
        responses.GET,
        f"{api_client.base_url}/health",
        json={"unexpected": "structure"},
        status=200
    )
    with pytest.raises(KeyError):
        api_client.health_check()