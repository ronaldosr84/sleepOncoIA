import os
import base64
import io
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field, asdict
from pathlib import Path
from functools import wraps

import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from jinja2 import Template

# WeasyPrint é opcional - requer GTK+ runtime no Windows
try:
    from weasyprint import HTML, CSS
    from weasyprint.text.fonts import FontConfiguration
    WEASYPRINT_AVAILABLE = True
except (ImportError, OSError) as e:
    WEASYPRINT_AVAILABLE = False
    logger_import = logging.getLogger('sleeponcai')
    logger_import.warning(f'WeasyPrint não disponível: {e}. PDF não será gerado.')

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('sleeponcai')


# ============================================================================
# CONFIGURAÇÕES E CONSTANTES
# ============================================================================

class Config:
    """Configurações centralizadas da aplicação SleepOncAI."""
    
    #API_BASE_URL = os.getenv('SLEEPONCAI_API_URL', 'http://localhost:8000')
    API_BASE_URL = 'http://localhost:8000'
    API_TIMEOUT = 30
    API_MAX_RETRIES = int(os.getenv('SLEEPONCAI_API_MAX_RETRIES', '3'))
    APP_TITLE = 'SleepOncAI MVP'
    APP_ICON = '🌙'
    MAX_UPLOAD_SIZE_MB = 50
    SUPPORTED_FORMATS = ['.edf', '.csv', '.json', '.txt', '.xml']
    DEFAULT_USERNAME = 'admin'
    DEFAULT_PASSWORD = 'admin123'
    SECRET_KEY = os.getenv('SLEEPONCAI_SECRET_KEY', 'dev-secret-key-change-in-production')


# ============================================================================
# UTILITÁRIOS DE ESTADO E AUTENTICAÇÃO
# ============================================================================

def init_session_state() -> None:
    """Inicializa todas as chaves necessárias no session_state do Streamlit."""
    defaults = {
        'authenticated': False,
        'username': None,
        'current_page': 'Home',
        'uploaded_file': None,
        'analysis_result': None,
        'api_metrics': None,
        'pdf_bytes': None,
        'error_message': None,
        'last_activity': datetime.now(),
        'theme': 'light',
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def check_authentication() -> bool:
    """Verifica se o usuário está autenticado no session_state."""
    init_session_state()
    return st.session_state.get('authenticated', False)


def login(username: str, password: str) -> bool:
    """Realiza autenticação básica com credenciais padrão.
    
    Args:
        username: Nome de usuário.
        password: Senha do usuário.
    
    Returns:
        True se autenticado, False caso contrário.
    """
    if username == Config.DEFAULT_USERNAME and password == Config.DEFAULT_PASSWORD:
        st.session_state['authenticated'] = True
        st.session_state['username'] = username
        st.session_state['last_activity'] = datetime.now()
        logger.info(f'Usuário {username} autenticado com sucesso.')
        return True
    logger.warning(f'Tentativa de login falhou para usuário: {username}')
    return False


def logout() -> None:
    """Realiza logout limpando o session_state."""
    keys_to_clear = [
        'authenticated', 'username', 'uploaded_file', 'analysis_result',
        'api_metrics', 'pdf_bytes', 'error_message'
    ]
    for key in keys_to_clear:
        st.session_state[key] = None if key != 'authenticated' else False
    logger.info('Usuário desconectado.')


def require_auth(func):
    """Decorador para proteger páginas que exigem autenticação."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not check_authentication():
            st.warning('🔒 Por favor, faça login para acessar esta página.')
            render_login_page()
            return None
        return func(*args, **kwargs)
    return wrapper


# ============================================================================
# CLIENTE HTTP PARA API FASTAPI
# ============================================================================

class APIClient:
    """Cliente HTTP para comunicação com a API FastAPI do SleepOncAI.
    
    Responsável por realizar uploads, obter métricas, tratar erros,
    aplicar timeouts e executar retry logic.
    
    Attributes:
        base_url: URL base da API FastAPI.
        timeout: Timeout padrão para requisições em segundos.
        max_retries: Número máximo de tentativas em caso de falha.
        session: Sessão HTTP configurada com retry strategy.
    """
    
    def __init__(
        self,        
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        max_retries: Optional[int] = None
    ):
        self.base_url = (base_url or Config.API_BASE_URL).rstrip('/')
        self.timeout = timeout or Config.API_TIMEOUT
        self.max_retries = max_retries or Config.API_MAX_RETRIES
        self.session = requests.Session()
        self._configure_retries()
    
    def _configure_retries(self) -> None:
        """Configura a estratégia de retry na sessão HTTP."""
        retry_strategy = Retry(
            total=self.max_retries,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=['HEAD', 'GET', 'POST', 'PUT', 'DELETE', 'OPTIONS', 'TRACE']
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount('http://', adapter)
        self.session.mount('https://', adapter)
    
    def health_check(self) -> Dict[str, Any]:
        """Verifica o status da API.
        
        Returns:
            Dicionário com informações de saúde da API.
        """
        try:
            response = self.session.get(
                f'{self.base_url}/health', 
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f'Falha no health check: {e}')
            return {'status': 'unhealthy', 'error': str(e)}
    
    def upload_file(self, file_obj: Any, filename: Optional[str] = None) -> Dict[str, Any]:
        """Faz upload de um arquivo para a API.
        
        Args:
            file_obj: Objeto de arquivo (uploaded_file do Streamlit ou bytes).
            filename: Nome opcional do arquivo.
        
        Returns:
            Resposta da API em formato de dicionário.
        
        Raises:
            requests.exceptions.RequestException: Em caso de falha na requisição.
        """
        if hasattr(file_obj, 'name'):
            filename = filename or file_obj.name
            file_bytes = file_obj.getvalue()
        else:
            filename = filename or 'uploaded_file'
            file_bytes = file_obj
        
        files = {
            'file': (filename, io.BytesIO(file_bytes), 'application/octet-stream')
        }
        
        try:
            response = self.session.post(
                f'{self.base_url}/api/v1/upload',
                files=files,
                timeout=self.timeout
            )
            response.raise_for_status()
            logger.info(f'Upload realizado: {filename}')
            return response.json()
        except requests.exceptions.Timeout:
            logger.error('Timeout ao enviar arquivo para API.')
            raise requests.exceptions.Timeout('A API não respondeu dentro do tempo esperado.')
        except requests.exceptions.HTTPError as e:
            logger.error(f'Erro HTTP no upload: {e}')
            raise
        except requests.exceptions.RequestException as e:
            logger.error(f'Erro na comunicação com API: {e}')
            raise
    
    def get_metrics(self, analysis_id: str) -> Dict[str, Any]:
        """Obtém métricas de uma análise previamente processada.
        
        Args:
            analysis_id: Identificador único da análise.
        
        Returns:
            Dicionário com métricas da análise.
        """
        try:
            response = self.session.get(
                f'{self.base_url}/api/v1/metrics/{analysis_id}',
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f'Erro ao obter métricas {analysis_id}: {e}')
            raise
    
    def predict_fatigue(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Solicita predição de fadiga baseada em features.
        
        Args:
            features: Dicionário com features para o modelo.
        
        Returns:
            Dicionário com predição de fadiga.
        """
        try:
            response = self.session.post(
                f'{self.base_url}/api/v1/predict/fatigue',
                json=features,
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f'Erro na predição de fadiga: {e}')
            raise
    
    def close(self) -> None:
        """Fecha a sessão HTTP."""
        self.session.close()


# ============================================================================
# COMPONENTES DE VISUALIZAÇÃO (HIPNOGRAMAS E GRÁFICOS)
# ============================================================================

class SleepStage:
    """Mapeamento de estágios do sono para cores e rótulos."""
    
    LABELS = {
        0: 'Wake',
        1: 'N1',
        2: 'N2',
        3: 'N3',
        4: 'REM',
        -1: 'Unknown'
    }
    
    COLORS = {
        0: '#FF6B6B',      # Wake - vermelho
        1: '#4ECDC4',      # N1 - turquesa
        2: '#45B7D1',      # N2 - azul claro
        3: '#1A535C',      # N3 - azul escuro
        4: '#FFE66D',      # REM - amarelo
        -1: '#CCCCCC'      # Unknown - cinza
    }
    
    Y_POSITIONS = {
        0: 5,   # Wake no topo
        1: 4,
        2: 3,
        3: 2,
        4: 1,
        -1: 0
    }


def create_hypnogram(
    stages: List[int],
    timestamps: Optional[List[datetime]] = None,
    epoch_duration: int = 30,
    title: str = 'Hipnograma',
    height: int = 400
) -> go.Figure:
    """Cria um hipnograma interativo com Plotly.
    
    Args:
        stages: Lista de estágios do sono (0-4, -1 para desconhecido).
        timestamps: Lista opcional de timestamps.
        epoch_duration: Duração de cada época em segundos.
        title: Título do gráfico.
        height: Altura do gráfico.
    
    Returns:
        Figura Plotly do hipnograma.
    """
    if not stages:
        raise ValueError('A lista de estágios não pode estar vazia.')
    
    if timestamps is None:
        start_time = datetime.now().replace(hour=22, minute=0, second=0, microsecond=0)
        timestamps = [
            start_time + timedelta(seconds=i * epoch_duration)
            for i in range(len(stages))
        ]
    
    y_values = [SleepStage.Y_POSITIONS.get(s, 0) for s in stages]
    colors = [SleepStage.COLORS.get(s, '#CCCCCC') for s in stages]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=y_values,
        mode='lines',
        line=dict(shape='hv', color='#2C3E50', width=2),
        marker=dict(color=colors, size=4),
        name='Estágio do Sono',
        hovertemplate='%{x}<br>Estágio: %{text}<extra></extra>',
        text=[SleepStage.LABELS.get(s, 'Unknown') for s in stages]
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Tempo',
        yaxis_title='Estágio do Sono',
        yaxis=dict(
            tickmode='array',
            tickvals=[0, 1, 2, 3, 4, 5],
            ticktext=['Unknown', 'REM', 'N3', 'N2', 'N1', 'Wake'],
            range=[-0.5, 5.5]
        ),
        height=height,
        hovermode='x unified',
        template='plotly_white',
        showlegend=False
    )
    
    # Adiciona áreas coloridas de fundo para cada estágio
    for stage, y_pos in SleepStage.Y_POSITIONS.items():
        fig.add_hrect(
            y0=y_pos - 0.5,
            y1=y_pos + 0.5,
            fillcolor=SleepStage.COLORS[stage],
            opacity=0.1,
            line_width=0,
        )
    
    return fig


def create_metrics_chart(
    data: pd.DataFrame,
    metrics: List[str],
    title: str = 'Métricas Fisiológicas',
    height: int = 500
) -> go.Figure:
    """Cria gráficos interativos de métricas fisiológicas (HR, SpO2, etc.).
    
    Args:
        data: DataFrame com coluna 'timestamp' e métricas.
        metrics: Lista de colunas/métricas a serem plotadas.
        title: Título do gráfico.
        height: Altura do gráfico.
    
    Returns:
        Figura Plotly com subplots para cada métrica.
    """
    if 'timestamp' not in data.columns:
        raise ValueError("DataFrame deve conter coluna 'timestamp'.")
    
    valid_metrics = [m for m in metrics if m in data.columns]
    if not valid_metrics:
        raise ValueError('Nenhuma métrica válida encontrada no DataFrame.')
    
    fig = make_subplots(
        rows=len(valid_metrics),
        cols=1,
        shared_xaxes=True,
        subplot_titles=valid_metrics,
        vertical_spacing=0.08
    )
    
    colors = ['#E74C3C', '#3498DB', '#2ECC71', '#F39C12', '#9B59B6']
    
    for idx, metric in enumerate(valid_metrics, start=1):
        fig.add_trace(
            go.Scatter(
                x=data['timestamp'],
                y=data[metric],
                mode='lines',
                name=metric,
                line=dict(color=colors[(idx - 1) % len(colors)], width=2),
                hovertemplate=f'{metric}: %{{y}}<<br>Tempo: %{{x}}<<extra></extra>'
            ),
            row=idx,
            col=1
        )
    
    fig.update_layout(
        title=title,
        height=height,
        hovermode='x unified',
        template='plotly_white',
        showlegend=False
    )
    
    fig.update_xaxes(title_text='Tempo', row=len(valid_metrics), col=1)
    
    return fig


def create_fatigue_chart(
    predictions: List[Dict[str, Any]],
    title: str = 'Fadiga Predita ao Longo do Tempo',
    height: int = 400
) -> go.Figure:
    """Cria gráfico de fadiga predita ao longo do tempo.
    
    Args:
        predictions: Lista de dicionários com 'timestamp' e 'fatigue_score'.
        title: Título do gráfico.
        height: Altura do gráfico.
    
    Returns:
        Figura Plotly do gráfico de fadiga.
    """
    if not predictions:
        raise ValueError('A lista de predições não pode estar vazia.')
    
    df = pd.DataFrame(predictions)
    if 'timestamp' not in df.columns or 'fatigue_score' not in df.columns:
        raise ValueError("Predições devem conter 'timestamp' e 'fatigue_score'.")
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=df['fatigue_score'],
        mode='lines+markers',
        name='Fadiga Predita',
        line=dict(color='#E74C3C', width=3),
        marker=dict(size=8, color='#C0392B'),
        fill='tozeroy',
        fillcolor='rgba(231, 76, 60, 0.2)',
        hovertemplate='Fadiga: %{y:.2f}<br>Tempo: %{x}<extra></extra>'
    ))
    
    fig.add_hline(
        y=0.7,
        line_dash='dash',
        line_color='#E74C3C',
        annotation_text='Alto Risco',
        annotation_position='top right'
    )
    
    fig.add_hline(
        y=0.3,
        line_dash='dash',
        line_color='#F39C12',
        annotation_text='Risco Moderado',
        annotation_position='top right'
    )
    
    fig.update_layout(
        title=title,
        xaxis_title='Tempo',
        yaxis_title='Score de Fadiga (0-1)',
        yaxis=dict(range=[0, 1]),
        height=height,
        template='plotly_white',
        showlegend=False
    )
    
    return fig


# ============================================================================
# GERAÇÃO DE RELATÓRIOS PDF
# ============================================================================

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <title>{{ title }}</title>
    <style>
        @page { size: A4; margin: 2cm; }
        body { font-family: 'Helvetica Neue', Arial, sans-serif; color: #2C3E50; line-height: 1.6; }
        .header { text-align: center; border-bottom: 3px solid #3498DB; padding-bottom: 20px; margin-bottom: 30px; }
        .header h1 { color: #2C3E50; margin: 0; font-size: 28px; }
        .header p { color: #7F8C8D; margin: 5px 0; }
        .section { margin-bottom: 25px; }
        .section h2 { color: #3498DB; border-left: 5px solid #3498DB; padding-left: 10px; font-size: 20px; }
        .info-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }
        .info-item { background: #F8F9FA; padding: 12px; border-radius: 6px; }
        .info-item strong { color: #2C3E50; }
        .metric-box { background: #ECF0F1; padding: 15px; border-radius: 8px; margin: 10px 0; }
        .metric-value { font-size: 24px; font-weight: bold; color: #2980B9; }
        .chart-container { text-align: center; margin: 20px 0; page-break-inside: avoid; }
        .chart-container img { max-width: 100%; height: auto; border: 1px solid #BDC3C7; border-radius: 8px; }
        .risk-high { color: #E74C3C; font-weight: bold; }
        .risk-moderate { color: #F39C12; font-weight: bold; }
        .risk-low { color: #27AE60; font-weight: bold; }
        .footer { margin-top: 40px; padding-top: 20px; border-top: 1px solid #BDC3C7; font-size: 12px; color: #7F8C8D; text-align: center; }
        table { width: 100%; border-collapse: collapse; margin: 15px 0; }
        th, td { padding: 10px; text-align: left; border-bottom: 1px solid #BDC3C7; }
        th { background-color: #3498DB; color: white; }
    </style>
</head>
<body>
    <div class="header">
        <h1>{{ title }}</h1>
        <p>Paciente: {{ patient_name }} | ID: {{ patient_id }}</p>
        <p>Data do Exame: {{ exam_date }} | Gerado em: {{ generated_at }}</p>
    </div>
    
    <div class="section">
        <h2>Resumo Clínico</h2>
        <div class="info-grid">
            <div class="info-item"><strong>Duração do Sono:</strong> {{ sleep_duration }}</div>
            <div class="info-item"><strong>Eficiência do Sono:</strong> {{ sleep_efficiency }}%</div>
            <div class="info-item"><strong>Índice de Apneia:</strong> {{ ahi }}</div>
            <div class="info-item"><strong>Despertares:</strong> {{ awakenings }}</div>
        </div>
    </div>
    
    <div class="section">
        <h2>Métricas Principais</h2>
        <div class="info-grid">
            {% for metric in metrics %}
            <div class="metric-box">
                <div>{{ metric.name }}</div>
                <div class="metric-value">{{ metric.value }}</div>
                <div style="font-size: 12px; color: #7F8C8D;">{{ metric.unit }}</div>
            </div>
            {% endfor %}
        </div>
    </div>
    
    <div class="section">
        <h2>Hipnograma</h2>
        <div class="chart-container">
            <img src="data:image/png;base64,{{ hypnogram_image }}" alt="Hipnograma">
        </div>
    </div>
    
    <div class="section">
        <h2>Métricas Fisiológicas</h2>
        <div class="chart-container">
            <img src="data:image/png;base64,{{ metrics_chart_image }}" alt="Métricas Fisiológicas">
        </div>
    </div>
    
    <div class="section">
        <h2>Análise de Fadiga</h2>
        <div class="chart-container">
            <img src="data:image/png;base64,{{ fatigue_chart_image }}" alt="Fadiga Predita">
        </div>
        <p class="{{ risk_class }}">Classificação de Risco: {{ risk_label }}</p>
        <p>{{ fatigue_interpretation }}</p>
    </div>
    
    <div class="section">
        <h2>Recomendações</h2>
        <ul>
            {% for recommendation in recommendations %}
            <li>{{ recommendation }}</li>
            {% endfor %}
        </ul>
    </div>
    
    <div class="footer">
        <p>Relatório gerado automaticamente pelo SleepOncAI MVP.</p>
        <p>Este relatório não substitui a avaliação médica especializada.</p>
    </div>
</body>
</html>
"""


class ClinicalReportPDF:
    """Classe para criação de relatórios clínicos em PDF.
    
    Attributes:
        patient_name: Nome do paciente.
        patient_id: Identificador do paciente.
        exam_date: Data do exame.
        metrics: Lista de métricas para o relatório.
        charts: Dicionário com imagens dos gráficos em base64.
    """
    
    def __init__(
        self,
        patient_name: str,
        patient_id: str,
        exam_date: str,
        metrics: List[Dict[str, Any]],
        charts: Dict[str, str]
    ):
        self.patient_name = patient_name
        self.patient_id = patient_id
        self.exam_date = exam_date
        self.metrics = metrics
        self.charts = charts
        self.template = Template(HTML_TEMPLATE)
    
    def _fig_to_base64(self, fig: go.Figure, width: int = 800, height: int = 400) -> str:
        """Converte uma figura Plotly para string base64 PNG.
        
        Args:
            fig: Figura Plotly.
            width: Largura da imagem.
            height: Altura da imagem.
        
        Returns:
            String base64 da imagem PNG.
        """
        img_bytes = fig.to_image(format='png', width=width, height=height, scale=2)
        return base64.b64encode(img_bytes).decode('utf-8')
    
    def _calculate_risk(self, fatigue_score: float) -> Tuple[str, str]:
        """Classifica o risco de fadiga.
        
        Args:
            fatigue_score: Score de fadiga entre 0 e 1.
        
        Returns:
            Tupla com (label, class_name).
        """
        if fatigue_score >= 0.7:
            return ('Alto Risco', 'risk-high')
        elif fatigue_score >= 0.3:
            return ('Risco Moderado', 'risk-moderate')
        return ('Baixo Risco', 'risk-low')
    
    def generate(
        self,
        sleep_data: Dict[str, Any],
        hypnogram_fig: go.Figure,
        metrics_fig: go.Figure,
        fatigue_fig: go.Figure,
        recommendations: Optional[List[str]] = None
    ) -> bytes:
        """Gera o PDF do relatório clínico.
        
        Args:
            sleep_data: Dicionário com dados do sono.
            hypnogram_fig: Figura do hipnograma.
            metrics_fig: Figura de métricas fisiológicas.
            fatigue_fig: Figura de fadiga predita.
            recommendations: Lista de recomendações clínicas.
        
        Returns:
            Bytes do PDF gerado.
        """
        recommendations = recommendations or [
            'Manter higiene do sono adequada.',
            'Evitar cafeína após 14h.',
            'Consultar especialista em caso de sonolência diurna persistente.'
        ]
        
        fatigue_score = sleep_data.get('fatigue_score', 0.0)
        risk_label, risk_class = self._calculate_risk(fatigue_score)
        
        interpretations = {
            'risk-high': 'Paciente apresenta alto risco de fadiga. Recomenda-se avaliação médica prioritária.',
            'risk-moderate': 'Paciente apresenta risco moderado. Monitoramento e ajustes de hábitos são recomendados.',
            'risk-low': 'Paciente apresenta baixo risco de fadiga. Mantenha acompanhamento periódico.'
        }
        
        html_content = self.template.render(
            title='Relatório de Análise do Sono',
            patient_name=self.patient_name,
            patient_id=self.patient_id,
            exam_date=self.exam_date,
            generated_at=datetime.now().strftime('%d/%m/%Y %H:%M'),
            sleep_duration=sleep_data.get('sleep_duration', 'N/A'),
            sleep_efficiency=sleep_data.get('sleep_efficiency', 'N/A'),
            ahi=sleep_data.get('ahi', 'N/A'),
            awakenings=sleep_data.get('awakenings', 'N/A'),
            metrics=self.metrics,
            hypnogram_image=self._fig_to_base64(hypnogram_fig),
            metrics_chart_image=self._fig_to_base64(metrics_fig),
            fatigue_chart_image=self._fig_to_base64(fatigue_fig),
            risk_label=risk_label,
            risk_class=risk_class,
            fatigue_interpretation=interpretations.get(risk_class, ''),
            recommendations=recommendations
        )
        
        if not WEASYPRINT_AVAILABLE:
            logger.error('WeasyPrint não está disponível. Instale GTK+ runtime ou as dependências do sistema.')
            return b''  # Retorna bytes vazios em vez de quebrar
        
        font_config = FontConfiguration()
        html = HTML(string=html_content)
        css = CSS(string='@page { size: A4; margin: 2cm; }', font_config=font_config)
        
        pdf_bytes = html.write_pdf(stylesheets=[css], font_config=font_config)
        logger.info(f'PDF gerado para paciente {self.patient_id}')
        return pdf_bytes


# ============================================================================
# DADOS DE EXEMPLO E MOCK DA API
# ============================================================================

def generate_mock_analysis(file_name: str) -> Dict[str, Any]:
    """Gera dados de análise mockados para demonstração local.
    
    Args:
        file_name: Nome do arquivo analisado.
    
    Returns:
        Dicionário com resultado da análise.
    """
    np.random.seed(42)
    n_epochs = 960  # 8 horas de sono, épocas de 30s
    
    # Gera hipnograma realista
    stages = []
    current_stage = 0  # Wake inicial
    for _ in range(n_epochs):
        if np.random.random() < 0.05:
            current_stage = np.random.choice([0, 1, 2, 3, 4], p=[0.1, 0.1, 0.4, 0.25, 0.15])
        stages.append(int(current_stage))
    
    start_time = datetime.now().replace(hour=22, minute=0, second=0, microsecond=0)
    timestamps = [start_time + timedelta(seconds=i * 30) for i in range(n_epochs)]
    
    # Métricas fisiológicas
    hr = 60 + 10 * np.sin(np.linspace(0, 4 * np.pi, n_epochs)) + np.random.normal(0, 3, n_epochs)
    spo2 = 97 - 2 * np.random.random(n_epochs)
    
    # Fadiga predita
    fatigue_predictions = []
    for i in range(0, n_epochs, 60):
        score = 0.3 + 0.4 * (stages[i] == 0) + 0.2 * np.random.random()
        fatigue_predictions.append({
            'timestamp': timestamps[i].isoformat(),
            'fatigue_score': float(min(score, 1.0))
        })
    
    return {
        'analysis_id': f'analysis_{int(time.time())}',
        'file_name': file_name,
        'patient_name': 'Paciente Exemplo',
        'patient_id': 'P-0001',
        'exam_date': datetime.now().strftime('%d/%m/%Y'),
        'sleep_duration': '7h 52min',
        'sleep_efficiency': 88.5,
        'ahi': 4.2,
        'awakenings': 12,
        'fatigue_score': 0.62,
        'stages': stages,
        'timestamps': [t.isoformat() for t in timestamps],
        'metrics': {
            'hr': hr.tolist(),
            'spo2': spo2.tolist(),
            'timestamps': [t.isoformat() for t in timestamps]
        },
        'fatigue_predictions': fatigue_predictions,
        'status': 'completed'
    }


# ============================================================================
# PÁGINAS DO STREAMLIT
# ============================================================================

def render_login_page() -> None:
    """Renderiza a página de login."""
    st.title(f'{Config.APP_ICON} {Config.APP_TITLE}')
    st.markdown('### Login')
    
    with st.form('login_form'):
        username = st.text_input('Usuário', value='')
        password = st.text_input('Senha', type='password', value='')
        submitted = st.form_submit_button('Entrar', type='primary')
        
        if submitted:
            if login(username, password):
                st.success('Login realizado com sucesso!')
                st.rerun()
            else:
                st.error('Usuário ou senha inválidos.')
    
    st.info('Use usuário: **admin** e senha: **sleeponcai2024** para demo.')


def render_sidebar() -> None:
    """Renderiza a sidebar com navegação e informações do usuário."""
    with st.sidebar:
        st.title(f'{Config.APP_ICON} SleepOncAI')
        st.markdown(f'Bem-vindo, **{st.session_state.get("username", "Usuário")}**!')
        st.divider()
        
        page = st.radio(
            'Navegação',
            options=['Home', 'Upload & Análise', 'Métricas', 'Relatório PDF', 'Configurações'],
            index=['Home', 'Upload & Análise', 'Métricas', 'Relatório PDF', 'Configurações'].index(
                st.session_state.get('current_page', 'Home')
            )
        )
        st.session_state['current_page'] = page
        
        st.divider()
        st.markdown('### Status da API')
        api_client = APIClient()
        health = api_client.health_check()
        if health.get('status') == 'healthy':
            st.success('🟢 API Online')
        else:
            st.warning('🟡 API Offline / Modo Demo')
        api_client.close()
        
        st.divider()
        if st.button('Sair', use_container_width=True):
            logout()
            st.rerun()



def render_home_page() -> None:
    """Renderiza a página inicial."""
    st.title('🏠 Home')
    st.markdown('Bem-vindo ao **SleepOncAI MVP**.')
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric('Análises Hoje', 12, 2)
    with col2:
        st.metric('Pacientes Ativos', 48, 5)
    with col3:
        st.metric('API Status', 'Online' if APIClient().health_check().get('status') == 'healthy' else 'Demo')
    
    st.markdown('### Funcionalidades')
    st.markdown('- Upload de exames de polissonografia')
    st.markdown('- Visualização de hipnogramas interativos')
    st.markdown('- Métricas fisiológicas (HR, SpO2)')
    st.markdown('- Predição de fadiga com ML')
    st.markdown('- Geração de relatórios PDF clínicos')
    
    st.info('Navegue pelo menu lateral para começar.')



def render_upload_page() -> None:
    """Renderiza a página de upload e análise."""
    st.title('📤 Upload & Análise')
    
    uploaded_file = st.file_uploader(
        'Selecione o arquivo de exame do sono',
        type=[fmt.lstrip('.') for fmt in Config.SUPPORTED_FORMATS],
        accept_multiple_files=False,
        help=f'Formatos suportados: {", ".join(Config.SUPPORTED_FORMATS)}. Máximo {Config.MAX_UPLOAD_SIZE_MB}MB.'
    )
    
    if uploaded_file is not None:
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        st.session_state['uploaded_file'] = uploaded_file
        
        st.info(f'Arquivo: **{uploaded_file.name}** | Tamanho: **{file_size_mb:.2f} MB**')
        
        if file_size_mb > Config.MAX_UPLOAD_SIZE_MB:
            st.error(f'Arquivo excede o limite de {Config.MAX_UPLOAD_SIZE_MB}MB.')
            return
        
        if st.button('Analisar', type='primary', use_container_width=True):
            with st.spinner('Processando exame...'):
                api_client = APIClient()
                try:
                    health = api_client.health_check()
                    
                    if health.get('status') == 'healthy':
                        result = api_client.upload_file(uploaded_file)
                    else:
                        st.warning('API não disponível. Usando modo de demonstração.')
                        result = generate_mock_analysis(uploaded_file.name)
                    
                    st.session_state['analysis_result'] = result
                    st.success('Análise concluída com sucesso!')
                    
                except requests.exceptions.RequestException as e:
                    st.error(f'Erro na comunicação com API: {e}')
                    st.info('Tentando análise em modo demonstração...')
                    st.session_state['analysis_result'] = generate_mock_analysis(uploaded_file.name)
                    st.success('Análise de demonstração concluída!')
                finally:
                    api_client.close()
    
    if st.session_state.get('analysis_result'):
        st.divider()
        st.subheader('Resultado da Análise')
        result = st.session_state['analysis_result']
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Duração', result.get('sleep_duration', 'N/A'))
        c2.metric('Eficiência', f"{result.get('sleep_efficiency', 0)}%")
        c3.metric('IAH', result.get('ahi', 'N/A'))
        c4.metric('Despertares', result.get('awakenings', 'N/A'))



def render_metrics_page() -> None:
    """Renderiza a página de métricas e gráficos."""
    st.title('📊 Métricas')
    
    if not st.session_state.get('analysis_result'):
        st.warning('Nenhuma análise disponível. Faça upload na página anterior.')
        return
    
    result = st.session_state['analysis_result']
    
    # Recupera métricas da API ou usa resultado local
    api_client = APIClient()
    try:
        metrics = api_client.get_metrics(result['analysis_id'])
    except (requests.exceptions.RequestException, KeyError):
        metrics = result
    finally:
        api_client.close()
    
    st.session_state['api_metrics'] = metrics
    
    # Hipnograma
    stages = metrics.get('stages', [])
    timestamps = [datetime.fromisoformat(t) for t in metrics.get('timestamps', [])]
    
    if stages:
        fig_hypno = create_hypnogram(stages, timestamps, title='Hipnograma do Paciente')
        st.plotly_chart(fig_hypno, use_container_width=True)
    
    # Métricas fisiológicas
    metrics_data = metrics.get('metrics', {})
    if metrics_data and 'timestamps' in metrics_data:
        df = pd.DataFrame({
            'timestamp': [datetime.fromisoformat(t) for t in metrics_data['timestamps']],
            'HR': metrics_data.get('hr', []),
            'SpO2': metrics_data.get('spo2', [])
        })
        fig_metrics = create_metrics_chart(df, ['HR', 'SpO2'], title='Frequência Cardíaca e SpO2')
        st.plotly_chart(fig_metrics, use_container_width=True)
    
    # Fadiga predita
    fatigue_predictions = metrics.get('fatigue_predictions', [])
    if fatigue_predictions:
        fig_fatigue = create_fatigue_chart(fatigue_predictions, title='Predição de Fadiga ao Longo do Tempo')
        st.plotly_chart(fig_fatigue, use_container_width=True)


def render_report_page() -> None:
    """Renderiza a página de geração de relatório PDF."""
    st.title('📄 Relatório PDF')
    
    if not st.session_state.get('analysis_result'):
        st.warning('Nenhuma análise disponível. Faça upload na página anterior.')
        return
    
    result = st.session_state['analysis_result']
    
    if st.button('Gerar Relatório Clínico', type='primary', use_container_width=True):
        with st.spinner('Gerando PDF...'):
            try:
                stages = result.get('stages', [])
                timestamps = [datetime.fromisoformat(t) for t in result.get('timestamps', [])]
                
                fig_hypno = create_hypnogram(stages, timestamps, title='Hipnograma')
                
                metrics_data = result.get('metrics', {})
                df = pd.DataFrame({
                    'timestamp': [datetime.fromisoformat(t) for t in metrics_data.get('timestamps', [])],
                    'HR': metrics_data.get('hr', []),
                    'SpO2': metrics_data.get('spo2', [])
                })
                fig_metrics = create_metrics_chart(df, ['HR', 'SpO2'])
                
                fig_fatigue = create_fatigue_chart(result.get('fatigue_predictions', []))
                
                clinical_metrics = [
                    {'name': 'Duração do Sono', 'value': result.get('sleep_duration', 'N/A'), 'unit': 'horas'},
                    {'name': 'Eficiência do Sono', 'value': f"{result.get('sleep_efficiency', 0)}%", 'unit': 'percentual'},
                    {'name': 'Índice de Apneia/Hipopneia', 'value': result.get('ahi', 'N/A'), 'unit': 'eventos/hora'},
                    {'name': 'Despertares', 'value': result.get('awakenings', 'N/A'), 'unit': 'eventos'},
                ]
                
                report = ClinicalReportPDF(
                    patient_name=result.get('patient_name', 'Paciente'),
                    patient_id=result.get('patient_id', 'N/A'),
                    exam_date=result.get('exam_date', 'N/A'),
                    metrics=clinical_metrics,
                    charts={}
                )
                
                pdf_bytes = report.generate(
                    sleep_data=result,
                    hypnogram_fig=fig_hypno,
                    metrics_fig=fig_metrics,
                    fatigue_fig=fig_fatigue
                )
                
                st.session_state['pdf_bytes'] = pdf_bytes
                
                if not WEASYPRINT_AVAILABLE:
                    st.warning('⚠️ **WeasyPrint não disponível**: Geração de PDF desabilitada. Instale GTK+ runtime para ativar.')
                else:
                    st.success('Relatório PDF gerado com sucesso!')
                
            except Exception as e:
                logger.error(f'Erro ao gerar PDF: {e}')
                st.error(f'Erro ao gerar PDF: {e}')
    
    if not WEASYPRINT_AVAILABLE:
        st.info('💡 Para ativar geração de relatórios em PDF, instale o GTK+ runtime via: `choco install gtk+`')
    
    if st.session_state.get('pdf_bytes'):
        st.download_button(
            label='⬇️ Baixar Relatório PDF',
            data=st.session_state['pdf_bytes'],
            file_name=f'relatorio_sono_{result.get("patient_id", "paciente")}.pdf',
            mime='application/pdf',
            use_container_width=True
        )

def render_settings_page() -> None:
    """Renderiza a página de configurações."""
    st.title('⚙️ Configurações')
    
    with st.form('settings_form'):
        api_url = st.text_input('URL da API', value=Config.API_BASE_URL)
        timeout = st.number_input('Timeout (segundos)', min_value=5, max_value=120, value=Config.API_TIMEOUT)
        theme = st.selectbox('Tema', options=['light', 'dark'], index=0)
        submitted = st.form_submit_button('Salvar', type='primary')
        
        if submitted:
            st.session_state['theme'] = theme
            st.success('Configurações salvas (demonstração local).')
    
    st.markdown('### Informações do Sistema')
    st.markdown(f'- **Versão:** MVP Semana 4')
    st.markdown(f'- **Python:** {os.sys.version}')
    st.markdown(f'- **Diretório de trabalho:** {os.getcwd()}')


# ============================================================================
# APLICAÇÃO PRINCIPAL
# ============================================================================

def main() -> None:
    """Função principal da aplicação Streamlit."""
    st.set_page_config(
        page_title=Config.APP_TITLE,
        page_icon=Config.APP_ICON,
        layout='wide',
        initial_sidebar_state='expanded'
    )
    
    init_session_state()
    
    #if not check_authentication():
    #    render_login_page()
    #    return"""
    
    render_sidebar()
    
    page = st.session_state.get('current_page', 'Home')
    
    if page == 'Home':
        render_home_page()
    elif page == 'Upload & Análise':
        render_upload_page()
    elif page == 'Métricas':
        render_metrics_page()
    elif page == 'Relatório PDF':
        render_report_page()
    elif page == 'Configurações':
        render_settings_page()
    else:
        render_home_page()


if __name__ == '__main__':
    main()