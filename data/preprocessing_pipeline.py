import os
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class PhysiologicalRanges:
    """Ranges fisiológicos padrão para validação de sinais de sono."""

    hr_min: float = 30.0
    hr_max: float = 200.0
    spo2_min: float = 70.0
    spo2_max: float = 100.0
    acc_min: float = -10.0
    acc_max: float = 10.0
    resp_min: float = 4.0
    resp_max: float = 40.0


class PreprocessingPipeline:
    """Pipeline completo de pré-processamento para o SleepOncAI MVP.

    Responsável por limpeza, validação, resampling, normalização e engenharia
    de features de sinais fisiológicos de sono. O pipeline espera um DataFrame
    com colunas de timestamp e sinais (HR, SpO2, accelerometer, etc.).

    Attributes:
        sampling_rate_hz (float): Taxa de amostragem original dos sinais.
        target_epoch_seconds (int): Duração do época de saída (padrão 30 s).
        signal_columns (List[str]): Colunas de sinais a serem processadas.
        feature_names (List[str]): Nomes das features geradas.
        ranges (PhysiologicalRanges): Ranges fisiológicos para validação.
        statistics_ (dict): Estatísticas usadas para normalização (média/std).
    """

    def __init__(
        self,
        sampling_rate_hz: float = 1.0,
        target_epoch_seconds: int = 30,
        signal_columns: Optional[List[str]] = None,
        ranges: Optional[PhysiologicalRanges] = None,
    ):
        """Inicializa o pipeline de pré-processamento.

        Args:
            sampling_rate_hz: Taxa de amostragem original dos sinais (Hz).
            target_epoch_seconds: Tamanho do época de saída em segundos.
            signal_columns: Lista de colunas de sinais. Se None, detecta as
                colunas numéricas exceto o timestamp.
            ranges: Instância de PhysiologicalRanges com ranges fisiológicos.
        """
        self.sampling_rate_hz = sampling_rate_hz
        self.target_epoch_seconds = target_epoch_seconds
        self.signal_columns = signal_columns or []
        self.ranges = ranges or PhysiologicalRanges()
        self.feature_names: List[str] = []
        self.statistics_: dict = {}

    # ------------------------------------------------------------------
    # Métodos públicos do pipeline
    # ------------------------------------------------------------------
    def fit_transform(
        self, df: pd.DataFrame, timestamp_col: str = "timestamp"
    ) -> pd.DataFrame:
        """Aplica todo o pipeline de pré-processamento no DataFrame.

        Ordem de execução: limpeza -> validação -> resampling -> normalização
        -> engenharia de features.

        Args:
            df: DataFrame com os sinais brutos.
            timestamp_col: Nome da coluna de timestamp.

        Returns:
            DataFrame processado, indexado por timestamp com épocas de 30 s.
        """
        df = df.copy()
        df = self._ensure_timestamp(df, timestamp_col)

        if not self.signal_columns:
            self.signal_columns = self._detect_signal_columns(df, timestamp_col)

        df = self.remove_outliers(df)
        df = self.handle_missing_values(df)
        df = self.validate_ranges(df)
        df = self.resample_to_30s(df)
        df = self.normalize_signals(df)
        df = self.add_engineered_features(df)

        return df

    def remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers espúrios usando o método do IQR.

        Para cada coluna de sinal, valores fora de [Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]
        são substituídos por NaN para posterior imputação.

        Args:
            df: DataFrame de entrada.

        Returns:
            DataFrame com outliers removidos (NaN).
        """
        df = df.copy()
        for col in self.signal_columns:
            if col not in df.columns:
                continue
            series = df[col].astype(float)
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            df[col] = series.where((series >= lower) & (series <= upper))
        return df

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        method: str = "interpolate",
        max_gap_seconds: int = 60,
    ) -> pd.DataFrame:
        """Imputa ou remove valores faltantes nos sinais.

        Args:
            df: DataFrame de entrada.
            method: Método de imputação: 'interpolate', 'forward_fill', 'mean'.
            max_gap_seconds: Tamanho máximo de gap aceito para interpolação (s).

        Returns:
            DataFrame com valores faltantes tratados.
        """
        df = df.copy()
        for col in self.signal_columns:
            if col not in df.columns:
                continue

            series = df[col].astype(float)
            expected_interval = 1.0 / self.sampling_rate_hz
            max_gap_samples = int(max_gap_seconds / expected_interval)

            # Só interpola gaps curtos; gaps maiores permanecem NaN
            series = series.interpolate(method="linear", limit=max_gap_samples)

            if method == "forward_fill":
                series = series.ffill(limit=max_gap_samples).bfill(limit=max_gap_samples)
            elif method == "mean":
                series = series.fillna(series.mean())
            else:  # default interpolate
                series = series.ffill(limit=max_gap_samples).bfill(limit=max_gap_samples)

            df[col] = series

        return df

    def validate_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        """Valida ranges fisiológicos e marca valores fora como NaN.

        Colunas reconhecidas: hr, heart_rate, spo2, spO2, accelerometer_x/y/z,
        respiration, resp.

        Args:
            df: DataFrame de entrada.

        Returns:
            DataFrame com valores fora dos ranges fisiológicos removidos.
        """
        df = df.copy()

        def in_range(series: pd.Series, low: float, high: float) -> pd.Series:
            return series.where((series >= low) & (series <= high))

        for col in self.signal_columns:
            if col not in df.columns:
                continue
            lower = col.lower()
            if lower in ("hr", "heart_rate"):
                df[col] = in_range(df[col], self.ranges.hr_min, self.ranges.hr_max)
            elif lower in ("spo2", "spo2_"):
                df[col] = in_range(df[col], self.ranges.spo2_min, self.ranges.spo2_max)
            elif lower in ("accelerometer", "accelerometer_x", "accelerometer_y", "accelerometer_z"):
                df[col] = in_range(df[col], self.ranges.acc_min, self.ranges.acc_max)
            elif lower in ("respiration", "resp", "respiratory_rate"):
                df[col] = in_range(df[col], self.ranges.resp_min, self.ranges.resp_max)

        return df

    def resample_to_30s(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reamostra os sinais para janelas de 30 segundos.

        Usa média por janela; para o sinal de SpO2 utiliza mínimo, e para
        acelerometro utiliza desvio padrão como proxy de movimento.

        Args:
            df: DataFrame de entrada, indexado por timestamp.

        Returns:
            DataFrame reamostrado em épocas de 30 segundos.
        """
        df = df.copy()
        if df.index.name != "timestamp":
            if "timestamp" in df.columns:
                df.set_index("timestamp", inplace=True)
            else:
                raise ValueError("DataFrame não possui coluna/index 'timestamp'.")

        df.sort_index(inplace=True)
        resampler = df.resample(f"{self.target_epoch_seconds}S")

        aggregations = {}
        for col in df.columns:
            lower = col.lower()
            if lower in ("spo2", "spo2_"):
                aggregations[col] = "min"
            elif "accelerometer" in lower:
                aggregations[col] = "std"
            else:
                aggregations[col] = "mean"

        df_resampled = resampler.agg(aggregations)
        df_resampled = df_resampled.dropna(how="all")
        return df_resampled

    def normalize_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aplica Z-Score Scaling nas colunas de sinais.

        Armazena média e desvio padrão em self.statistics_.

        Args:
            df: DataFrame de entrada.

        Returns:
            DataFrame normalizado.
        """
        df = df.copy()
        self.statistics_ = {}
        for col in self.signal_columns:
            if col not in df.columns:
                continue
            mean = df[col].mean()
            std = df[col].std()
            self.statistics_[col] = {"mean": mean, "std": std}
            if std > 0:
                df[col] = (df[col] - mean) / std
            else:
                df[col] = df[col] - mean
        return df

    def add_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features de engenharia ao DataFrame.

        Args:
            df: DataFrame de entrada (após resample).

        Returns:
            DataFrame com features adicionadas.
        """
        df = df.copy()
        df = self.calculate_hrv(df)
        df = self.calculate_desaturation_index(df)
        df = self.calculate_movement_entropy(df)
        df = self.calculate_circadian_features(df)

        self.feature_names = list(df.columns)
        return df

    def save_processed_data(self, df: pd.DataFrame, filepath: str) -> str:
        """Salva os dados processados em arquivo CSV.

        Args:
            df: DataFrame processado.
            filepath: Caminho do arquivo de saída.

        Returns:
            Caminho absoluto do arquivo salvo.
        """
        directory = os.path.dirname(os.path.abspath(filepath))
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        df.to_csv(filepath)
        return os.path.abspath(filepath)

    def get_feature_names(self) -> List[str]:
        """Retorna os nomes das features geradas pelo pipeline.

        Returns:
            Lista de nomes de features.
        """
        return self.feature_names

    # ------------------------------------------------------------------
    # Engenharia de Features
    # ------------------------------------------------------------------
    def calculate_hrv(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcula variabilidade da frequência cardíaca (RMSSD).

        Identifica coluna de HR e adiciona feature 'hrv_rmssd'.

        Args:
            df: DataFrame de entrada.

        Returns:
            DataFrame com coluna 'hrv_rmssd'.
        """
        df = df.copy()
        hr_col = self._find_column(df, ["hr", "heart_rate"])
        if hr_col is None:
            df["hrv_rmssd"] = np.nan
            return df

        hr = pd.to_numeric(df[hr_col], errors="coerce")
        # Intervalos RR aproximados em ms a partir de HR (bpm)
        rr_ms = 60000.0 / hr
        rr_diff = rr_ms.diff().abs()
        rmssd = np.sqrt(np.mean(rr_diff.dropna() ** 2)) if rr_diff.notna().any() else np.nan
        df["hrv_rmssd"] = rmssd
        return df

    def calculate_desaturation_index(self, df: pd.DataFrame, threshold: float = 4.0) -> pd.DataFrame:
        """Calcula índice de dessaturação de oxigênio (ODI).

        Número de quedas de SpO2 >= threshold por hora.

        Args:
            df: DataFrame de entrada em épocas de 30 s.
            threshold: Queda mínima de SpO2 para considerar dessaturação (%).

        Returns:
            DataFrame com coluna 'desaturation_index'.
        """
        df = df.copy()
        spo2_col = self._find_column(df, ["spo2", "spo2_"])
        if spo2_col is None:
            df["desaturation_index"] = np.nan
            return df

        spo2 = pd.to_numeric(df[spo2_col], errors="coerce")
        drops = spo2.diff().abs() >= threshold
        # Cada época = 30 s; 120 épocas por hora
        df["desaturation_index"] = drops.sum() * 2.0
        return df

    def calculate_movement_entropy(self, df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
        """Calcula entropia de Shannon do movimento (acelerômetro).

        Args:
            df: DataFrame de entrada.
            bins: Número de bins para histograma.

        Returns:
            DataFrame com coluna 'movement_entropy'.
        """
        df = df.copy()
        acc_cols = [c for c in df.columns if "accelerometer" in c.lower()]
        if not acc_cols:
            df["movement_entropy"] = np.nan
            return df

        acc = df[acc_cols].mean(axis=1).dropna()
        if acc.empty:
            df["movement_entropy"] = np.nan
            return df

        hist, _ = np.histogram(acc, bins=bins, density=True)
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log(hist)) if hist.size else np.nan
        df["movement_entropy"] = entropy
        return df

    def calculate_circadian_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcula features circadianas a partir do timestamp.

        Inclui hora do dia, seno/cosseno da hora e flag noturna.

        Args:
            df: DataFrame indexado por timestamp.

        Returns:
            DataFrame com features circadianas.
        """
        df = df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        hour = df.index.hour + df.index.minute / 60.0
        df["hour_of_day"] = hour
        df["sin_hour"] = np.sin(2 * np.pi * hour / 24.0)
        df["cos_hour"] = np.cos(2 * np.pi * hour / 24.0)
        df["is_night"] = ((hour >= 22) | (hour < 6)).astype(int)
        return df

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------
    def _ensure_timestamp(
        self, df: pd.DataFrame, timestamp_col: str
    ) -> pd.DataFrame:
        """Garante que o DataFrame possui coluna 'timestamp' em DatetimeIndex."""
        df = df.copy()
        if timestamp_col not in df.columns:
            raise ValueError(f"Coluna '{timestamp_col}' não encontrada no DataFrame.")
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
        df = df.dropna(subset=[timestamp_col])
        df.set_index(timestamp_col, inplace=True)
        df.sort_index(inplace=True)
        df.index.name = "timestamp"
        return df

    def _detect_signal_columns(
        self, df: pd.DataFrame, timestamp_col: str
    ) -> List[str]:
        """Detecta colunas numéricas de sinal automaticamente."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        return [c for c in numeric_cols if c != timestamp_col]

    def _find_column(
        self, df: pd.DataFrame, candidates: List[str]
    ) -> Optional[str]:
        """Busca uma coluna do DataFrame por nome normalizado."""
        for col in df.columns:
            if col.lower() in [c.lower() for c in candidates]:
                return col
        return None


# ----------------------------------------------------------------------
# Exemplo de uso (pode ser removido ou comentado em produção)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Cria dados sintéticos de 1 Hz por 5 minutos
    timestamps = pd.date_range("2024-01-01 23:00:00", periods=300, freq="1S")
    np.random.seed(42)
    hr = 60 + np.random.normal(0, 5, size=300)
    spo2 = 98 + np.random.normal(0, 1, size=300)
    acc = np.random.normal(0, 0.5, size=300)

    df_raw = pd.DataFrame(
        {
            "timestamp": timestamps,
            "HR": hr,
            "SpO2": spo2,
            "accelerometer_x": acc,
        }
    )

    pipeline = PreprocessingPipeline(sampling_rate_hz=1.0)
    df_processed = pipeline.fit_transform(df_raw)
    print(df_processed.head())
    print("Features:", pipeline.get_feature_names())