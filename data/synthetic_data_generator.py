"""
synthetic_data_generator.py

Módulo de geração de dados sintéticos para o SleepOncAI MVP.
Produz dados de sinais vitais e estágios de sono para pacientes oncológicos,
com anomalias clínicas realistas e relatório de qualidade.
"""

from __future__ import annotations

import os
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class GeneratorConfig:
    """Configuração padrão do gerador sintético."""

    n_patients: int = 50
    days_per_patient: int = 7
    vital_sampling_hz: int = 1  # 1 amostra por segundo
    sleep_stage_interval_seconds: int = 30
    seed: Optional[int] = 42

    # Limites fisiológicos
    hr_min: float = 40.0
    hr_max: float = 120.0
    spo2_min: float = 85.0
    spo2_max: float = 100.0

    # Anomalias
    anomaly_probabilities: Dict[str, float] = None

    def __post_init__(self):
        if self.anomaly_probabilities is None:
            self.anomaly_probabilities = {
                "insomnia": 0.25,
                "apnea": 0.20,
                "tachycardia": 0.15,
                "fragmentation": 0.20,
            }


class SyntheticPatientGenerator:
    """
    Gerador de dados sintéticos para pacientes oncológicos no SleepOncAI MVP.

    Gera dados de 50 pacientes, com 7 dias de monitoramento por paciente,
    sinais vitais a 1Hz e estágios de sono a cada 30 segundos. Anomalias
    oncológicas (insônia, apneia, taquicardia noturna e fragmentação) são
    injetadas de forma realista nos sinais.

    Attributes
    ----------
    config : GeneratorConfig
        Configuração do gerador.
    data : pd.DataFrame
        DataFrame consolidado com todos os dados gerados.
    quality_report : Dict
        Relatório de qualidade dos dados sintéticos.
    """

    SLEEP_STAGES: List[str] = ["Wake", "N1", "N2", "N3", "REM"]

    def __init__(self, config: Optional[GeneratorConfig] = None):
        """
        Inicializa o gerador com configuração opcional.

        Parameters
        ----------
        config : GeneratorConfig, optional
            Configuração customizada. Se None, usa valores padrão.
        """
        self.config = config or GeneratorConfig()
        self.data: pd.DataFrame = pd.DataFrame()
        self.quality_report: Dict = {}

        if self.config.seed is not None:
            random.seed(self.config.seed)
            np.random.seed(self.config.seed)

    # ------------------------------------------------------------------
    # Métodos públicos principais
    # ------------------------------------------------------------------
    def generate_patient_data(
        self, patient_id: int, days: int = 7
    ) -> pd.DataFrame:
        """
        Gera dados sintéticos para um único paciente.

        Parameters
        ----------
        patient_id : int
            Identificador do paciente.
        days : int, default 7
            Número de dias de monitoramento.

        Returns
        -------
        pd.DataFrame
            DataFrame com colunas:
            patient_id, timestamp, hr, spo2, acc_x, acc_y, acc_z,
            sleep_stage (interpolação para cada segundo).
        """
        start_time = datetime(2024, 1, 1, 0, 0, 0) + timedelta(days=patient_id)
        total_seconds = days * 24 * 60 * 60
        n_samples = total_seconds * self.config.vital_sampling_hz

        # Anomalias do paciente
        anomalies = self._assign_anomalies()

        timestamps = pd.date_range(
            start=start_time, periods=n_samples, freq="1S"
        )
        hours = np.array([t.hour + t.minute / 60.0 for t in timestamps])

        # Ritmo circadiano básico para HR e SpO2
        circadian = 0.5 * (1 + np.sin(2 * np.pi * (hours - 2) / 24))

        hr = self._generate_hr(n_samples, hours, circadian, anomalies)
        spo2 = self._generate_spo2(n_samples, circadian, anomalies)
        acc = self._generate_accelerometry(n_samples, anomalies)
        sleep_stages = self._generate_sleep_stages(
            start_time, total_seconds, anomalies
        )

        df = pd.DataFrame(
            {
                "patient_id": patient_id,
                "timestamp": timestamps,
                "hr": np.round(hr, 1),
                "spo2": np.round(spo2, 1),
                "acc_x": np.round(acc[:, 0], 4),
                "acc_y": np.round(acc[:, 1], 4),
                "acc_z": np.round(acc[:, 2], 4),
                "sleep_stage": sleep_stages,
            }
        )

        return df

    def generate_cohort(self, n_patients: int = 50) -> pd.DataFrame:
        """
        Gera dados para uma coorte de pacientes.

        Parameters
        ----------
        n_patients : int, default 50
            Número de pacientes.

        Returns
        -------
        pd.DataFrame
            DataFrame consolidado com todos os pacientes.
        """
        frames: List[pd.DataFrame] = []
        for pid in range(1, n_patients + 1):
            df = self.generate_patient_data(pid, days=self.config.days_per_patient)
            frames.append(df)

        self.data = pd.concat(frames, ignore_index=True)
        self.data.sort_values(["patient_id", "timestamp"], inplace=True)
        self.data.reset_index(drop=True, inplace=True)

        return self.data

    def save_to_parquet(self, filepath: str) -> None:
        """
        Salva os dados gerados em formato Parquet.

        Parameters
        ----------
        filepath : str
            Caminho do arquivo de saída (.parquet).
        """
        if self.data.empty:
            raise ValueError("Nenhum dado gerado. Execute generate_cohort() primeiro.")
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.data.to_parquet(filepath, index=False)

    def save_to_csv(self, filepath: str) -> None:
        """
        Salva os dados gerados em formato CSV.

        Parameters
        ----------
        filepath : str
            Caminho do arquivo de saída (.csv).
        """
        if self.data.empty:
            raise ValueError("Nenhum dado gerado. Execute generate_cohort() primeiro.")
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.data.to_csv(filepath, index=False)

    def validate(self) -> Dict:
        """
        Valida ranges de valores, continuidade de timestamps e gera relatório.

        Returns
        -------
        Dict
            Relatório de qualidade dos dados.
        """
        if self.data.empty:
            self.generate_cohort(self.config.n_patients)

        report: Dict = {
            "n_patients": int(self.data["patient_id"].nunique()),
            "n_records": len(self.data),
            "date_generated": datetime.now().isoformat(),
            "checks": {},
        }

        # Range checks
        report["checks"]["hr_range"] = self._check_range(
            self.data["hr"], self.config.hr_min, self.config.hr_max
        )
        report["checks"]["spo2_range"] = self._check_range(
            self.data["spo2"], self.config.spo2_min, self.config.spo2_max
        )
        report["checks"]["timestamp_continuity"] = self._check_timestamp_continuity()
        report["checks"]["stage_distribution"] = self._check_sleep_stage_distribution()

        report["overall_pass"] = all(
            check["passed"] for check in report["checks"].values()
        )

        self.quality_report = report
        return report

    def print_quality_report(self) -> None:
        """Imprime o relatório de qualidade formatado."""
        if not self.quality_report:
            self.validate()

        print("=" * 60)
        print("RELATÓRIO DE QUALIDADE - SleepOncAI Synthetic Data")
        print("=" * 60)
        print(f"Pacientes: {self.quality_report['n_patients']}")
        print(f"Registros: {self.quality_report['n_records']}")
        print(f"Geração: {self.quality_report['date_generated']}")
        print(f"Status geral: {'PASS' if self.quality_report['overall_pass'] else 'FAIL'}")
        print("-" * 60)
        for check_name, result in self.quality_report["checks"].items():
            status = "PASS" if result["passed"] else "FAIL"
            print(f"{check_name}: {status}")
            for key, value in result.items():
                if key != "passed":
                    print(f"  - {key}: {value}")
        print("=" * 60)

    # ------------------------------------------------------------------
    # Geração de sinais
    # ------------------------------------------------------------------
    def _assign_anomalies(self) -> Dict[str, bool]:
        """Define aleatoriamente quais anomalias o paciente apresenta."""
        return {
            name: random.random() < prob
            for name, prob in self.config.anomaly_probabilities.items()
        }

    def _generate_hr(
        self,
        n_samples: int,
        hours: np.ndarray,
        circadian: np.ndarray,
        anomalies: Dict[str, bool],
    ) -> np.ndarray:
        """Gera série de frequência cardíaca."""
        baseline = 60 + 8 * circadian
        noise = np.random.normal(0, 3, n_samples)
        hr = baseline + noise

        if anomalies["tachycardia"]:
            # Aumento noturno de HR durante sono
            mask = (hours >= 0) & (hours <= 6)
            hr[mask] += np.random.uniform(15, 35, size=mask.sum())

        if anomalies["apnea"]:
            # Despertares simpáticos aumentam HR
            mask = np.random.rand(n_samples) < 0.02
            hr[mask] += np.random.uniform(10, 30, size=mask.sum())

        hr = np.clip(hr, self.config.hr_min, self.config.hr_max)
        return hr

    def _generate_spo2(
        self,
        n_samples: int,
        circadian: np.ndarray,
        anomalies: Dict[str, bool],
    ) -> np.ndarray:
        """Gera série de saturação de oxigênio."""
        baseline = 97 - 1.5 * (1 - circadian)
        noise = np.random.normal(0, 0.5, n_samples)
        spo2 = baseline + noise

        if anomalies["apnea"]:
            # Episódios de dessaturação
            desat_indices = np.random.choice(n_samples, size=n_samples // 400, replace=False)
            for idx in desat_indices:
                length = random.randint(10, 60)
                end = min(idx + length, n_samples)
                spo2[idx:end] -= np.random.uniform(5, 12, size=end - idx)

        spo2 = np.clip(spo2, self.config.spo2_min, self.config.spo2_max)
        return spo2

    def _generate_accelerometry(
        self, n_samples: int, anomalies: Dict[str, bool]
    ) -> np.ndarray:
        """Gera sinais de acelerometria em 3 eixos."""
        # Baseline próximo de repouso com leve tremor
        acc = np.random.normal(0, 0.05, size=(n_samples, 3))
        acc[:, 2] += 1.0  # gravidade no eixo Z

        # Movimentos aleatórios durante vigília/fragmentação
        movement_rate = 0.03 if anomalies["fragmentation"] else 0.01
        movement_mask = np.random.rand(n_samples) < movement_rate
        acc[movement_mask] += np.random.normal(
            0, 0.5, size=(movement_mask.sum(), 3)
        )

        return acc

    def _generate_sleep_stages(
        self,
        start_time: datetime,
        total_seconds: int,
        anomalies: Dict[str, bool],
    ) -> List[str]:
        """
        Gera estágios de sono a cada 30s e interpola para 1Hz.

        Returns
        -------
        List[str]
            Lista de estágios de sono com um valor por segundo.
        """
        n_epochs = math.ceil(total_seconds / self.config.sleep_stage_interval_seconds)
        stages: List[str] = []

        for epoch in range(n_epochs):
            hour = ((start_time.hour + (epoch * 30) // 3600) % 24)
            # Período de sono típico: 22h às 06h
            if 22 <= hour or hour < 6:
                if anomalies["insomnia"]:
                    stage_weights = [0.40, 0.25, 0.25, 0.05, 0.05]
                else:
                    stage_weights = [0.10, 0.10, 0.45, 0.20, 0.15]
            else:
                stage_weights = [0.90, 0.03, 0.04, 0.02, 0.01]

            stages.append(random.choices(self.SLEEP_STAGES, weights=stage_weights, k=1)[0])

        # Expande cada estágio de 30s para 30 amostras de 1s
        expanded: List[str] = []
        for stage in stages:
            expanded.extend([stage] * self.config.sleep_stage_interval_seconds)

        return expanded[:total_seconds]

    # ------------------------------------------------------------------
    # Validação
    # ------------------------------------------------------------------
    @staticmethod
    def _check_range(series: pd.Series, min_val: float, max_val: float) -> Dict:
        """Verifica se todos os valores estão dentro do range esperado."""
        out_of_range = ((series < min_val) | (series > max_val)).sum()
        passed = out_of_range == 0
        return {
            "passed": bool(passed),
            "out_of_range": int(out_of_range),
            "min": float(series.min()),
            "max": float(series.max()),
        }

    def _check_timestamp_continuity(self) -> Dict:
        """Verifica se os timestamps são contínuos por paciente."""
        gaps = 0
        for _, group in self.data.groupby("patient_id"):
            diffs = group["timestamp"].diff().dropna()
            expected_diff = pd.Timedelta(seconds=1)
            gaps += (diffs != expected_diff).sum()

        return {
            "passed": gaps == 0,
            "gaps": int(gaps),
        }

    def _check_sleep_stage_distribution(self) -> Dict:
        """Verifica distribuição dos estágios de sono."""
        dist = self.data["sleep_stage"].value_counts(normalize=True).to_dict()
        dist = {k: round(v, 4) for k, v in dist.items()}
        total_stages = set(self.SLEEP_STAGES)
        present_stages = set(dist.keys())
        passed = total_stages.issubset(present_stages)
        return {
            "passed": passed,
            "distribution": dist,
            "missing_stages": list(total_stages - present_stages),
        }


# ----------------------------------------------------------------------
# Ponto de entrada para execução standalone
# ----------------------------------------------------------------------
def main() -> None:
    """Executa a geração e validação de dados sintéticos do SleepOncAI."""
    config = GeneratorConfig(
        n_patients=50,
        days_per_patient=7,
        seed=42,
    )
    generator = SyntheticPatientGenerator(config=config)

    print("Gerando coorte de pacientes...")
    generator.generate_cohort(n_patients=config.n_patients)
    print(f"Dados gerados: {len(generator.data)} registros")

    print("\nValidando dados...")
    generator.validate()
    generator.print_quality_report()

    # Salvar amostras
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)
    generator.save_to_parquet(output_dir / "synthetic_patients.parquet")
    generator.save_to_csv(output_dir / "synthetic_patients.csv")
    print(f"\nArquivos salvos em: {output_dir.resolve()}")


if __name__ == "__main__":
    main()