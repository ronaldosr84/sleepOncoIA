import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ============== Configurações ==============
@dataclass
class Config:
    num_patients: int = 50
    hours_per_patient: int = 24
    freq_minutes: int = 5
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    gold_dir: str = "data/gold"
    reports_dir: str = "reports"


# ============== Gerador de Dados Sintéticos ==============
@dataclass
class PatientRecord:
    patient_id: int
    timestamp: datetime
    night_id: int
    spo2: float
    pulse: float
    movement: float
    position: str
    respiratory_rate: float
    snoring: bool
    apnea_event: bool


def generate_synthetic_data(num_patients: int, hours: int, freq_minutes: int) -> pd.DataFrame:
    """Gera dados sintéticos de sono de múltiplos pacientes."""
    records: List[PatientRecord] = []
    start_time = datetime(2024, 1, 1, 20, 0, 0)
    n_points = int(hours * 60 / freq_minutes)

    for patient_id in range(1, num_patients + 1):
        # Introduzir alguns pacientes com problemas de dados para validação
        missing_prob = 0.02 if patient_id % 10 == 0 else 0.0
        outlier_prob = 0.01 if patient_id % 7 == 0 else 0.0

        for i in range(n_points):
            ts = start_time + timedelta(minutes=i * freq_minutes)
            night_id = 1 if ts.hour < 6 else 0

            # Sinais fisiológicos realistas
            spo2 = np.random.normal(96.5, 1.5)
            pulse = np.random.normal(65, 8)
            movement = np.random.exponential(0.3)
            position = np.random.choice(["supine", "lateral", "prone", "sitting"])
            respiratory_rate = np.random.normal(16, 2)
            snoring = np.random.random() < 0.15
            apnea_event = np.random.random() < 0.05

            # Introduzir outliers para validação
            if np.random.random() < outlier_prob:
                spo2 = np.random.choice([50, 150])
                pulse = np.random.choice([20, 200])

            # Introduzir missing para validação
            if np.random.random() < missing_prob:
                spo2 = np.nan
            if np.random.random() < missing_prob:
                pulse = np.nan

            records.append(
                PatientRecord(
                    patient_id=patient_id,
                    timestamp=ts,
                    night_id=night_id,
                    spo2=spo2,
                    pulse=pulse,
                    movement=movement,
                    position=position,
                    respiratory_rate=respiratory_rate,
                    snoring=snoring,
                    apnea_event=apnea_event,
                )
            )

    df = pd.DataFrame([asdict(r) for r in records])
    return df


# ============== Pipeline de Pré-processamento ==============
class PreprocessingPipeline:
    def __init__(self):
        self.stats_before: Dict = {}
        self.stats_after: Dict = {}

    def validate(self, df: pd.DataFrame) -> Dict:
        """Valida integridade dos dados brutos."""
        report = {
            "total_rows": len(df),
            "total_patients": df["patient_id"].nunique(),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_total": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "outliers_spo2": int(((df["spo2"] < 70) | (df["spo2"] > 100)).sum()),
            "outliers_pulse": int(((df["pulse"] < 40) | (df["pulse"] > 120)).sum()),
        }
        return report

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aplica etapas de limpeza."""
        df_clean = df.copy()

        # Remover duplicatas
        df_clean = df_clean.drop_duplicates()

        # Tratar missing com forward fill por paciente, depois backward fill
        df_clean = df_clean.sort_values(["patient_id", "timestamp"])
        df_clean[["spo2", "pulse", "respiratory_rate"]] = (
            df_clean.groupby("patient_id")[["spo2", "pulse", "respiratory_rate"]]
            .ffill()
            .bfill()
        )
        df_clean["position"] = df_clean["position"].fillna("unknown")
        df_clean["movement"] = df_clean["movement"].fillna(0)
        df_clean["snoring"] = df_clean["snoring"].fillna(False)
        df_clean["apnea_event"] = df_clean["apnea_event"].fillna(False)

        # Clip de outliers fisiológicos
        df_clean["spo2"] = df_clean["spo2"].clip(70, 100)
        df_clean["pulse"] = df_clean["pulse"].clip(40, 120)
        df_clean["respiratory_rate"] = df_clean["respiratory_rate"].clip(8, 30)
        df_clean["movement"] = df_clean["movement"].clip(0, 5)

        # Criar colunas derivadas
        df_clean["hour"] = df_clean["timestamp"].dt.hour
        df_clean["is_night"] = df_clean["hour"].between(22, 5) | (df_clean["hour"] == 22)
        df_clean["sleep_stage"] = df_clean.apply(infer_sleep_stage, axis=1)

        return df_clean.reset_index(drop=True)

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Executa pipeline completo e coleta estatísticas."""
        self.stats_before = self.compute_descriptive_stats(df)
        df_clean = self.clean(df)
        self.stats_after = self.compute_descriptive_stats(df_clean)
        return df_clean

    @staticmethod
    def compute_descriptive_stats(df: pd.DataFrame) -> Dict:
        """Gera estatísticas descritivas."""
        numeric_cols = ["spo2", "pulse", "movement", "respiratory_rate"]
        stats = {}
        for col in numeric_cols:
            if col in df.columns:
                stats[col] = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "median": float(df[col].median()),
                    "missing": int(df[col].isnull().sum()),
                }
        stats["n_rows"] = len(df)
        stats["n_patients"] = int(df["patient_id"].nunique())
        return stats


def infer_sleep_stage(row: pd.Series) -> str:
    """Inferência simples de estágio do sono baseada em sinais."""
    if row["apnea_event"]:
        return "apnea"
    if row["movement"] > 2.0 or row["position"] == "sitting":
        return "wake"
    if row["pulse"] < 60 and row["movement"] < 0.5:
        return "deep"
    if row["snoring"]:
        return "light"
    return "light"


# ============== Agregação Gold ==============
def build_gold_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega dados por paciente/noite."""
    df["night_label"] = df["timestamp"].apply(
        lambda x: "night_1" if x.hour < 6 else "night_2"
    )

    agg = (
        df.groupby(["patient_id", "night_label"])
        .agg(
            spo2_mean=("spo2", "mean"),
            spo2_min=("spo2", "min"),
            pulse_mean=("pulse", "mean"),
            pulse_max=("pulse", "max"),
            movement_sum=("movement", "sum"),
            respiratory_rate_mean=("respiratory_rate", "mean"),
            snoring_count=("snoring", "sum"),
            apnea_count=("apnea_event", "sum"),
            total_records=("timestamp", "count"),
            sleep_deep_pct=("sleep_stage", lambda x: (x == "deep").mean() * 100),
            sleep_wake_pct=("sleep_stage", lambda x: (x == "wake").mean() * 100),
        )
        .reset_index()
    )

    agg["apnea_index"] = agg["apnea_count"] / (agg["total_records"] / 60) * 60
    return agg


# ============== Relatório de Qualidade ==============
def build_quality_report(
    raw_df: pd.DataFrame,
    processed_df: pd.DataFrame,
    validation_raw: Dict,
    pipeline: PreprocessingPipeline,
    timings: Dict,
) -> Dict:
    """Constrói relatório de qualidade final."""
    raw_stats = pipeline.stats_before
    processed_stats = pipeline.stats_after

    report = {
        "report_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "generated_at": datetime.now().isoformat(),
        "total_execution_seconds": timings.get("total", 0),
        "steps": {
            "generate_data": timings.get("generate", 0),
            "validate_raw": timings.get("validate", 0),
            "preprocess": timings.get("preprocess", 0),
            "build_gold": timings.get("gold", 0),
            "save_outputs": timings.get("save", 0),
            "build_report": timings.get("report", 0),
        },
        "raw_data": {
            "n_rows": len(raw_df),
            "n_patients": int(raw_df["patient_id"].nunique()),
            "validation": validation_raw,
            "descriptive_stats": raw_stats,
        },
        "processed_data": {
            "n_rows": len(processed_df),
            "n_patients": int(processed_df["patient_id"].nunique()),
            "descriptive_stats": processed_stats,
        },
        "data_quality": {
            "missing_values_removed": int(validation_raw["missing_total"]),
            "duplicate_rows_removed": int(validation_raw["duplicate_rows"]),
            "outliers_spo2_detected": int(validation_raw["outliers_spo2"]),
            "outliers_pulse_detected": int(validation_raw["outliers_pulse"]),
            "rows_changed": len(raw_df) - len(processed_df),
            "spo2_mean_delta": round(
                processed_stats["spo2"]["mean"] - raw_stats["spo2"]["mean"], 4
            ),
            "pulse_mean_delta": round(
                processed_stats["pulse"]["mean"] - raw_stats["pulse"]["mean"], 4
            ),
        },
    }
    return report


# ============== Utilitários ==============
def ensure_dirs(config: Config) -> None:
    """Cria diretórios de saída."""
    for d in [config.raw_dir, config.processed_dir, config.gold_dir, config.reports_dir]:
        Path(d).mkdir(parents=True, exist_ok=True)
        logger.info(f"Diretório garantido: {d}")


def save_data(raw_df: pd.DataFrame, processed_df: pd.DataFrame, gold_df: pd.DataFrame, config: Config) -> None:
    """Salva os dados nas diferentes camadas."""
    raw_path = Path(config.raw_dir) / "sleep_data_raw.parquet"
    processed_path = Path(config.processed_dir) / "sleep_data_processed.csv"
    gold_path = Path(config.gold_dir) / "sleep_data_gold.csv"

    raw_df.to_parquet(raw_path, index=False)
    logger.info(f"Raw salvo: {raw_path} ({len(raw_df)} registros)")

    processed_df.to_csv(processed_path, index=False)
    logger.info(f"Processed salvo: {processed_path} ({len(processed_df)} registros)")

    gold_df.to_csv(gold_path, index=False)
    logger.info(f"Gold salvo: {gold_path} ({len(gold_df)} registros)")


def save_report(report: Dict, config: Config) -> None:
    """Salva relatório de qualidade em JSON."""
    report_path = Path(config.reports_dir) / f"quality_report_{report['report_id']}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Relatório salvo: {report_path}")


# ============== Execução Principal ==============
def main() -> None:
    total_start = time.time()
    timings: Dict[str, float] = {}
    config = Config()

    logger.info("Iniciando pipeline de integração - Week 1")
    ensure_dirs(config)

    # 1. Gerar dados sintéticos
    step_start = time.time()
    logger.info(f"Gerando dados sintéticos para {config.num_patients} pacientes...")
    raw_df = generate_synthetic_data(
        num_patients=config.num_patients,
        hours=config.hours_per_patient,
        freq_minutes=config.freq_minutes,
    )
    timings["generate"] = round(time.time() - step_start, 3)
    logger.info(f"Dados gerados: {len(raw_df)} registros em {timings['generate']}s")

    # 2. Validar dados brutos
    step_start = time.time()
    pipeline = PreprocessingPipeline()
    validation_raw = pipeline.validate(raw_df)
    timings["validate"] = round(time.time() - step_start, 3)
    logger.info(f"Validação raw concluída em {timings['validate']}s")
    if validation_raw["missing_total"] > 0:
        logger.warning(f"Missing values encontrados: {validation_raw['missing_total']}")
    if validation_raw["duplicate_rows"] > 0:
        logger.warning(f"Duplicatas encontradas: {validation_raw['duplicate_rows']}")
    if validation_raw["outliers_spo2"] > 0 or validation_raw["outliers_pulse"] > 0:
        logger.warning(
            f"Outliers detectados - SpO2: {validation_raw['outliers_spo2']}, "
            f"Pulse: {validation_raw['outliers_pulse']}"
        )

    # 3. Pré-processamento
    step_start = time.time()
    logger.info("Aplicando pipeline de pré-processamento...")
    processed_df = pipeline.run(raw_df)
    timings["preprocess"] = round(time.time() - step_start, 3)
    logger.info(
        f"Pré-processamento concluído em {timings['preprocess']}s "
        f"({len(processed_df)} registros finais)"
    )

    # 4. Agregação Gold
    step_start = time.time()
    logger.info("Construindo camada gold...")
    gold_df = build_gold_dataset(processed_df)
    timings["gold"] = round(time.time() - step_start, 3)
    logger.info(f"Camada gold construída em {timings['gold']}s ({len(gold_df)} agregações)")

    # 5. Salvar dados
    step_start = time.time()
    save_data(raw_df, processed_df, gold_df, config)
    timings["save"] = round(time.time() - step_start, 3)

    # 6. Gerar relatório
    step_start = time.time()
    report = build_quality_report(
        raw_df=raw_df,
        processed_df=processed_df,
        validation_raw=validation_raw,
        pipeline=pipeline,
        timings=timings,
    )
    save_report(report, config)
    timings["report"] = round(time.time() - step_start, 3)

    timings["total"] = round(time.time() - total_start, 3)
    report["total_execution_seconds"] = timings["total"]

    # Regravar relatório com tempo total
    save_report(report, config)

    # 7. Resumo final
    logger.info("=" * 60)
    logger.info("RELATÓRIO FINAL - Week 1 Integration")
    logger.info("=" * 60)
    logger.info(f"Tempo total: {timings['total']}s")
    logger.info(f"  - Geração: {timings['generate']}s")
    logger.info(f"  - Validação: {timings['validate']}s")
    logger.info(f"  - Pré-processamento: {timings['preprocess']}s")
    logger.info(f"  - Gold: {timings['gold']}s")
    logger.info(f"  - Salvamento: {timings['save']}s")
    logger.info(f"  - Relatório: {timings['report']}s")
    logger.info(f"Registros brutos: {len(raw_df)}")
    logger.info(f"Registros processados: {len(processed_df)}")
    logger.info(f"Agregações gold: {len(gold_df)}")
    logger.info(f"Missing values removidos: {report['data_quality']['missing_values_removed']}")
    logger.info(f"Duplicatas removidas: {report['data_quality']['duplicate_rows_removed']}")
    logger.info(f"Outliers SpO2: {report['data_quality']['outliers_spo2_detected']}")
    logger.info(f"Outliers Pulse: {report['data_quality']['outliers_pulse_detected']}")
    logger.info(f"Delta SpO2 mean: {report['data_quality']['spo2_mean_delta']}")
    logger.info(f"Delta Pulse mean: {report['data_quality']['pulse_mean_delta']}")
    logger.info("=" * 60)
    logger.info("Execução finalizada com sucesso!")


if __name__ == "__main__":
    main()