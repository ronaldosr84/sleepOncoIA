"""
xgboost_model.py
SleepOncAI MVP - Sleep Quality Regressor using XGBoost.

Este módulo fornece a classe `SleepQualityRegressor` para treinar, avaliar e
persistir um modelo XGBoost de regressão que prediz um score de qualidade do
sono (0-100) a partir de features do sono.

Requisitos:
    pip install xgboost scikit-learn numpy pandas matplotlib joblib
"""

import json
import os
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

# Tentativa de importar matplotlib para visualização.
try:
    import matplotlib.pyplot as plt

    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    _MATPLOTLIB_AVAILABLE = False

# Silencia avisos desnecessários durante o treinamento XGBoost.
warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class RegressorConfig:
    """Configuração padrão do regressor XGBoost."""

    n_estimators: int = 300
    max_depth: int = 5
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    objective: str = "reg:squarederror"
    eval_metric: str = "rmse"
    random_state: int = 42
    early_stopping_rounds: int = 20
    test_size: float = 0.2
    n_splits: int = 5
    n_jobs: int = -1
    feature_names: Optional[List[str]] = None


@dataclass
class MetricsReport:
    """Relatório de métricas do modelo."""

    mae: float
    rmse: float
    r2: float
    residuals_mean: float
    residuals_std: float
    cv_rmse_mean: float
    cv_rmse_std: float


class SleepQualityRegressor(BaseEstimator, RegressorMixin):
    """
    Regressor XGBoost para prever score de qualidade do sono (0-100).

    Features esperadas (exemplo): HRV, índice de dessaturação, eficiência do
    sono, fragmentação, latência, duração total, percentual de sono REM, etc.

    Parameters
    ----------
    config : RegressorConfig, optional
        Configuração do regressor. Se None, utiliza a configuração padrão.
    """

    def __init__(self, config: Optional[RegressorConfig] = None) -> None:
        self.config = config or RegressorConfig()
        self.model: Optional[xgb.XGBRegressor] = None
        self.metrics: Optional[MetricsReport] = None
        self.feature_importances_: Optional[pd.Series] = None
        self.X_train_: Optional[pd.DataFrame] = None
        self.y_train_: Optional[pd.Series] = None
        self.X_test_: Optional[pd.DataFrame] = None
        self.y_test_: Optional[pd.Series] = None
        self._residuals: Optional[np.ndarray] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------
    def _validate_target(self, y: Any) -> pd.Series:
        """Valida se o target está dentro do intervalo 0-100."""
        y = pd.Series(y).reset_index(drop=True)
        if y.min() < 0 or y.max() > 100:
            raise ValueError("Target (score de qualidade do sono) deve estar entre 0 e 100.")
        return y

    def _prepare_features(self, X: Any) -> pd.DataFrame:
        """Converte a entrada para DataFrame e aplica nomes de features."""
        X = pd.DataFrame(X)
        if self.config.feature_names is not None:
            if len(self.config.feature_names) != X.shape[1]:
                raise ValueError(
                    "O número de feature_names não corresponde ao número de colunas de X."
                )
            X.columns = self.config.feature_names
        return X

    def _build_model(self) -> xgb.XGBRegressor:
        """Instancia um XGBRegressor com a configuração atual."""
        return xgb.XGBRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            objective=self.config.objective,
            eval_metric=self.config.eval_metric,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
            reg_alpha=0.1,
            reg_lambda=1.0,
        )

    def _clip_predictions(self, y_pred: np.ndarray) -> np.ndarray:
        """Garante que predições estejam no intervalo 0-100."""
        return np.clip(y_pred, 0.0, 100.0)

    # ------------------------------------------------------------------
    # API pública - treinamento e predição
    # ------------------------------------------------------------------
    def fit(self, X: Any, y: Any, validation_split: bool = True) -> "SleepQualityRegressor":
        """
        Treina o modelo XGBoost.

        Parameters
        ----------
        X : array-like ou pd.DataFrame
            Features de entrada.
        y : array-like ou pd.Series
            Target contínuo (score 0-100).
        validation_split : bool, default=True
            Se True, separa uma fração de validação para early stopping.

        Returns
        -------
        SleepQualityRegressor
            A instância treinada.
        """
        X = self._prepare_features(X)
        y = self._validate_target(y)

        self.config.feature_names = list(X.columns)
        self.model = self._build_model()

        fit_params: Dict[str, Any] = {"verbose": False}

        if validation_split:
            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
            )
            self.X_train_, self.y_train_ = X_train, y_train
            self.X_test_, self.y_test_ = X_val, y_val
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["early_stopping_rounds"] = self.config.early_stopping_rounds
        else:
            self.X_train_, self.y_train_ = X, y
            self.X_test_, self.y_test_ = None, None

        self.model.fit(self.X_train_, self.y_train_, **fit_params)
        self._is_fitted = True
        self._compute_metrics()

        return self

    def predict(self, X: Any) -> np.ndarray:
        """
        Realiza predições com o modelo treinado.

        Parameters
        ----------
        X : array-like ou pd.DataFrame
            Features de entrada.

        Returns
        -------
        np.ndarray
            Predições no intervalo [0, 100].
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError("O modelo ainda não foi treinado. Execute fit() primeiro.")

        X = self._prepare_features(X)
        y_pred = self.model.predict(X)
        return self._clip_predictions(y_pred)

    # ------------------------------------------------------------------
    # Validação cruzada
    # ------------------------------------------------------------------
    def cross_validate(
        self, X: Any, y: Any, n_splits: Optional[int] = None, return_raw: bool = False
    ) -> Dict[str, Any]:
        """
        Executa validação cruzada K-Fold e retorna métricas.

        Parameters
        ----------
        X : array-like ou pd.DataFrame
            Features.
        y : array-like ou pd.Series
            Target.
        n_splits : int, optional
            Número de folds. Se None, usa self.config.n_splits.
        return_raw : bool, default=False
            Se True, retorna também os scores brutos de cada fold.

        Returns
        -------
        dict
            Dicionário com MAE, RMSE, R² e estatísticas por fold.
        """
        X = self._prepare_features(X)
        y = self._validate_target(y)

        n_splits = n_splits or self.config.n_splits
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=self.config.random_state)

        mae_scores, rmse_scores, r2_scores = [], [], []

        for train_idx, val_idx in kfold.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = self._build_model()
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=20, verbose=False)
            y_pred = self._clip_predictions(model.predict(X_val))

            mae_scores.append(mean_absolute_error(y_val, y_pred))
            rmse_scores.append(np.sqrt(mean_squared_error(y_val, y_pred)))
            r2_scores.append(r2_score(y_val, y_pred))

        report = {
            "n_splits": n_splits,
            "mae_mean": float(np.mean(mae_scores)),
            "mae_std": float(np.std(mae_scores)),
            "rmse_mean": float(np.mean(rmse_scores)),
            "rmse_std": float(np.std(rmse_scores)),
            "r2_mean": float(np.mean(r2_scores)),
            "r2_std": float(np.std(r2_scores)),
        }
        if return_raw:
            report["mae_folds"] = [float(v) for v in mae_scores]
            report["rmse_folds"] = [float(v) for v in rmse_scores]
            report["r2_folds"] = [float(v) for v in r2_scores]

        return report

    # ------------------------------------------------------------------
    # Avaliação e análise de resíduos
    # ------------------------------------------------------------------
    def _compute_metrics(self) -> None:
        """Calcula métricas e resíduos no conjunto de teste/validação."""
        if self.X_test_ is None or self.y_test_ is None:
            # Sem split de validação: calcula no conjunto de treino.
            X_eval, y_eval = self.X_train_, self.y_train_
        else:
            X_eval, y_eval = self.X_test_, self.y_test_

        y_pred = self.predict(X_eval)

        mae = mean_absolute_error(y_eval, y_pred)
        rmse = np.sqrt(mean_squared_error(y_eval, y_pred))
        r2 = r2_score(y_eval, y_pred)

        residuals = y_eval.to_numpy() - y_pred
        self._residuals = residuals

        cv_scores = self.cross_validate(
            pd.concat([self.X_train_, self.X_test_], ignore_index=True) if self.X_test_ is not None else self.X_train_,
            pd.concat([self.y_train_, self.y_test_], ignore_index=True) if self.y_test_ is not None else self.y_train_,
            n_splits=self.config.n_splits,
        )

        self.metrics = MetricsReport(
            mae=float(mae),
            rmse=float(rmse),
            r2=float(r2),
            residuals_mean=float(np.mean(residuals)),
            residuals_std=float(np.std(residuals)),
            cv_rmse_mean=cv_scores["rmse_mean"],
            cv_rmse_std=cv_scores["rmse_std"],
        )

    def evaluate(self) -> MetricsReport:
        """
        Retorna as métricas do modelo treinado.

        Returns
        -------
        MetricsReport
            Relatório com MAE, RMSE, R² e estatísticas de resíduos.
        """
        if self.metrics is None:
            raise RuntimeError("O modelo ainda não foi treinado. Execute fit() primeiro.")
        return self.metrics

    def residual_analysis(self) -> Dict[str, Any]:
        """
        Executa análise de resíduos do modelo treinado.

        Returns
        -------
        dict
            Estatísticas descritivas e percentis dos resíduos.
        """
        if self._residuals is None:
            raise RuntimeError("Resíduos não disponíveis. Execute fit() primeiro.")

        residuals = self._residuals
        return {
            "mean": float(np.mean(residuals)),
            "std": float(np.std(residuals)),
            "min": float(np.min(residuals)),
            "max": float(np.max(residuals)),
            "median": float(np.median(residuals)),
            "q25": float(np.percentile(residuals, 25)),
            "q75": float(np.percentile(residuals, 75)),
            "within_5_points": float(np.mean(np.abs(residuals) <= 5)),
            "within_10_points": float(np.mean(np.abs(residuals) <= 10)),
        }

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------
    def compute_feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """
        Calcula a importância das features.

        Parameters
        ----------
        importance_type : str, default="gain"
            Tipo de importância: "gain", "weight", "cover", "total_gain",
            "total_cover".

        Returns
        -------
        pd.Series
            Série com importâncias ordenadas (feature -> score).
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError("O modelo ainda não foi treinado. Execute fit() primeiro.")

        importance = self.model.get_booster().get_score(importance_type=importance_type)
        # Garante que todas as features apareçam, mesmo com score 0.
        full = {feat: importance.get(feat, 0.0) for feat in self.config.feature_names}
        self.feature_importances_ = (
            pd.Series(full, name=importance_type).sort_values(ascending=False).astype(float)
        )
        return self.feature_importances_

    def get_feature_ranking(self, top_n: Optional[int] = None) -> pd.DataFrame:
        """
        Retorna ranking de features por importância.

        Parameters
        ----------
        top_n : int, optional
            Número de top features a retornar.

        Returns
        -------
        pd.DataFrame
            DataFrame com colunas 'feature', 'importance' e 'rank'.
        """
        if self.feature_importances_ is None:
            self.compute_feature_importance()

        ranking = self.feature_importances_.reset_index()
        ranking.columns = ["feature", "importance"]
        ranking["rank"] = range(1, len(ranking) + 1)
        if top_n is not None:
            ranking = ranking.head(top_n)
        return ranking

    def plot_feature_importance(
        self,
        output_path: Optional[str] = None,
        top_n: int = 10,
        figsize: Tuple[int, int] = (10, 6),
    ) -> Optional[str]:
        """
        Gera e salva o gráfico de importância das features.

        Parameters
        ----------
        output_path : str, optional
            Caminho para salvar o gráfico. Se None, exibe em ambiente interativo.
        top_n : int, default=10
            Número de features a exibir.
        figsize : tuple, default=(10, 6)
            Tamanho da figura.

        Returns
        -------
        str ou None
            Caminho do arquivo salvo ou None se exibido.
        """
        if not _MATPLOTLIB_AVAILABLE:
            raise RuntimeError("Matplotlib não está instalado. Instale com 'pip install matplotlib'.")

        ranking = self.get_feature_ranking(top_n=top_n).sort_values("importance")

        plt.figure(figsize=figsize)
        plt.barh(ranking["feature"], ranking["importance"], color="steelblue")
        plt.xlabel("Importance")
        plt.title(f"Top {top_n} Feature Importances (XGBoost)")
        plt.tight_layout()

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close()
            return output_path

        plt.show()
        return None

    def plot_residuals(
        self, output_path: Optional[str] = None, figsize: Tuple[int, int] = (12, 5)
    ) -> Optional[str]:
        """
        Gera visualização de análise de resíduos.

        Parameters
        ----------
        output_path : str, optional
            Caminho para salvar o gráfico.
        figsize : tuple, default=(12, 5)
            Tamanho da figura.

        Returns
        -------
        str ou None
            Caminho do arquivo salvo ou None se exibido.
        """
        if not _MATPLOTLIB_AVAILABLE:
            raise RuntimeError("Matplotlib não está instalado. Instale com 'pip install matplotlib'.")
        if self._residuals is None:
            raise RuntimeError("Resíduos não disponíveis. Execute fit() primeiro.")

        if self.X_test_ is None or self.y_test_ is None:
            y_true = self.y_train_.to_numpy()
            y_pred = self.predict(self.X_train_)
        else:
            y_true = self.y_test_.to_numpy()
            y_pred = self.predict(self.X_test_)

        residuals = self._residuals

        fig, ax = plt.subplots(1, 2, figsize=figsize)

        # Residuals vs Predicted
        ax[0].scatter(y_pred, residuals, alpha=0.6, edgecolors="k", color="steelblue")
        ax[0].axhline(y=0, color="red", linestyle="--")
        ax[0].set_xlabel("Predicted Score")
        ax[0].set_ylabel("Residuals")
        ax[0].set_title("Residuals vs Predicted")

        # Distribution of residuals
        ax[1].hist(residuals, bins=30, edgecolor="k", color="steelblue", alpha=0.8)
        ax[1].axvline(x=0, color="red", linestyle="--")
        ax[1].set_xlabel("Residuals")
        ax[1].set_ylabel("Frequency")
        ax[1].set_title("Distribution of Residuals")

        plt.tight_layout()

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close()
            return output_path

        plt.show()
        return None

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------
    def save_model(self, path: str) -> str:
        """
        Salva o modelo treinado no formato JSON.

        Parameters
        ----------
        path : str
            Caminho do arquivo JSON.

        Returns
        -------
        str
            Caminho do arquivo salvo.
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError("O modelo ainda não foi treinado. Execute fit() primeiro.")

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save_model(path)
        return path

    def load_model(self, path: str) -> "SleepQualityRegressor":
        """
        Carrega um modelo XGBoost previamente salvo.

        Parameters
        ----------
        path : str
            Caminho do arquivo JSON.

        Returns
        -------
        SleepQualityRegressor
            A instância com modelo carregado.
        """
        self.model = self._build_model()
        self.model.load_model(path)
        self._is_fitted = True

        # Lê nomes das features, se disponíveis no booster.
        booster = self.model.get_booster()
        fmap = booster.feature_names
        if fmap:
            self.config.feature_names = fmap
        return self

    def save_config(self, path: str) -> str:
        """
        Salva a configuração do regressor em JSON.

        Parameters
        ----------
        path : str
            Caminho do arquivo JSON.

        Returns
        -------
        str
            Caminho do arquivo salvo.
        """
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        config_dict = asdict(self.config)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        return path

    def save_metrics(self, path: str) -> str:
        """
        Salva as métricas do modelo em JSON.

        Parameters
        ----------
        path : str
            Caminho do arquivo JSON.

        Returns
        -------
        str
            Caminho do arquivo salvo.
        """
        if self.metrics is None:
            raise RuntimeError("Métricas não disponíveis. Execute fit() primeiro.")

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        metrics_dict = asdict(self.metrics)
        metrics_dict["residual_analysis"] = self.residual_analysis()

        with open(path, "w", encoding="utf-8") as f:
            json.dump(metrics_dict, f, indent=2, ensure_ascii=False)
        return path

    def save_all(
        self, output_dir: str, model_name: str = "sleep_quality_xgboost"
    ) -> Dict[str, str]:
        """
        Salva modelo, configuração e métricas de uma vez.

        Parameters
        ----------
        output_dir : str
            Diretório de saída.
        model_name : str, default="sleep_quality_xgboost"
            Nome base dos arquivos.

        Returns
        -------
        dict
            Dicionário com caminhos dos arquivos gerados.
        """
        os.makedirs(output_dir, exist_ok=True)
        paths = {
            "model": self.save_model(os.path.join(output_dir, f"{model_name}.json")),
            "config": self.save_config(os.path.join(output_dir, f"{model_name}_config.json")),
            "metrics": self.save_metrics(os.path.join(output_dir, f"{model_name}_metrics.json")),
        }
        try:
            paths["feature_importance_plot"] = self.plot_feature_importance(
                os.path.join(output_dir, f"{model_name}_feature_importance.png")
            )
            paths["residuals_plot"] = self.plot_residuals(
                os.path.join(output_dir, f"{model_name}_residuals.png")
            )
        except RuntimeError:
            # Ignora se matplotlib não estiver disponível.
            pass
        return paths


# ---------------------------------------------------------------------------
# Exemplo de uso / teste rápido
# ---------------------------------------------------------------------------
def generate_dummy_data(n_samples: int = 500, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """Gera dados sintéticos para demonstração do regressor."""
    rng = np.random.RandomState(random_state)

    feature_names = [
        "hrv_rmssd",
        "desaturation_index",
        "sleep_efficiency",
        "fragmentation_index",
        "sleep_latency_min",
        "total_sleep_time_min",
        "rem_percentage",
        "deep_percentage",
        "awakening_count",
        "snoring_index",
    ]

    X = pd.DataFrame(
        {
            "hrv_rmssd": rng.normal(45, 10, n_samples),
            "desaturation_index": rng.exponential(5, n_samples),
            "sleep_efficiency": rng.beta(8, 2, n_samples) * 100,
            "fragmentation_index": rng.gamma(2, 10, n_samples),
            "sleep_latency_min": rng.gamma(2, 10, n_samples),
            "total_sleep_time_min": rng.normal(420, 60, n_samples),
            "rem_percentage": rng.beta(2, 5, n_samples) * 100,
            "deep_percentage": rng.beta(2, 3, n_samples) * 100,
            "awakening_count": rng.poisson(4, n_samples),
            "snoring_index": rng.exponential(10, n_samples),
        }
    )

    # Target sintético: combinação linear das features + ruído.
    weights = np.array([0.6, -1.5, 1.2, -0.8, -0.3, 0.4, 0.5, 0.7, -0.6, -0.4])
    linear = X.to_numpy() @ weights
    noise = rng.normal(0, 3, n_samples)
    y = 50 + linear / 3 + noise
    y = np.clip(y, 0, 100)

    return X, pd.Series(y, name="sleep_quality_score")


if __name__ == "__main__":
    # 1. Dados fictícios para demonstração.
    X, y = generate_dummy_data(n_samples=600)

    print(f"[INFO] Dados gerados: {X.shape[0]} amostras, {X.shape[1]} features")

    # 2. Instancia e configura o regressor.
    config = RegressorConfig(
        feature_names=list(X.columns),
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        n_splits=5,
    )
    regressor = SleepQualityRegressor(config=config)

    # 3. Treina o modelo.
    regressor.fit(X, y, validation_split=True)
    print("[INFO] Modelo treinado com sucesso.")

    # 4. Avaliação.
    metrics = regressor.evaluate()
    print(f"[METRICS] MAE: {metrics.mae:.3f} | RMSE: {metrics.rmse:.3f} | R²: {metrics.r2:.3f}")
    print(f"[METRICS] CV RMSE: {metrics.cv_rmse_mean:.3f} ± {metrics.cv_rmse_std:.3f}")
    print(f"[RESIDUALS] Média: {metrics.residuals_mean:.3f} | Std: {metrics.residuals_std:.3f}")

    # 5. Validação cruzada explícita.
    cv_report = regressor.cross_validate(X, y, return_raw=True)
    print(f"[CV] RMSE por fold: {cv_report['rmse_folds']}")

    # 6. Importância das features.
    importance = regressor.compute_feature_importance(importance_type="gain")
    ranking = regressor.get_feature_ranking(top_n=5)
    print("\n[FEATURE IMPORTANCE] Top 5:")
    print(ranking.to_string(index=False))

    # 7. Persistência.
    output_dir = "models"
    saved_paths = regressor.save_all(output_dir)
    print("\n[SAVE] Arquivos salvos:")
    for key, path in saved_paths.items():
        if path:
            print(f"  - {key}: {path}")

    # 8. Exemplo de predição.
    sample = X.iloc[:5]
    predictions = regressor.predict(sample)
    print(f"\n[PREDICT] 5 primeiras predições: {predictions.round(2)}")