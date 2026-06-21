import numpy as np
import pandas as pd
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class WearableWellbeingXGBoost:
    """
    Modelo XGBoost multimodal para correlacionar sinais de wearables,
    prontuário clínico e bem-estar do paciente.

    Suporta tanto regressão (pontuação contínua de bem-estar) quanto
    classificação (classes discretas de bem-estar).
    """

    def __init__(self, task='regression', random_state=42):
        """
        Inicializa o modelo.

        Args:
            task (str): 'regression' ou 'classification'.
            random_state (int): Semente para reproducibilidade.
        """
        self.task = task.lower()
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = None
        self.feature_names = None
        self.explainer = None
        self.shap_values = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def _engineer_features(self, df):
        """
        Engenharia de features: processa datetime, extraí periodicidade e normaliza.

        Args:
            df (pd.DataFrame): Dados brutos.

        Returns:
            pd.DataFrame: Features processadas.
        """
        df = df.copy()

        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            df['hour'] = df['datetime'].dt.hour
            df['day_of_week'] = df['datetime'].dt.dayofweek
            df['month'] = df['datetime'].dt.month
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            df.drop(columns=['datetime'], inplace=True)

        # Categoriza dose de quimioterapia para capturar efeitos de regime
        if 'chemotherapy_dose' in df.columns:
            df['chemo_dose_log'] = np.log1p(df['chemotherapy_dose'])

        # Features derivadas de wearables
        if 'hr' in df.columns and 'hrv' in df.columns:
            df['hr_hrv_ratio'] = df['hr'] / (df['hrv'] + 1e-6)

        if 'temperature' in df.columns and 'spo2' in df.columns:
            df['temp_spo2_interaction'] = df['temperature'] * df['spo2']

        return df

    def preprocess(self, df, target_col='wellbeing'):
        """
        Pré-processa os dados: separa target, engenharia de features, split e scaling.

        Args:
            df (pd.DataFrame): DataFrame com dados completos.
            target_col (str): Nome da coluna alvo (bem-estar).
        """
        if target_col not in df.columns:
            raise ValueError(f"Coluna alvo '{target_col}' não encontrada no DataFrame.")

        y = df[target_col].copy()
        X = df.drop(columns=[target_col])

        X = self._engineer_features(X)

        # Trata variáveis categóricas
        X = pd.get_dummies(X, drop_first=True)
        self.feature_names = X.columns.tolist()

        # Codifica target para classificação
        if self.task == 'classification':
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )

        self.X_train = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=self.feature_names
        )
        self.X_test = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=self.feature_names
        )
        self.y_train = y_train
        self.y_test = y_test

    def train(self, param_grid=None, cv=3, n_jobs=-1):
        """
        Treina o modelo XGBoost com GridSearchCV para otimização de hiperparâmetros.

        Args:
            param_grid (dict): Grid de parâmetros para busca.
            cv (int): Número de folds para validação cruzada.
            n_jobs (int): Número de jobs paralelos.
        """
        if self.X_train is None:
            raise ValueError("Execute preprocess() antes de train().")

        base_params = {
            'random_state': self.random_state,
            'n_jobs': n_jobs,
            'eval_metric': 'rmse' if self.task == 'regression' else 'mlogloss',
            'use_label_encoder': False
        }

        if self.task == 'classification':
            num_classes = len(np.unique(self.y_train))
            base_params['objective'] = 'multi:softprob' if num_classes > 2 else 'binary:logistic'
            base_params['num_class'] = num_classes if num_classes > 2 else 1

        default_grid = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'n_estimators': [100, 200],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }

        grid = param_grid if param_grid else default_grid

        estimator = xgb.XGBRegressor(**base_params) if self.task == 'regression' else xgb.XGBClassifier(**base_params)

        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=grid,
            cv=cv,
            scoring='neg_mean_squared_error' if self.task == 'regression' else 'accuracy',
            n_jobs=n_jobs,
            verbose=0
        )

        grid_search.fit(self.X_train, self.y_train)
        self.model = grid_search.best_estimator_

        print(f"Melhores parâmetros: {grid_search.best_params_}")
        print(f"Melhor score (CV): {grid_search.best_score_:.4f}")

    def evaluate(self):
        """
        Avalia o modelo no conjunto de teste.

        Returns:
            dict: Métricas de desempenho.
        """
        if self.model is None:
            raise ValueError("Modelo ainda não foi treinado. Execute train() primeiro.")

        y_pred = self.predict(self.X_test)

        metrics = {}
        if self.task == 'regression':
            metrics['mse'] = mean_squared_error(self.y_test, y_pred)
            metrics['rmse'] = np.sqrt(metrics['mse'])
            metrics['mae'] = mean_absolute_error(self.y_test, y_pred)
            metrics['r2'] = r2_score(self.y_test, y_pred)
        else:
            metrics['accuracy'] = accuracy_score(self.y_test, y_pred)
            metrics['classification_report'] = classification_report(
                self.y_test, y_pred, target_names=self.label_encoder.classes_ if self.label_encoder else None
            )
            metrics['confusion_matrix'] = confusion_matrix(self.y_test, y_pred)

        print("Métricas de avaliação:")
        for k, v in metrics.items():
            print(f"{k}: {v}")

        return metrics

    def predict(self, X):
        """
        Realiza predições.

        Args:
            X (pd.DataFrame): Features de entrada.

        Returns:
            np.ndarray: Predições (valores contínuos ou classes).
        """
        if self.model is None:
            raise ValueError("Modelo ainda não foi treinado. Execute train() primeiro.")

        if self.task == 'classification':
            proba = self.model.predict(X)
            return np.argmax(proba, axis=1) if proba.ndim > 1 else (proba > 0.5).astype(int)
        return self.model.predict(X)

    def fit_shap(self, background_samples=100):
        """
        Inicializa o interpretador SHAP para explicabilidade.

        Args:
            background_samples (int): Número de amostras de background para o TreeExplainer.
        """
        if self.model is None:
            raise ValueError("Modelo ainda não foi treinado.")

        self.explainer = shap.TreeExplainer(self.model)
        background = self.X_train.sample(min(background_samples, len(self.X_train)), random_state=self.random_state)
        self.shap_values = self.explainer.shap_values(background)

    def get_feature_importance(self, importance_type='weight', top_n=None):
        """
        Retorna a importância das features do XGBoost.

        Args:
            importance_type (str): 'weight', 'gain', 'cover', 'total_gain' ou 'total_cover'.
            top_n (int, optional): Retorna apenas as top_n features.

        Returns:
            pd.DataFrame: Importância das features ordenadas.
        """
        if self.model is None:
            raise ValueError("Modelo ainda não treinado.")

        importance = self.model.get_booster().get_score(importance_type=importance_type)
        # Preenche features não utilizadas com zero
        full_importance = {f: importance.get(f, 0.0) for f in self.feature_names}

        df_imp = pd.DataFrame({
            'feature': list(full_importance.keys()),
            'importance': list(full_importance.values())
        }).sort_values(by='importance', ascending=False).reset_index(drop=True)

        if top_n:
            df_imp = df_imp.head(top_n)

        return df_imp

    def explain_local(self, X_instance):
        """
        Gera explicação local (SHAP values) para uma instância ou batch de instâncias.

        Args:
            X_instance (pd.DataFrame): Instância(s) a serem explicadas.

        Returns:
            np.ndarray ou list: SHAP values para a instância.
        """
        if self.explainer is None:
            self.fit_shap()

        sv = self.explainer.shap_values(X_instance)

        return sv

    def explain_global(self, X_sample=None, max_samples=100):
        """
        Gera explicação global (SHAP values médios) sobre uma amostra de dados.

        Args:
            X_sample (pd.DataFrame, optional): Amostra para explicar. Se None, usa X_test.
            max_samples (int): Tamanho máximo da amostra.

        Returns:
            pd.DataFrame: SHAP values médios por feature.
        """
        if self.explainer is None:
            self.fit_shap()

        X = X_sample if X_sample is not None else self.X_test
        if len(X) > max_samples:
            X = X.sample(max_samples, random_state=self.random_state)

        sv = self.explainer.shap_values(X)

        # Média absoluta dos SHAP values (para regressão ou multiclasse)
        if isinstance(sv, list):
            mean_sv = np.mean([np.abs(np.array(s)) for s in sv], axis=0)
        else:
            mean_sv = np.abs(np.array(sv))

        mean_importance = np.mean(mean_sv, axis=0)

        df = pd.DataFrame({
            'feature': self.feature_names,
            'mean_abs_shap': mean_importance
        }).sort_values(by='mean_abs_shap', ascending=False).reset_index(drop=True)

        return df

    def plot_feature_importance(self, importance_type='weight', top_n=15, save_path=None):
        """
        Visualiza a importância das features do XGBoost.

        Args:
            importance_type (str): Tipo de importância.
            top_n (int): Número de features a exibir.
            save_path (str, optional): Caminho para salvar a figura.
        """
        df_imp = self.get_feature_importance(importance_type=importance_type, top_n=top_n)

        plt.figure(figsize=(10, 6))
        plt.barh(df_imp['feature'][::-1], df_imp['importance'][::-1])
        plt.xlabel('Importância')
        plt.title(f'Importância das Features - XGBoost ({importance_type})')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_shap_summary(self, X_sample=None, max_samples=100, save_path=None):
        """
        Gera summary plot dos SHAP values (explicação global).

        Args:
            X_sample (pd.DataFrame, optional): Amostra para plotar.
            max_samples (int): Tamanho máximo da amostra.
            save_path (str, optional): Caminho para salvar a figura.
        """
        if self.explainer is None:
            self.fit_shap()

        X = X_sample if X_sample is not None else self.X_test
        if len(X) > max_samples:
            X = X.sample(max_samples, random_state=self.random_state)

        sv = self.explainer.shap_values(X)

        plt.figure()
        if isinstance(sv, list) and len(sv) > 1:
            shap.summary_plot(sv, X, feature_names=self.feature_names, show=False)
        else:
            shap.summary_plot(sv, X, feature_names=self.feature_names, show=False)

        plt.title('SHAP Summary - Explicação Global')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_shap_waterfall(self, X_instance, save_path=None):
        """
        Gera waterfall plot para explicar uma predição individual.

        Args:
            X_instance (pd.DataFrame): Instância a ser explicada (uma linha).
            save_path (str, optional): Caminho para salvar a figura.
        """
        if self.explainer is None:
            self.fit_shap()

        if isinstance(X_instance, pd.DataFrame) and len(X_instance) != 1:
            X_instance = X_instance.iloc[[0]]

        sv = self.explainer.shap_values(X_instance)
        expected = self.explainer.expected_value

        # Escolhe classe para classificação multiclasse
        if isinstance(sv, list):
            sv = sv[0]
            expected = expected[0]

        plt.figure()
        shap.waterfall_plot(shap.Explanation(
            values=sv[0],
            base_values=expected,
            data=X_instance.iloc[0].values,
            feature_names=self.feature_names
        ), show=False)

        plt.title('SHAP Waterfall - Explicação Local')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_shap_dependence(self, feature, X_sample=None, interaction_feature=None, save_path=None):
        """
        Gera dependence plot de um feature específico.

        Args:
            feature (str): Nome da feature.
            X_sample (pd.DataFrame, optional): Amostra para plotar.
            interaction_feature (str, optional): Feature para cor/interação.
            save_path (str, optional): Caminho para salvar a figura.
        """
        if self.explainer is None:
            self.fit_shap()

        X = X_sample if X_sample is not None else self.X_test

        sv = self.explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[0]

        plt.figure()
        shap.dependence_plot(
            feature,
            sv,
            X,
            feature_names=self.feature_names,
            interaction_index=interaction_feature,
            show=False
        )

        plt.title(f'SHAP Dependence - {feature}')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def interpret_prediction(self, X_instance):
        """
        Retorna uma interpretação textual para uma predição individual.

        Args:
            X_instance (pd.DataFrame): Instância a ser interpretada.

        Returns:
            dict: Predição, valor esperado, SHAP values e top features contribuintes.
        """
        sv = self.explain_local(X_instance)
        expected = self.explainer.expected_value

        if isinstance(sv, list):
            sv = sv[0]
            expected = expected[0]

        shap_contrib = pd.DataFrame({
            'feature': self.feature_names,
            'value': X_instance.iloc[0].values,
            'shap_value': sv[0]
        }).sort_values(by='shap_value', key=lambda x: np.abs(x), ascending=False)

        top_positive = shap_contrib[shap_contrib['shap_value'] > 0].head(3)
        top_negative = shap_contrib[shap_contrib['shap_value'] < 0].head(3)

        prediction = self.predict(X_instance)[0]

        if self.task == 'classification' and self.label_encoder:
            predicted_class = self.label_encoder.inverse_transform([int(prediction)])[0]
        else:
            predicted_class = prediction

        return {
            'prediction': prediction,
            'predicted_class': predicted_class,
            'expected_value': expected,
            'top_positive_contributors': top_positive.to_dict('records'),
            'top_negative_contributors': top_negative.to_dict('records'),
            'shap_contributions': shap_contrib.to_dict('records')
        }


# ============================================================================
# EXEMPLO DE USO
# ============================================================================

def generate_synthetic_data(n_samples=1000, task='regression'):
    """Gera dados sintéticos multimodais para teste do modelo."""
    np.random.seed(42)

    data = {
        'datetime': pd.date_range(start='2024-01-01', periods=n_samples, freq='H'),
        'hr': np.random.normal(75, 10, n_samples),
        'hrv': np.random.normal(50, 15, n_samples),
        'spo2': np.random.normal(97, 2, n_samples),
        'temperature': np.random.normal(36.5, 0.5, n_samples),
        'movement': np.random.uniform(0, 100, n_samples),
        'chemotherapy_dose': np.random.choice([0, 50, 100, 150, 200], n_samples)
    }

    df = pd.DataFrame(data)

    # Define bem-estar como função dos sinais + ruído
    wellbeing = (
        0.05 * df['hrv']
        + 0.1 * df['spo2']
        - 0.2 * df['temperature']
        - 0.02 * df['chemotherapy_dose']
        + 0.01 * df['movement']
        + np.random.normal(0, 2, n_samples)
    )

    if task == 'classification':
        # Discretiza em classes: baixo, moderado, alto bem-estar
        df['wellbeing'] = pd.cut(wellbeing, bins=3, labels=['baixo', 'moderado', 'alto'])
    else:
        df['wellbeing'] = wellbeing

    return df


if __name__ == '__main__':
    # Exemplo de regressão
    df = generate_synthetic_data(n_samples=1000, task='regression')

    model = WearableWellbeingXGBoost(task='regression')
    model.preprocess(df, target_col='wellbeing')
    model.train()
    metrics = model.evaluate()

    model.fit_shap()

    print("\nImportância das features (XGBoost gain):")
    print(model.get_feature_importance(importance_type='gain', top_n=10))

    print("\nImportância global (SHAP):")
    print(model.explain_global(max_samples=100).head(10))

    instance = model.X_test.iloc[[0]]
    print("\nInterpretação local da predição:")
    interpretation = model.interpret_prediction(instance)
    print(f"Predição: {interpretation['predicted_class']:.2f}")
    print("Top contribuidores positivos:")
    for c in interpretation['top_positive_contributors']:
        print(f"  {c['feature']}={c['value']:.2f}, shap={c['shap_value']:.4f}")
    print("Top contribuidores negativos:")
    for c in interpretation['top_negative_contributors']:
        print(f"  {c['feature']}={c['value']:.2f}, shap={c['shap_value']:.4f}")

    # Descomente para gerar visualizações
    # model.plot_feature_importance(importance_type='gain', top_n=10)
    # model.plot_shap_summary(max_samples=100)
    # model.plot_shap_waterfall(instance)
    # model.plot_shap_dependence('hrv', interaction_feature='chemotherapy_dose')