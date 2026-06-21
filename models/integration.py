import os
import sys
import json
import time
import logging
import warnings
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import xgboost as xgb

warnings.filterwarnings('ignore')

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('week2_execution.log', mode='w', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


# =============================================================================
# Utilitários de Timing
# =============================================================================
class Timer:
    def __init__(self, name: str):
        self.name = name
        self.start_time = None
        self.elapsed = 0.0

    def __enter__(self):
        self.start_time = time.time()
        logger.info(f'[INICIADO] {self.name}')
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.time() - self.start_time
        logger.info(f'[CONCLUÍDO] {self.name} - Tempo: {self.elapsed:.2f}s')


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# =============================================================================
# 1. Carregamento de Dados
# =============================================================================
class DataLoaderWeek2:
    def __init__(self, data_path: str = 'week1_processed_data.csv'):
        self.data_path = data_path
        self.df: Optional[pd.DataFrame] = None
        self.target_col = 'target'
        self.feature_cols: List[str] = []
        self.sequence_cols: List[str] = []
        self.X_cnn_lstm: Optional[np.ndarray] = None
        self.y: Optional[np.ndarray] = None
        self.X_xgb: Optional[np.ndarray] = None

    def load(self) -> pd.DataFrame:
        if not os.path.exists(self.data_path):
            logger.warning(f'Arquivo {self.data_path} não encontrado. Gerando dados sintéticos.')
            self.df = self._generate_synthetic_data()
        else:
            self.df = pd.read_csv(self.data_path)
            logger.info(f'Dados carregados: {self.df.shape}')
        return self.df

    def _generate_synthetic_data(self, n_samples: int = 5000, n_features: int = 20) -> pd.DataFrame:
        np.random.seed(42)
        data = {}
        for i in range(n_features):
            data[f'feature_{i}'] = np.random.randn(n_samples).cumsum() + np.random.randn(n_samples) * 0.5
        data['target'] = (
            2.0 * data['feature_0']
            - 1.5 * data['feature_1']
            + 0.5 * data['feature_2'] ** 2
            + np.random.randn(n_samples) * 2.0
        )
        df = pd.DataFrame(data)
        df.to_csv(self.data_path, index=False)
        logger.info(f'Dados sintéticos gerados: {df.shape}')
        return df

    def prepare_cnn_lstm_features(self, sequence_length: int = 30) -> Tuple[np.ndarray, np.ndarray]:
        logger.info('Preparando features para CNN-LSTM...')
        self.feature_cols = [c for c in self.df.columns if c != self.target_col]
        self.sequence_cols = self.feature_cols

        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(self.df[self.feature_cols].values)
        target_values = self.df[self.target_col].values

        sequences, targets = [], []
        for i in range(len(scaled_values) - sequence_length):
            sequences.append(scaled_values[i:i + sequence_length])
            targets.append(target_values[i + sequence_length])

        self.X_cnn_lstm = np.array(sequences, dtype=np.float32)
        self.y = np.array(targets, dtype=np.float32)
        logger.info(f'CNN-LSTM - X shape: {self.X_cnn_lstm.shape}, y shape: {self.y.shape}')
        return self.X_cnn_lstm, self.y

    def prepare_xgb_features(self, aggregation_window: int = 30) -> Tuple[np.ndarray, np.ndarray]:
        logger.info('Preparando features agregadas para XGBoost...')
        df = self.df.copy()
        feature_cols = [c for c in df.columns if c != self.target_col]

        agg_features = []
        for i in range(aggregation_window, len(df)):
            window = df[feature_cols].iloc[i - aggregation_window:i]
            agg = []
            for col in feature_cols:
                series = window[col]
                agg.extend([
                    series.mean(),
                    series.std(),
                    series.min(),
                    series.max(),
                    series.iloc[-1],
                ])
            agg_features.append(agg)

        self.X_xgb = np.array(agg_features, dtype=np.float32)
        # Alinhando y para ter o mesmo número de amostras das features agregadas
        if self.y is None or len(self.y) != len(self.X_xgb):
            self.y = df[self.target_col].iloc[aggregation_window:].values.astype(np.float32)
        else:
            self.y = self.y[-len(self.X_xgb):].astype(np.float32)

        logger.info(f'XGBoost - X shape: {self.X_xgb.shape}, y shape: {self.y.shape}')
        return self.X_xgb, self.y


# =============================================================================
# 2. CNN-LSTM
# =============================================================================
class TimeSeriesDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class CNNLSTMRegressor(nn.Module):
    def __init__(self, input_channels: int, hidden_size: int = 64, num_layers: int = 2, output_size: int = 1):
        super(CNNLSTMRegressor, self).__init__()
        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(0.2)

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout(x)
        # (batch, features, seq_len) -> (batch, seq_len, features)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        out = self.fc(last_output).squeeze(-1)
        return out


def train_cnn_lstm(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
) -> Dict[str, Any]:
    device = get_device()
    logger.info(f'Dispositivo CNN-LSTM: {device}')

    dataset = TimeSeriesDataset(X, y)
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_results = []
    best_models = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        logger.info(f'--- CNN-LSTM Fold {fold + 1}/{n_splits} ---')
        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

        model = CNNLSTMRegressor(input_channels=X.shape[2]).to(device)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

        best_val_loss = float('inf')
        best_state = None
        history = {'train_loss': [], 'val_loss': []}

        for epoch in range(epochs):
            model.train()
            train_losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                pred = model(xb)
                loss = criterion(pred, yb)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            model.eval()
            val_losses = []
            val_preds, val_true = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    pred = model(xb)
                    loss = criterion(pred, yb)
                    val_losses.append(loss.item())
                    val_preds.extend(pred.cpu().numpy())
                    val_true.extend(yb.cpu().numpy())

            avg_train = np.mean(train_losses)
            avg_val = np.mean(val_losses)
            history['train_loss'].append(avg_train)
            history['val_loss'].append(avg_val)
            scheduler.step(avg_val)

            if avg_val < best_val_loss:
                best_val_loss = avg_val
                best_state = model.state_dict().copy()

            if (epoch + 1) % 5 == 0 or epoch == 0:
                logger.info(f'Epoch {epoch + 1}/{epochs} - train_loss: {avg_train:.4f}, val_loss: {avg_val:.4f}')

        model.load_state_dict(best_state)
        val_preds = np.array(val_preds)
        val_true = np.array(val_true)
        rmse = np.sqrt(mean_squared_error(val_true, val_preds))
        mae = mean_absolute_error(val_true, val_preds)
        r2 = r2_score(val_true, val_preds)

        fold_results.append({
            'fold': fold + 1,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'best_val_loss': best_val_loss,
            'history': history
        })

        best_models.append(model.cpu().state_dict())
        logger.info(f'Fold {fold + 1} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}')

    # Salva melhor modelo
    best_fold = int(np.argmin([r['best_val_loss'] for r in fold_results]))
    best_model = CNNLSTMRegressor(input_channels=X.shape[2])
    best_model.load_state_dict(best_models[best_fold])
    torch.save(best_model.state_dict(), 'cnn_lstm_model.pt')
    logger.info(f'Melhor modelo CNN-LSTM salvo (fold {best_fold + 1}).')

    mean_rmse = float(np.mean([r['rmse'] for r in fold_results]))
    mean_mae = float(np.mean([r['mae'] for r in fold_results]))
    mean_r2 = float(np.mean([r['r2'] for r in fold_results]))

    return {
        'model_name': 'CNN-LSTM',
        'fold_results': fold_results,
        'mean_rmse': mean_rmse,
        'mean_mae': mean_mae,
        'mean_r2': mean_r2,
        'best_fold': best_fold + 1,
        'model_path': 'cnn_lstm_model.pt'
    }


# =============================================================================
# 3. XGBoost
# =============================================================================
def train_xgboost(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5
) -> Dict[str, Any]:
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results = []
    models = []
    feature_names = [f'agg_feat_{i}' for i in range(X.shape[1])]

    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'n_estimators': 300,
        'random_state': 42,
        'n_jobs': -1
    }

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        logger.info(f'--- XGBoost Fold {fold + 1}/{n_splits} ---')
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = xgb.XGBRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        preds = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        mae = mean_absolute_error(y_val, preds)
        r2 = r2_score(y_val, preds)

        fold_results.append({
            'fold': fold + 1,
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        })
        models.append(model)
        logger.info(f'Fold {fold + 1} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}')

    best_idx = int(np.argmin([r['rmse'] for r in fold_results]))
    best_model = models[best_idx]
    best_model.save_model('xgboost_model.json')
    logger.info(f'Melhor modelo XGBoost salvo (fold {best_idx + 1}).')

    importance = best_model.get_booster().get_score(importance_type='gain')
    importance_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:20]

    return {
        'model_name': 'XGBoost',
        'fold_results': fold_results,
        'mean_rmse': float(np.mean([r['rmse'] for r in fold_results])),
        'mean_mae': float(np.mean([r['mae'] for r in fold_results])),
        'mean_r2': float(np.mean([r['r2'] for r in fold_results])),
        'best_fold': best_idx + 1,
        'model_path': 'xgboost_model.json',
        'feature_names': feature_names,
        'feature_importance': importance_sorted
    }


# =============================================================================
# 4. Explicabilidade SHAP
# =============================================================================
def compute_shap_explanations(
    xgb_result: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    sample_size: int = 200
) -> Dict[str, Any]:
    try:
        import shap
    except ImportError:
        logger.error('Pacote shap não instalado. SHAP será ignorado.')
        return {'shap_available': False, 'error': 'shap not installed'}

    logger.info('Calculando SHAP values para XGBoost...')
    model = xgb.XGBRegressor()
    model.load_model(xgb_result['model_path'])

    sample_idx = np.random.choice(len(X), size=min(sample_size, len(X)), replace=False)
    X_sample = X[sample_idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    os.makedirs('shap_outputs', exist_ok=True)

    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=xgb_result['feature_names'], show=False)
    plt.tight_layout()
    plt.savefig('shap_outputs/shap_summary_plot.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Force plot (primeira amostra)
    plt.figure(figsize=(10, 4))
    shap.force_plot(
        explainer.expected_value,
        shap_values[0],
        X_sample[0],
        feature_names=xgb_result['feature_names'],
        matplotlib=True,
        show=False
    )
    plt.tight_layout()
    plt.savefig('shap_outputs/shap_force_plot.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Salva SHAP values
    np.save('shap_outputs/shap_values.npy', shap_values)
    np.save('shap_outputs/shap_expected_value.npy', explainer.expected_value)

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    top_features = [
        (xgb_result['feature_names'][i], float(mean_abs_shap[i]))
        for i in np.argsort(mean_abs_shap)[::-1][:10]
    ]

    return {
        'shap_available': True,
        'summary_plot': 'shap_outputs/shap_summary_plot.png',
        'force_plot': 'shap_outputs/shap_force_plot.png',
        'shap_values_path': 'shap_outputs/shap_values.npy',
        'top_features_by_shap': top_features
    }


# =============================================================================
# 5. Relatório Final
# =============================================================================
def generate_comparison_report(
    cnn_lstm_result: Dict[str, Any],
    xgb_result: Dict[str, Any],
    shap_result: Dict[str, Any],
    timing_report: Dict[str, Any]
) -> Dict[str, Any]:
    logger.info('Gerando relatório final comparativo...')

    report = {
        'timestamp': datetime.now().isoformat(),
        'models': {
            'cnn_lstm': cnn_lstm_result,
            'xgboost': xgb_result
        },
        'shap': shap_result,
        'timing': timing_report,
        'comparison': {
            'best_model_by_rmse': 'CNN-LSTM' if cnn_lstm_result['mean_rmse'] < xgb_result['mean_rmse'] else 'XGBoost',
            'best_model_by_r2': 'CNN-LSTM' if cnn_lstm_result['mean_r2'] > xgb_result['mean_r2'] else 'XGBoost',
            'cnn_lstm_rmse': cnn_lstm_result['mean_rmse'],
            'xgboost_rmse': xgb_result['mean_rmse'],
            'cnn_lstm_r2': cnn_lstm_result['mean_r2'],
            'xgboost_r2': xgb_result['mean_r2']
        }
    }

    with open('week2_final_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    logger.info('Relatório JSON salvo em week2_final_report.json')
    return report


def generate_visualizations(
    cnn_lstm_result: Dict[str, Any],
    xgb_result: Dict[str, Any]
) -> None:
    os.makedirs('plots', exist_ok=True)

    # Comparação de métricas
    fig, ax = plt.subplots(figsize=(10, 6))
    models = ['CNN-LSTM', 'XGBoost']
    rmse = [cnn_lstm_result['mean_rmse'], xgb_result['mean_rmse']]
    mae = [cnn_lstm_result['mean_mae'], xgb_result['mean_mae']]
    r2 = [cnn_lstm_result['mean_r2'], xgb_result['mean_r2']]

    x = np.arange(len(models))
    width = 0.25
    ax.bar(x - width, rmse, width, label='RMSE')
    ax.bar(x, mae, width, label='MAE')
    ax.bar(x + width, r2, width, label='R2')
    ax.set_ylabel('Score')
    ax.set_title('Comparação de Performance - CNN-LSTM vs XGBoost')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/model_comparison.png', dpi=150)
    plt.close()

    # Importância XGBoost
    if xgb_result.get('feature_importance'):
        fig, ax = plt.subplots(figsize=(10, 8))
        features, scores = zip(*xgb_result['feature_importance'][:15])
        ax.barh(features[::-1], scores[::-1])
        ax.set_title('Top 15 Features - XGBoost (Gain)')
        ax.set_xlabel('Importance')
        plt.tight_layout()
        plt.savefig('plots/xgboost_feature_importance.png', dpi=150)
        plt.close()

    # Curva de loss CNN-LSTM do melhor fold
    best_fold = cnn_lstm_result['best_fold'] - 1
    history = cnn_lstm_result['fold_results'][best_fold]['history']
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history['train_loss'], label='Train Loss')
    ax.plot(history['val_loss'], label='Validation Loss')
    ax.set_title(f'CNN-LSTM - Curva de Loss (Fold {best_fold + 1})')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/cnn_lstm_loss_curve.png', dpi=150)
    plt.close()

    logger.info('Visualizações salvas em plots/')


# =============================================================================
# 6. Execução Principal
# =============================================================================
def main():
    overall_start = time.time()
    execution_steps = []

    try:
        with Timer('Carregamento de Dados') as t:
            data_loader = DataLoaderWeek2()
            data_loader.load()
            data_loader.prepare_cnn_lstm_features(sequence_length=30)
            data_loader.prepare_xgb_features(aggregation_window=30)
        execution_steps.append({'step': 'Carregamento de Dados', 'time': t.elapsed})

        with Timer('Treinamento CNN-LSTM') as t:
            cnn_lstm_result = train_cnn_lstm(
                data_loader.X_cnn_lstm,
                data_loader.y,
                n_splits=5,
                epochs=20,
                batch_size=32,
                learning_rate=1e-3
            )
        execution_steps.append({'step': 'Treinamento CNN-LSTM', 'time': t.elapsed})

        with Timer('Treinamento XGBoost') as t:
            xgb_result = train_xgboost(data_loader.X_xgb, data_loader.y, n_splits=5)
        execution_steps.append({'step': 'Treinamento XGBoost', 'time': t.elapsed})

        with Timer('Explicabilidade SHAP') as t:
            shap_result = compute_shap_explanations(xgb_result, data_loader.X_xgb, data_loader.y, sample_size=200)
        execution_steps.append({'step': 'Explicabilidade SHAP', 'time': t.elapsed})

        with Timer('Geração de Visualizações') as t:
            generate_visualizations(cnn_lstm_result, xgb_result)
        execution_steps.append({'step': 'Geração de Visualizações', 'time': t.elapsed})

        total_time = time.time() - overall_start
        timing_report = {
            'total_time': total_time,
            'steps': execution_steps
        }

        with Timer('Geração de Relatório Final') as t:
            report = generate_comparison_report(cnn_lstm_result, xgb_result, shap_result, timing_report)
        execution_steps.append({'step': 'Geração de Relatório Final', 'time': t.elapsed})

        logger.info('========================================')
        logger.info('Execução concluída com sucesso!')
        logger.info(f'Tempo total: {total_time:.2f}s')
        logger.info(f'CNN-LSTM - RMSE: {cnn_lstm_result["mean_rmse"]:.4f}, R2: {cnn_lstm_result["mean_r2"]:.4f}')
        logger.info(f'XGBoost  - RMSE: {xgb_result["mean_rmse"]:.4f}, R2: {xgb_result["mean_r2"]:.4f}')
        logger.info('========================================')

    except Exception as e:
        logger.exception('Erro durante execução do script.')
        raise


if __name__ == '__main__':
    main()