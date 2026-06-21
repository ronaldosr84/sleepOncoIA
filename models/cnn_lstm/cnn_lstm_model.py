"""cnn_lstm_model.py

Módulo de modelagem de aprendizado profundo para o SleepOncAI MVP.

Implementa um pipeline completo para classificação de estágios do sono
(Wake, N1, N2, N3, REM) a partir de sinais de 3 canais usando uma rede
Convolucional + LSTM (CNN-LSTM). Inclui dataset, modelo, treinamento,
validação cruzada, avaliação e salvamento de artefatos.

"""

import json
import os
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Subset


class SleepStageDataset(Dataset):
    """Dataset PyTorch para estágios do sono.

    Carrega dados processados da Semana 1, cria janelas deslizantes de
    30 segundos, normaliza as features e retorna tensores prontos para
    treinamento do modelo CNN-LSTM.

    Args:
        features: Array de features de formato (n_samples, n_features).
        labels: Array de rótulos inteiros com formato (n_samples,).
        window_size: Tamanho da janela deslizante em timesteps.
            Padrão: 30 (30 segundos).
        stride: Passo da janela deslizante. Padrão: 1.
        n_channels: Número de canais de entrada. Padrão: 3.
        normalize: Se True, aplica normalização StandardScaler nas features.
        scaler: Scaler pré-treinado para inferência. Se None, um novo scaler
            é treinado nos dados de treino.

    Attributes:
        windows: Tensor de formato (n_windows, n_channels, window_size).
        labels_tensor: Tensor de rótulos por janela.
        scaler: StandardScaler treinado/aplicado nas features.

    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        window_size: int = 30,
        stride: int = 1,
        n_channels: int = 3,
        normalize: bool = True,
        scaler: Optional[StandardScaler] = None,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.stride = stride
        self.n_channels = n_channels

        if features.ndim == 2:
            features = features.reshape(features.shape[0], n_channels, -1)

        # Transpor para (n_samples, n_features) para normalização
        n_samples, n_channels_, n_timesteps = features.shape
        flat_features = features.reshape(n_samples, n_channels_ * n_timesteps)

        if normalize:
            if scaler is None:
                self.scaler = StandardScaler()
                self.scaler.fit(flat_features)
            else:
                self.scaler = scaler
            flat_features = self.scaler.transform(flat_features)
        else:
            self.scaler = None

        features = flat_features.reshape(n_samples, n_channels_, n_timesteps)
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

        self.windows, self.labels_tensor = self._create_windows()

    def _create_windows(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cria janelas deslizantes a partir dos dados.

        Considera cada amostra como uma série temporal de tamanho
        n_timesteps. Para cada amostra, gera janelas de tamanho
        `window_size` com passo `stride`, rotulando a janela com o
        rótulo da amostra original (abordagem para rótulos de estado).

        Returns:
            Tuple contendo tensor de janelas e tensor de rótulos.

        """
        n_samples, n_channels_, n_timesteps = self.features.shape
        windows_list: List[torch.Tensor] = []
        labels_list: List[torch.Tensor] = []

        for i in range(n_samples):
            for start in range(0, n_timesteps - self.window_size + 1, self.stride):
                end = start + self.window_size
                window = self.features[i, :, start:end]
                windows_list.append(window)
                labels_list.append(self.labels[i])

        windows_tensor = torch.stack(windows_list)
        labels_tensor = torch.stack(labels_list)
        return windows_tensor, labels_tensor

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.windows[idx], self.labels_tensor[idx]


class SleepCNNLSTM(nn.Module):
    """Rede neural CNN-LSTM para classificação de estágios do sono.

    Arquitetura Conv1D -> LSTM -> Dense para entrada com formato
    (batch, n_channels, timesteps). Produz 5 classes de saída
    (Wake, N1, N2, N3, REM).

    Args:
        n_channels: Número de canais de entrada. Padrão: 3.
        window_size: Tamanho da janela temporal. Padrão: 30.
        num_classes: Número de classes de saída. Padrão: 5.
        conv_filters: Lista com número de filtros por camada Conv1D.
            Padrão: [64, 128].
        kernel_size: Tamanho do kernel convolucional. Padrão: 3.
        lstm_hidden: Tamanho do estado oculto do LSTM. Padrão: 128.
        lstm_layers: Número de camadas LSTM empilhadas. Padrão: 2.
        dropout: Taxa de dropout para regularização. Padrão: 0.5.

    """

    def __init__(
        self,
        n_channels: int = 3,
        window_size: int = 30,
        num_classes: int = 5,
        conv_filters: List[int] = None,
        kernel_size: int = 3,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if conv_filters is None:
            conv_filters = [64, 128]

        self.n_channels = n_channels
        self.window_size = window_size
        self.num_classes = num_classes

        self.conv_blocks = nn.ModuleList()
        in_channels = n_channels
        current_length = window_size
        for out_channels in conv_filters:
            self.conv_blocks.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                    ),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool1d(kernel_size=2),
                    nn.Dropout(dropout / 2),
                )
            )
            in_channels = out_channels
            current_length = current_length // 2

        self.lstm = nn.LSTM(
            input_size=conv_filters[-1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=False,
        )

        self.fc = nn.Sequential(
            nn.Linear(lstm_hidden, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass da rede.

        Args:
            x: Tensor de entrada com formato (batch, n_channels, timesteps).

        Returns:
            Logits de formato (batch, num_classes).

        """
        for block in self.conv_blocks:
            x = block(x)
        # x: (batch, conv_filters[-1], timesteps reduzido)
        x = x.permute(0, 2, 1)  # (batch, timesteps, features)
        lstm_out, _ = self.lstm(x)
        last_step = lstm_out[:, -1, :]  # (batch, lstm_hidden)
        logits = self.fc(last_step)
        return logits


class EarlyStopping:
    """Implementa early stopping para treinamento de redes neurais.

    Args:
        patience: Número de épocas sem melhora antes de parar.
        delta: Mínima variação considerada como melhora.
        verbose: Se True, imprime mensagens de early stopping.

    """

    def __init__(self, patience: int = 7, delta: float = 0.0, verbose: bool = True) -> None:
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False
        self.best_val_loss = float("inf")

    def __call__(self, val_loss: float, model: nn.Module, path: str) -> bool:
        """Verifica se o treinamento deve parar.

        Args:
            val_loss: Valor da loss de validação da época atual.
            model: Modelo PyTorch para salvar o melhor estado.
            path: Caminho para salvar o melhor modelo.

        Returns:
            True se o treinamento deve parar, False caso contrário.

        """
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0
        return self.early_stop

    def save_checkpoint(self, val_loss: float, model: nn.Module, path: str) -> None:
        """Salva o melhor modelo encontrado.

        Args:
            val_loss: Loss de validação do melhor modelo.
            model: Modelo PyTorch a ser salvo.
            path: Caminho do arquivo .pth.

        """
        if self.verbose:
            print(f"Validation loss decreased ({self.best_val_loss:.6f} -> {val_loss:.6f}). Saving model ...")
        self.best_val_loss = val_loss
        torch.save(model.state_dict(), path)


class ModelTrainer:
    """Treinador do modelo CNN-LSTM com validação cruzada.

    Responsável por treinar, validar e coletar métricas do modelo.
    Suporta loss ponderada para classes desbalanceadas e early stopping.

    Args:
        model: Instância de SleepCNNLSTM ou modelo PyTorch compatível.
        device: Dispositivo de execução ('cuda' ou 'cpu').
        learning_rate: Taxa de aprendizado do otimizador. Padrão: 1e-3.
        weight_decay: Regularização L2. Padrão: 1e-4.
        early_stopping: Instância de EarlyStopping. Se None, não usa.
        class_weights: Pesos para classes desbalanceadas. Se None, calcula
            automaticamente a partir dos rótulos de treino.
        n_splits: Número de folds para validação cruzada. Padrão: 5.
        epochs: Número máximo de épocas por fold. Padrão: 50.
        batch_size: Tamanho do batch. Padrão: 32.

    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping: Optional[EarlyStopping] = None,
        class_weights: Optional[torch.Tensor] = None,
        n_splits: int = 5,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.early_stopping = early_stopping
        self.class_weights = (
            class_weights.to(device) if class_weights is not None else None
        )
        self.n_splits = n_splits
        self.epochs = epochs
        self.batch_size = batch_size
        self.history: List[Dict[str, float]] = []
        self.fold_metrics: List[Dict[str, float]] = []

    def _make_weighted_loss(self, labels: np.ndarray) -> nn.CrossEntropyLoss:
        """Cria função de perda com pesos para classes desbalanceadas.

        Args:
            labels: Rótulos de treino.

        Returns:
            Instância de CrossEntropyLoss com pesos ajustados.

        """
        if self.class_weights is not None:
            weights = self.class_weights
        else:
            counts = Counter(labels)
            total = len(labels)
            weights = torch.tensor(
                [total / counts.get(c, 1) for c in range(self.model.num_classes)],
                dtype=torch.float32,
            ).to(self.device)
        return nn.CrossEntropyLoss(weight=weights)

    def train_epoch(self, dataloader: DataLoader, criterion: nn.CrossEntropyLoss, optimizer: torch.optim.Optimizer) -> Tuple[float, float]:
        """Executa uma época de treinamento.

        Args:
            dataloader: DataLoader com dados de treino.
            criterion: Função de perda.
            optimizer: Otimizador.

        Returns:
            Tuple (loss média, acurácia média) da época.

        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for x, y in dataloader:
            x, y = x.to(self.device), y.to(self.device)
            optimizer.zero_grad()
            outputs = self.model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            _, predicted = torch.max(outputs, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
        return running_loss / total, correct / total

    def validate_epoch(self, dataloader: DataLoader, criterion: nn.CrossEntropyLoss) -> Tuple[float, float]:
        """Executa uma época de validação.

        Args:
            dataloader: DataLoader com dados de validação.
            criterion: Função de perda.

        Returns:
            Tuple (loss média, acurácia média) da época.

        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)
                outputs = self.model(x)
                loss = criterion(outputs, y)
                running_loss += loss.item() * x.size(0)
                _, predicted = torch.max(outputs, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()
        return running_loss / total, correct / total

    def cross_validate(self, dataset: SleepStageDataset) -> Dict[str, List[float]]:
        """Executa treinamento com validação cruzada estratificada.

        Args:
            dataset: Dataset SleepStageDataset com todas as janelas.

        Returns:
            Dicionário com métricas por fold (accuracy, f1, precision, recall).

        """
        labels = dataset.labels_tensor.numpy()
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=42)

        for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
            print(f"\n{'='*40}")
            print(f"Fold {fold + 1}/{self.n_splits}")
            print(f"{'='*40}")

            train_subset = Subset(dataset, train_idx)
            val_subset = Subset(dataset, val_idx)

            train_loader = DataLoader(train_subset, batch_size=self.batch_size, shuffle=True)
            val_loader = DataLoader(val_subset, batch_size=self.batch_size, shuffle=False)

            train_labels = labels[train_idx]
            criterion = self._make_weighted_loss(train_labels)
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=3, verbose=True
            )

            best_val_loss = float("inf")
            for epoch in range(self.epochs):
                train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
                val_loss, val_acc = self.validate_epoch(val_loader, criterion)
                scheduler.step(val_loss)
                self.history.append(
                    {
                        "fold": fold + 1,
                        "epoch": epoch + 1,
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                    }
                )
                print(
                    f"Epoch {epoch + 1}/{self.epochs} - "
                    f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
                    f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
                )

                if self.early_stopping is not None:
                    if self.early_stopping(val_loss, self.model, "best_model_temp.pth"):
                        print("Early stopping triggered.")
                        break

                if val_loss < best_val_loss:
                    best_val_loss = val_loss

            fold_metrics = self.evaluate(val_loader)
            self.fold_metrics.append(fold_metrics)
            print(f"Fold {fold + 1} metrics: {fold_metrics}")

        return self._aggregate_metrics()

    def _aggregate_metrics(self) -> Dict[str, List[float]]:
        """Agrega métricas por fold.

        Returns:
            Dicionário com listas de métricas por fold e médias.

        """
        aggregated: Dict[str, List[float]] = {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1_score": [],
        }
        for metrics in self.fold_metrics:
            aggregated["accuracy"].append(metrics["accuracy"])
            aggregated["precision"].append(metrics["precision"])
            aggregated["recall"].append(metrics["recall"])
            aggregated["f1_score"].append(metrics["f1_score"])

        aggregated["accuracy_mean"] = float(np.mean(aggregated["accuracy"]))
        aggregated["precision_mean"] = float(np.mean(aggregated["precision"]))
        aggregated["recall_mean"] = float(np.mean(aggregated["recall"]))
        aggregated["f1_score_mean"] = float(np.mean(aggregated["f1_score"]))
        return aggregated

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Avalia o modelo em um DataLoader.

        Args:
            dataloader: DataLoader de avaliação.

        Returns:
            Dicionário com accuracy, precision, recall, f1_score,
            confusion_matrix e classification_report.

        """
        self.model.eval()
        all_preds: List[int] = []
        all_labels: List[int] = []
        with torch.no_grad():
            for x, y in dataloader:
                x = x.to(self.device)
                outputs = self.model(x)
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy().tolist())
                all_labels.extend(y.numpy().tolist())

        return compute_metrics(all_preds, all_labels, self.model.num_classes)



def compute_metrics(
    predictions: List[int], labels: List[int], num_classes: int
) -> Dict[str, Union[float, str, List[List[int]]]]:
    """Calcula métricas de classificação.

    Args:
        predictions: Lista de rótulos previstos.
        labels: Lista de rótulos verdadeiros.
        num_classes: Número total de classes.

    Returns:
        Dicionário com accuracy, precision, recall, f1_score,
        confusion_matrix e classification_report.

    """
    class_names = ["Wake", "N1", "N2", "N3", "REM"][:num_classes]
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average="weighted", zero_division=0)
    recall = recall_score(labels, predictions, average="weighted", zero_division=0)
    f1 = f1_score(labels, predictions, average="weighted", zero_division=0)
    cm = confusion_matrix(labels, predictions, labels=list(range(num_classes)))
    report = classification_report(
        labels, predictions, target_names=class_names, zero_division=0
    )
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def save_model(model: nn.Module, path: str) -> None:
    """Salva o estado do modelo treinado.

    Args:
        model: Modelo PyTorch.
        path: Caminho do arquivo .pth.

    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(model.state_dict(), path)


def save_config(config: Dict[str, Union[int, float, str, List[int]]], path: str) -> None:
    """Salva a configuração do modelo em JSON.

    Args:
        config: Dicionário com hiperparâmetros e configurações.
        path: Caminho do arquivo JSON.

    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


def save_metrics(metrics: Dict[str, Union[float, List[float]]], path: str) -> None:
    """Salva as métricas de avaliação em JSON.

    Args:
        metrics: Dicionário com métricas.
        path: Caminho do arquivo JSON.

    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)


def get_default_config() -> Dict[str, Union[int, float, List[int]]]:
    """Retorna configuração padrão do modelo.

    Returns:
        Dicionário com hiperparâmetros padrão.

    """
    return {
        "n_channels": 3,
        "window_size": 30,
        "num_classes": 5,
        "conv_filters": [64, 128],
        "kernel_size": 3,
        "lstm_hidden": 128,
        "lstm_layers": 2,
        "dropout": 0.5,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "batch_size": 32,
        "epochs": 50,
        "n_splits": 5,
        "patience": 7,
    }


# Exemplo de uso com dados sintéticos
if __name__ == "__main__":
    CONFIG = get_default_config()
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo selecionado: {DEVICE}")

    # Dados sintéticos para demonstração (n_samples, n_channels, n_timesteps)
    n_samples = 200
    n_channels = CONFIG["n_channels"]
    n_timesteps = CONFIG["window_size"]
    synthetic_features = np.random.randn(n_samples, n_channels, n_timesteps)
    synthetic_labels = np.random.randint(0, CONFIG["num_classes"], size=n_samples)

    dataset = SleepStageDataset(
        features=synthetic_features,
        labels=synthetic_labels,
        window_size=CONFIG["window_size"],
        stride=1,
        n_channels=n_channels,
        normalize=True,
    )
    print(f"Dataset criado com {len(dataset)} janelas.")

    model = SleepCNNLSTM(
        n_channels=CONFIG["n_channels"],
        window_size=CONFIG["window_size"],
        num_classes=CONFIG["num_classes"],
        conv_filters=CONFIG["conv_filters"],
        kernel_size=CONFIG["kernel_size"],
        lstm_hidden=CONFIG["lstm_hidden"],
        lstm_layers=CONFIG["lstm_layers"],
        dropout=CONFIG["dropout"],
    )
    print(model)

    early_stopping = EarlyStopping(patience=CONFIG["patience"], verbose=True)
    trainer = ModelTrainer(
        model=model,
        device=DEVICE,
        learning_rate=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
        early_stopping=early_stopping,
        n_splits=CONFIG["n_splits"],
        epochs=CONFIG["epochs"],
        batch_size=CONFIG["batch_size"],
    )

    start_time = time.time()
    metrics = trainer.cross_validate(dataset)
    elapsed = time.time() - start_time
    print(f"\nTreinamento concluído em {elapsed:.2f} segundos")

    os.makedirs("artifacts", exist_ok=True)
    save_model(model, "artifacts/cnn_lstm_model.pth")
    save_config(CONFIG, "artifacts/cnn_lstm_config.json")
    save_metrics(metrics, "artifacts/cnn_lstm_metrics.json")
    print("Artefatos salvos em 'artifacts/'")