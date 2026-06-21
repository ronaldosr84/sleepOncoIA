import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Conv1D, MaxPooling1D, LSTM, Dense,
                                     Dropout, Flatten, BatchNormalization,
                                     Input, concatenate, Bidirectional)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score, cohen_kappa_score,
                             mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler, LabelEncoder
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import welch
import warnings
warnings.filterwarnings('ignore')

# Fixar sementes para reprodutibilidade
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Diretórios de saída
OUTPUT_DIR = 'modelos_treinados'
REPORT_DIR = 'relatorios'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# Constantes
FS = 50  # Frequência de amostragem (Hz)
WINDOW_SIZE = FS * 30  # 30 segundos de amostras
N_WINDOWS = 2000  # Número de janelas sintéticas por fold
NUM_CLASSES = 5  # Wake, N1, N2, N3, REM
STAGES = ['Wake', 'N1', 'N2', 'N3', 'REM']
N_SPLITS = 5
EPOCHS = 30
BATCH_SIZE = 64


def generate_synthetic_wearable_data(n_windows=N_WINDOWS, fs=FS, window_size=WINDOW_SIZE):
    """Gera dados sintéticos de wearables (PPG + acelerômetro + temperatura)."""
    data = []
    labels = []

    for _ in range(n_windows):
        label = np.random.choice(NUM_CLASSES, p=[0.15, 0.10, 0.45, 0.20, 0.10])

        if label == 0:  # Wake
            hr = np.random.normal(75, 8, window_size)
            spo2 = np.random.normal(97, 1, window_size)
            accel = np.random.normal(0.5, 0.3, (window_size, 3))
            temp = np.random.normal(36.6, 0.2, window_size)
        elif label == 1:  # N1
            hr = np.random.normal(65, 6, window_size)
            spo2 = np.random.normal(96, 1.2, window_size)
            accel = np.random.normal(0.05, 0.05, (window_size, 3))
            temp = np.random.normal(36.4, 0.15, window_size)
        elif label == 2:  # N2
            hr = np.random.normal(60, 5, window_size)
            spo2 = np.random.normal(95, 1.5, window_size)
            accel = np.random.normal(0.02, 0.03, (window_size, 3))
            temp = np.random.normal(36.3, 0.12, window_size)
        elif label == 3:  # N3
            hr = np.random.normal(55, 4, window_size)
            spo2 = np.random.normal(94, 1.8, window_size)
            accel = np.random.normal(0.01, 0.02, (window_size, 3))
            temp = np.random.normal(36.2, 0.10, window_size)
        else:  # REM
            hr = np.random.normal(70, 7, window_size)
            spo2 = np.random.normal(95, 1.5, window_size)
            accel = np.random.normal(0.03, 0.04, (window_size, 3))
            temp = np.random.normal(36.3, 0.12, window_size)

        # Adicionar ruído e tendências
        t = np.linspace(0, 30, window_size)
        hr += 3 * np.sin(2 * np.pi * 0.25 * t) + np.random.normal(0, 1, window_size)
        spo2 += np.random.normal(0, 0.5, window_size)
        accel += np.random.normal(0, 0.01, (window_size, 3))
        temp += 0.05 * np.sin(2 * np.pi * 0.1 * t) + np.random.normal(0, 0.05, window_size)

        # Sinal PPG sintético baseado no HR
        ppg = np.zeros(window_size)
        for i, h in enumerate(hr):
            ppg[i] = np.sin(2 * np.pi * h / 60 * t[i]) + 0.5 * np.sin(4 * np.pi * h / 60 * t[i])
        ppg += np.random.normal(0, 0.3, window_size)

        window = np.column_stack([ppg, hr, spo2, accel, temp])
        data.append(window)
        labels.append(label)

    return np.array(data), np.array(labels)


def extract_features(X):
    """Extrai features estatísticas e espectrais para o XGBoost."""
    features = []
    for window in X:
        ppg = window[:, 0]
        hr = window[:, 1]
        spo2 = window[:, 2]
        accel_x = window[:, 3]
        accel_y = window[:, 4]
        accel_z = window[:, 5]
        temp = window[:, 6]

        f, pxx = welch(ppg, fs=FS, nperseg=128)

        feat = [
            np.mean(ppg), np.std(ppg), np.min(ppg), np.max(ppg),
            np.mean(hr), np.std(hr), np.min(hr), np.max(hr),
            np.mean(spo2), np.std(spo2), np.min(spo2), np.max(spo2),
            np.mean(accel_x), np.std(accel_x),
            np.mean(accel_y), np.std(accel_y),
            np.mean(accel_z), np.std(accel_z),
            np.mean(temp), np.std(temp), np.min(temp), np.max(temp),
            np.sum(pxx), np.max(pxx), np.argmax(pxx) if len(pxx) else 0,
            np.mean(pxx), np.std(pxx)
        ]
        features.append(feat)

    return np.array(features)


def build_cnn_lstm(input_shape, num_classes):
    """Constrói modelo CNN-LSTM para classificação de estágios do sono."""
    inputs = Input(shape=input_shape)

    x = Conv1D(64, 5, activation='relu', padding='same')(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.2)(x)

    x = Conv1D(128, 3, activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.2)(x)

    x = Bidirectional(LSTM(64, return_sequences=True))(x)
    x = Dropout(0.3)(x)
    x = LSTM(32)(x)
    x = Dropout(0.3)(x)

    x = Dense(64, activation='relu')(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def evaluate_model(y_true, y_pred, model_name, fold=None, is_regression=False):
    """Avalia o modelo e retorna métricas."""
    metrics = {}
    if not is_regression:
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro')
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted')
        metrics['kappa'] = cohen_kappa_score(y_true, y_pred)
        metrics['classification_report'] = classification_report(
            y_true, y_pred, target_names=STAGES, output_dict=True, zero_division=0)
    else:
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['r2'] = r2_score(y_true, y_pred)

    prefix = f"{model_name}_fold{fold}" if fold is not None else model_name
    print(f"\n=== Avaliação: {prefix} ===")
    if not is_regression:
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1 Macro: {metrics['f1_macro']:.4f}")
        print(f"Kappa: {metrics['kappa']:.4f}")
        print(classification_report(y_true, y_pred, target_names=STAGES, zero_division=0))
    else:
        print(f"MSE: {metrics['mse']:.4f}")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"R2: {metrics['r2']:.4f}")

    return metrics


def plot_confusion_matrix(y_true, y_pred, model_name, fold=None):
    """Plota e salva matriz de confusão."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=STAGES, yticklabels=STAGES)
    plt.xlabel('Predito')
    plt.ylabel('Real')
    title = f'Matriz de Confusão - {model_name}'
    if fold is not None:
        title += f' (Fold {fold})'
    plt.title(title)
    fname = f'{model_name}_confusion_matrix'
    if fold is not None:
        fname += f'_fold{fold}'
    fname += '.png'
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, fname), dpi=150)
    plt.close()


def main():
    print("=" * 60)
    print("Pipeline de Treinamento: CNN-LSTM + XGBoost (Dados Sintéticos)")
    print("=" * 60)

    # 1. Gerar dados sintéticos
    print("\n[1/6] Gerando dados sintéticos de wearables...")
    X, y = generate_synthetic_wearable_data()
    print(f"Formato dos dados: {X.shape} | Labels: {y.shape}")

    # 2. Extrair features para XGBoost
    print("\n[2/6] Extraindo features para XGBoost...")
    X_features = extract_features(X)
    print(f"Formato das features: {X_features.shape}")

    # Codificar labels
    le = LabelEncoder()
    y_cat = to_categorical(y, NUM_CLASSES)

    # 3. Validação cruzada estratificada
    print(f"\n[3/6] Iniciando validação cruzada com {N_SPLITS} folds...")
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    cnn_results = []
    xgb_results = []

    fold = 1
    for train_idx, val_idx in skf.split(X, y):
        print(f"\n--- Fold {fold}/{N_SPLITS} ---")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        y_train_cat, y_val_cat = y_cat[train_idx], y_cat[val_idx]

        X_train_feat, X_val_feat = X_features[train_idx], X_features[val_idx]

        # Normalizar features
        scaler = StandardScaler()
        X_train_feat_scaled = scaler.fit_transform(X_train_feat)
        X_val_feat_scaled = scaler.transform(X_val_feat)
        np.save(os.path.join(OUTPUT_DIR, f'scaler_fold{fold}.npy'), scaler)

        # --- Treinar CNN-LSTM ---
        print(f"Treinando CNN-LSTM no fold {fold}...")
        cnn_model = build_cnn_lstm((WINDOW_SIZE, 7), NUM_CLASSES)

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6),
            ModelCheckpoint(os.path.join(OUTPUT_DIR, f'cnn_lstm_best_fold{fold}.keras'),
                            monitor='val_loss', save_best_only=True)
        ]

        cnn_model.fit(X_train, y_train_cat,
                      validation_data=(X_val, y_val_cat),
                      epochs=EPOCHS, batch_size=BATCH_SIZE,
                      callbacks=callbacks, verbose=1)

        cnn_model.save(os.path.join(OUTPUT_DIR, f'cnn_lstm_final_fold{fold}.keras'))

        y_pred_cnn = np.argmax(cnn_model.predict(X_val, verbose=0), axis=1)
        cnn_metrics = evaluate_model(y_val, y_pred_cnn, 'CNN-LSTM', fold=fold)
        plot_confusion_matrix(y_val, y_pred_cnn, 'CNN-LSTM', fold=fold)
        cnn_results.append(cnn_metrics)

        # --- Treinar XGBoost ---
        print(f"Treinando XGBoost no fold {fold}...")
        xgb_model = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=NUM_CLASSES,
            eval_metric='mlogloss',
            max_depth=6,
            learning_rate=0.1,
            n_estimators=200,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            use_label_encoder=False
        )

        xgb_model.fit(X_train_feat_scaled, y_train,
                      eval_set=[(X_val_feat_scaled, y_val)],
                      verbose=False)

        xgb_model.save_model(os.path.join(OUTPUT_DIR, f'xgboost_fold{fold}.json'))

        y_pred_xgb = xgb_model.predict(X_val_feat_scaled)
        xgb_metrics = evaluate_model(y_val, y_pred_xgb, 'XGBoost', fold=fold)
        plot_confusion_matrix(y_val, y_pred_xgb, 'XGBoost', fold=fold)

        # Importância das features
        importance = xgb_model.feature_importances_
        np.save(os.path.join(OUTPUT_DIR, f'xgb_feature_importance_fold{fold}.npy'), importance)

        xgb_results.append(xgb_metrics)

        fold += 1

    # 4. Treinamento final com todo o dataset (referência)
    print("\n[4/6] Treinando modelos finais com todo o conjunto de dados...")
    X_train_final, X_test_final, y_train_final, y_test_final = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEED)
    y_train_final_cat = to_categorical(y_train_final, NUM_CLASSES)

    X_train_feat_final, X_test_feat_final = X_features[train_idx], X_features[val_idx]
    X_train_feat_final, X_test_feat_final = X_features[train_idx], X_features[val_idx]
    # Recalcular corretamente para o split final
    X_train_feat_final, X_test_feat_final, _, _ = train_test_split(
        X_features, y, test_size=0.15, stratify=y, random_state=SEED)

    scaler_final = StandardScaler()
    X_train_feat_final_scaled = scaler_final.fit_transform(X_train_feat_final)
    X_test_feat_final_scaled = scaler_final.transform(X_test_feat_final)
    np.save(os.path.join(OUTPUT_DIR, 'scaler_final.npy'), scaler_final)

    cnn_final = build_cnn_lstm((WINDOW_SIZE, 7), NUM_CLASSES)
    cnn_final.fit(X_train_final, y_train_final_cat,
                  epochs=EPOCHS, batch_size=BATCH_SIZE,
                  callbacks=[EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)],
                  verbose=1)
    cnn_final.save(os.path.join(OUTPUT_DIR, 'cnn_lstm_final.keras'))

    y_pred_cnn_final = np.argmax(cnn_final.predict(X_test_final, verbose=0), axis=1)
    cnn_final_metrics = evaluate_model(y_test_final, y_pred_cnn_final, 'CNN-LSTM Final')
    plot_confusion_matrix(y_test_final, y_pred_cnn_final, 'CNN-LSTM_Final')

    xgb_final = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=NUM_CLASSES,
        eval_metric='mlogloss',
        max_depth=6,
        learning_rate=0.1,
        n_estimators=200,
        random_state=SEED,
        n_jobs=-1,
        use_label_encoder=False
    )
    xgb_final.fit(X_train_feat_final_scaled, y_train_final)
    xgb_final.save_model(os.path.join(OUTPUT_DIR, 'xgboost_final.json'))

    y_pred_xgb_final = xgb_final.predict(X_test_feat_final_scaled)
    xgb_final_metrics = evaluate_model(y_test_final, y_pred_xgb_final, 'XGBoost Final')
    plot_confusion_matrix(y_test_final, y_pred_xgb_final, 'XGBoost_Final')

    # 5. Gerar relatório de desempenho
    print("\n[5/6] Gerando relatório de desempenho...")

    def aggregate_results(results):
        acc = [r['accuracy'] for r in results]
        f1 = [r['f1_macro'] for r in results]
        kappa = [r['kappa'] for r in results]
        return {
            'accuracy_mean': float(np.mean(acc)),
            'accuracy_std': float(np.std(acc)),
            'f1_macro_mean': float(np.mean(f1)),
            'f1_macro_std': float(np.std(f1)),
            'kappa_mean': float(np.mean(kappa)),
            'kappa_std': float(np.std(kappa)),
            'folds': results
        }

    report = {
        'configuracao': {
            'fs': FS,
            'window_size': WINDOW_SIZE,
            'n_windows': N_WINDOWS,
            'num_classes': NUM_CLASSES,
            'n_splits': N_SPLITS,
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'stages': STAGES
        },
        'cnn_lstm_cv': aggregate_results(cnn_results),
        'xgboost_cv': aggregate_results(xgb_results),
        'cnn_lstm_final': cnn_final_metrics,
        'xgboost_final': xgb_final_metrics
    }

    with open(os.path.join(REPORT_DIR, 'relatorio_desempenho.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Resumo em texto
    with open(os.path.join(REPORT_DIR, 'relatorio_desempenho.txt'), 'w', encoding='utf-8') as f:
        f.write("RELATÓRIO DE DESEMPENHO - TREINAMENTO DE MODELOS\n")
        f.write("=" * 60 + "\n\n")
        f.write("CNN-LSTM (Validação Cruzada)\n")
        f.write(f"  Accuracy: {report['cnn_lstm_cv']['accuracy_mean']:.4f} ± "
                f"{report['cnn_lstm_cv']['accuracy_std']:.4f}\n")
        f.write(f"  F1 Macro: {report['cnn_lstm_cv']['f1_macro_mean']:.4f} ± "
                f"{report['cnn_lstm_cv']['f1_macro_std']:.4f}\n")
        f.write(f"  Kappa: {report['cnn_lstm_cv']['kappa_mean']:.4f} ± "
                f"{report['cnn_lstm_cv']['kappa_std']:.4f}\n\n")
        f.write("XGBoost (Validação Cruzada)\n")
        f.write(f"  Accuracy: {report['xgboost_cv']['accuracy_mean']:.4f} ± "
                f"{report['xgboost_cv']['accuracy_std']:.4f}\n")
        f.write(f"  F1 Macro: {report['xgboost_cv']['f1_macro_mean']:.4f} ± "
                f"{report['xgboost_cv']['f1_macro_std']:.4f}\n")
        f.write(f"  Kappa: {report['xgboost_cv']['kappa_mean']:.4f} ± "
                f"{report['xgboost_cv']['kappa_std']:.4f}\n\n")
        f.write("CNN-LSTM (Final)\n")
        f.write(f"  Accuracy: {report['cnn_lstm_final']['accuracy']:.4f}\n")
        f.write(f"  F1 Macro: {report['cnn_lstm_final']['f1_macro']:.4f}\n\n")
        f.write("XGBoost (Final)\n")
        f.write(f"  Accuracy: {report['xgboost_final']['accuracy']:.4f}\n")
        f.write(f"  F1 Macro: {report['xgboost_final']['f1_macro']:.4f}\n")

    print("\n[6/6] Treinamento finalizado com sucesso!")
    print(f"Modelos salvos em: {os.path.abspath(OUTPUT_DIR)}")
    print(f"Relatórios salvos em: {os.path.abspath(REPORT_DIR)}")


if __name__ == '__main__':
    main()