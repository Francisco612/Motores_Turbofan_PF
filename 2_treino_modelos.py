import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv1D, GlobalAveragePooling1D, LSTM
from tensorflow.keras.callbacks import EarlyStopping

os.makedirs('models', exist_ok=True)
tf.random.set_seed(42)
np.random.seed(42)

# --- 1. CARREGAMENTO E LIMPEZA ---
index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = [f's_{i}' for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

train = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=col_names)
test = pd.read_csv('data/test_FD001.txt', sep=r'\s+', header=None, names=col_names)
y_test = pd.read_csv('data/RUL_FD001.txt', sep=r'\s+', header=None, names=['RUL'])['RUL'].values

# Calcular RUL com clipping a 125
max_cycles = train.groupby('unit_nr')['time_cycles'].max().reset_index()
max_cycles.columns = ['unit_nr', 'max_cycle']
train = train.merge(max_cycles, on='unit_nr', how='left')
train['RUL'] = (train['max_cycle'] - train['time_cycles']).clip(upper=125)
train.drop('max_cycle', axis=1, inplace=True)

# Colunas informativas (removendo as constantes do FD001)
drop_cols = ['setting_1', 'setting_2', 'setting_3', 's_1', 's_5', 's_6', 's_10', 's_16', 's_18', 's_19']
features = [c for c in setting_names + sensor_names if c not in drop_cols]

# --- 2. SEPARAÇÃO POR MOTOR (SEM DATA LEAKAGE) ---
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, val_idx = next(gss.split(train, train['RUL'], groups=train['unit_nr']))

df_train = train.iloc[train_idx].copy()
df_val = train.iloc[val_idx].copy()

# Normalização ajustada APENAS no treino
scaler = MinMaxScaler()
df_train[features] = scaler.fit_transform(df_train[features])
df_val[features] = scaler.transform(df_val[features])
test[features] = scaler.transform(test[features])

joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(features, 'models/features.pkl')

# --- 3. FUNÇÃO PARA CRIAR JANELAS TEMPORAIS (3D) ---
WINDOW_SIZE = 30

def criar_janelas_treino(df, window_size, feature_cols):
    X, y = [], []
    for unit_id, group in df.groupby('unit_nr'):
        data_array = group[feature_cols].values
        rul_array = group['RUL'].values
        for i in range(len(group) - window_size + 1):
            X.append(data_array[i : i + window_size])
            y.append(rul_array[i + window_size - 1])
    return np.array(X), np.array(y)

def criar_janelas_teste(df, window_size, feature_cols):
    # No teste, extraímos apenas a ÚLTIMA janela de cada motor
    X = []
    for unit_id, group in df.groupby('unit_nr'):
        data_array = group[feature_cols].values
        X.append(data_array[-window_size:])
    return np.array(X)

X_train_seq, y_train_seq = criar_janelas_treino(df_train, WINDOW_SIZE, features)
X_val_seq, y_val_seq = criar_janelas_treino(df_val, WINDOW_SIZE, features)
X_test_seq = criar_janelas_teste(test, WINDOW_SIZE, features)

# Para modelos tabulares (Baseline e MLP), usamos o último ponto da janela ou achatamos a janela
X_train_flat = X_train_seq.reshape(X_train_seq.shape[0], -1)
X_val_flat = X_val_seq.reshape(X_val_seq.shape[0], -1)
X_test_flat = X_test_seq.reshape(X_test_seq.shape[0], -1)

resultados = []

def avaliar_modelo(nome, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    resultados.append({'Modelo': nome, 'MAE': round(mae, 2), 'RMSE': round(rmse, 2), 'R2': round(r2, 3)})
    print(f"[{nome}] Teste -> MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.3f}")

early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)

# --- MODELO 0: BASELINE (Random Forest) ---
rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train_flat, y_train_seq)
avaliar_modelo("Baseline (Random Forest)", y_test, rf.predict(X_test_flat))

# --- MODELO 1: MLP (Multilayer Perceptron) ---
mlp = Sequential([
    Dense(128, activation='relu', input_shape=(X_train_flat.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(1)
])
mlp.compile(optimizer='adam', loss='mse')
mlp.fit(X_train_flat, y_train_seq, validation_data=(X_val_flat, y_val_seq),
        epochs=50, batch_size=64, callbacks=[early_stop], verbose=0)
mlp.save('models/mlp_model.keras')
avaliar_modelo("MLP", y_test, mlp.predict(X_test_flat, verbose=0).flatten())

# --- MODELO 2: 1D-CNN ---
cnn = Sequential([
    Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(WINDOW_SIZE, len(features))),
    Conv1D(filters=32, kernel_size=3, activation='relu'),
    GlobalAveragePooling1D(),
    Dense(32, activation='relu'),
    Dense(1)
])
cnn.compile(optimizer='adam', loss='mse')
cnn.fit(X_train_seq, y_train_seq, validation_data=(X_val_seq, y_val_seq),
        epochs=50, batch_size=64, callbacks=[early_stop], verbose=0)
cnn.save('models/cnn_model.keras')
avaliar_modelo("1D-CNN", y_test, cnn.predict(X_test_seq, verbose=0).flatten())

# --- MODELO 3: LSTM ---
lstm = Sequential([
    LSTM(64, return_sequences=True, input_shape=(WINDOW_SIZE, len(features))),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dense(16, activation='relu'),
    Dense(1)
])
lstm.compile(optimizer='adam', loss='mse')
lstm.fit(X_train_seq, y_train_seq, validation_data=(X_val_seq, y_val_seq),
         epochs=50, batch_size=64, callbacks=[early_stop], verbose=0)
lstm.save('models/lstm_model.keras')
avaliar_modelo("LSTM", y_test, lstm.predict(X_test_seq, verbose=0).flatten())

print("\n--- TABELA COMPARATIVA FINAL ---")
print(pd.DataFrame(resultados).to_string(index=False))