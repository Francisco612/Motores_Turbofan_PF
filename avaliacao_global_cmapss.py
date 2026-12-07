import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Conv1D, GlobalAveragePooling1D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

DATA_DIR = 'data'
SUBCONJUNTOS = ['FD001', 'FD002', 'FD003', 'FD004']
WINDOW_SIZE = 30
RUL_CLIP = 125

index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = [f's_{i}' for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names


def preparar_dados(fd_name, window_size=30, rul_clip=125):
    train = pd.read_csv(f'{DATA_DIR}/train_{fd_name}.txt', sep=r'\s+', header=None, names=col_names)
    test = pd.read_csv(f'{DATA_DIR}/test_{fd_name}.txt', sep=r'\s+', header=None, names=col_names)
    y_test = pd.read_csv(f'{DATA_DIR}/RUL_{fd_name}.txt', sep=r'\s+', header=None, names=['RUL'])['RUL'].values

    assert train.isnull().sum().sum() == 0, f"Valores nulos em train_{fd_name}"
    assert test.isnull().sum().sum() == 0, f"Valores nulos em test_{fd_name}"

    max_c = train.groupby('unit_nr')['time_cycles'].max().reset_index()
    max_c.columns = ['unit_nr', 'max_cycle']
    train = train.merge(max_c, on='unit_nr', how='left')
    train['RUL'] = (train['max_cycle'] - train['time_cycles']).clip(upper=rul_clip)
    train.drop(columns=['max_cycle'], inplace=True)

    sensores_validos = [s for s in sensor_names if train[s].std() > 1e-5]
    train[sensores_validos] = train[sensores_validos].astype('float64')
    test[sensores_validos] = test[sensores_validos].astype('float64')

    n_regimes = 6 if fd_name in ['FD002', 'FD004'] else 1
    kmeans = KMeans(n_clusters=n_regimes, random_state=42, n_init=10)
    train['regime'] = kmeans.fit_predict(train[setting_names])
    test['regime'] = kmeans.predict(test[setting_names])

    scalers_por_regime = {}
    for r in range(n_regimes):
        scaler = MinMaxScaler()
        mask_tr = train['regime'] == r
        mask_te = test['regime'] == r
        if mask_tr.sum() > 0:
            train.loc[mask_tr, sensores_validos] = scaler.fit_transform(train.loc[mask_tr, sensores_validos])
            scalers_por_regime[r] = scaler
            if mask_te.sum() > 0:
                test.loc[mask_te, sensores_validos] = scaler.transform(test.loc[mask_te, sensores_validos])

    # Guardar pacote de pré-processamento para o Streamlit
    os.makedirs('models', exist_ok=True)
    joblib.dump({
        'kmeans': kmeans,
        'scalers': scalers_por_regime,
        'sensores_validos': sensores_validos,
        'n_regimes': n_regimes
    }, f'models/prep_{fd_name}.pkl')

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, val_idx = next(gss.split(train, groups=train['unit_nr']))
    df_tr, df_val = train.iloc[tr_idx], train.iloc[val_idx]

    def criar_janelas(df):
        X, y = [], []
        for _, g in df.groupby('unit_nr'):
            d = g[sensores_validos].values
            r = g['RUL'].values
            for i in range(len(g) - window_size + 1):
                X.append(d[i : i + window_size])
                y.append(r[i + window_size - 1])
        return np.array(X), np.array(y)

    X_train, y_train = criar_janelas(df_tr)
    X_val, y_val = criar_janelas(df_val)

    X_test = []
    for _, g in test.groupby('unit_nr'):
        d = g[sensores_validos].values
        if len(d) >= window_size:
            X_test.append(d[-window_size:])
        else:
            pad = np.repeat(d[0:1], window_size - len(d), axis=0)
            X_test.append(np.vstack([pad, d]))
    X_test = np.array(X_test)

    return X_train, y_train, X_val, y_val, X_test, y_test, len(sensores_validos)


def treinar_e_avaliar_todos():
    resultados = []

    for fd in SUBCONJUNTOS:
        if not os.path.exists(f'{DATA_DIR}/train_{fd}.txt'):
            print(f"[AVISO] Ficheiros de {fd} não encontrados em '{DATA_DIR}/'. A saltar...")
            continue

        print(f"\n{'='*60}\nA PROCESSAR SUBCONJUNTO: {fd}\n{'='*60}")
        X_tr, y_tr, X_vl, y_vl, X_te, y_te, n_feats = preparar_dados(fd, WINDOW_SIZE, RUL_CLIP)
        print(f"Sensores ativos: {n_feats} | Janelas treino: {len(X_tr)} | Motores teste: {len(X_te)}")

        X_tr_2d = X_tr.reshape(X_tr.shape[0], -1)
        X_vl_2d = X_vl.reshape(X_vl.shape[0], -1)
        X_te_2d = X_te.reshape(X_te.shape[0], -1)

        early_stop = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)

        # 1. Random Forest
        t0 = time.time()
        rf = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
        rf.fit(X_tr_2d, y_tr)
        t_rf = time.time() - t0
        pred_rf = rf.predict(X_te_2d)
        resultados.append({
            'Subconjunto': fd, 'Modelo': 'Random Forest',
            'MAE': round(mean_absolute_error(y_te, pred_rf), 2),
            'RMSE': round(root_mean_squared_error(y_te, pred_rf), 2),
            'R2': round(r2_score(y_te, pred_rf), 3),
            'Tempo (s)': round(t_rf, 2)
        })

        # 2. MLP
        tf.random.set_seed(42)
        mlp = Sequential([
            Dense(128, activation='relu', input_shape=(X_tr_2d.shape[1],)),
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dense(1)
        ])
        mlp.compile(optimizer='adam', loss='mse')
        t0 = time.time()
        mlp.fit(X_tr_2d, y_tr, validation_data=(X_vl_2d, y_vl), epochs=50, batch_size=64, callbacks=[early_stop], verbose=0)
        t_mlp = time.time() - t0
        pred_mlp = mlp.predict(X_te_2d, verbose=0).flatten()
        resultados.append({
            'Subconjunto': fd, 'Modelo': 'MLP',
            'MAE': round(mean_absolute_error(y_te, pred_mlp), 2),
            'RMSE': round(root_mean_squared_error(y_te, pred_mlp), 2),
            'R2': round(r2_score(y_te, pred_mlp), 3),
            'Tempo (s)': round(t_mlp, 2)
        })

        # 3. 1D-CNN
        tf.random.set_seed(42)
        cnn = Sequential([
            Conv1D(64, kernel_size=3, activation='relu', input_shape=(WINDOW_SIZE, n_feats)),
            Conv1D(32, kernel_size=3, activation='relu'),
            GlobalAveragePooling1D(),
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(1)
        ])
        cnn.compile(optimizer='adam', loss='mse')
        t0 = time.time()
        cnn.fit(X_tr, y_tr, validation_data=(X_vl, y_vl), epochs=50, batch_size=64, callbacks=[early_stop], verbose=0)
        t_cnn = time.time() - t0
        pred_cnn = cnn.predict(X_te, verbose=0).flatten()
        resultados.append({
            'Subconjunto': fd, 'Modelo': '1D-CNN',
            'MAE': round(mean_absolute_error(y_te, pred_cnn), 2),
            'RMSE': round(root_mean_squared_error(y_te, pred_cnn), 2),
            'R2': round(r2_score(y_te, pred_cnn), 3),
            'Tempo (s)': round(t_cnn, 2)
        })

        # 4. LSTM
        tf.random.set_seed(42)
        lstm = Sequential([
            LSTM(64, return_sequences=True, input_shape=(WINDOW_SIZE, n_feats)),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        lstm.compile(optimizer='adam', loss='mse')
        t0 = time.time()
        lstm.fit(X_tr, y_tr, validation_data=(X_vl, y_vl), epochs=50, batch_size=64, callbacks=[early_stop], verbose=0)
        t_lstm = time.time() - t0
        pred_lstm = lstm.predict(X_te, verbose=0).flatten()
        resultados.append({
            'Subconjunto': fd, 'Modelo': 'LSTM',
            'MAE': round(mean_absolute_error(y_te, pred_lstm), 2),
            'RMSE': round(root_mean_squared_error(y_te, pred_lstm), 2),
            'R2': round(r2_score(y_te, pred_lstm), 3),
            'Tempo (s)': round(t_lstm, 2)
        })

        # Guardar os 3 modelos de Deep Learning
        lstm.save(f'models/lstm_{fd}.keras')
        mlp.save(f'models/mlp_{fd}.keras')
        cnn.save(f'models/cnn_{fd}.keras')

    df_res = pd.DataFrame(resultados)
    print("\n\n" + "="*65)
    print("TABELA COMPARATIVA GLOBAL (TODOS OS SUBCONJUNTOS C-MAPSS)")
    print("="*65)
    print(df_res.to_string(index=False))

    df_res.to_csv('resultados_globais_cmapss.csv', index=False)

    if not df_res.empty:
        pivot_rmse = df_res.pivot(index='Subconjunto', columns='Modelo', values='RMSE')
        pivot_rmse.plot(kind='bar', figsize=(10, 5), width=0.75)
        plt.title('Comparação de RMSE por Subconjunto C-MAPSS e Arquitetura')
        plt.ylabel('RMSE (Ciclos)')
        plt.xlabel('Subconjunto')
        plt.xticks(rotation=0)
        plt.grid(axis='y', alpha=0.3)
        plt.legend(title='Modelo')
        plt.tight_layout()
        plt.savefig('comparacao_global_rmse.png', dpi=300)


if __name__ == '__main__':
    treinar_e_avaliar_todos()