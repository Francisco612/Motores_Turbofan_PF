import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

# Carregar dados e melhor modelo (LSTM)
scaler = joblib.load('models/scaler.pkl')
features = joblib.load('models/features.pkl')
lstm = tf.keras.models.load_model('models/lstm_model.keras', compile=False)

index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = [f's_{i}' for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

test = pd.read_csv('data/test_FD001.txt', sep=r'\s+', header=None, names=col_names)
y_test = pd.read_csv('data/RUL_FD001.txt', sep=r'\s+', header=None, names=['RUL'])['RUL'].values

test[features] = scaler.transform(test[features])

WINDOW_SIZE = 30
X_test_seq = np.array([group[features].values[-WINDOW_SIZE:] for _, group in test.groupby('unit_nr')])
y_pred = lstm.predict(X_test_seq, verbose=0).flatten()

# Calcular erros (Previsto - Real)
# Positivo = Sobrestimativa (Perigoso: diz que dura mais do que na realidade)
# Negativo = Subestimativa (Conservador: manda para manutenção mais cedo)
erros = y_pred - y_test

print(f"Motores onde a RUL foi sobrestimada (Erro > 0): {np.sum(erros > 0)} em {len(erros)}")
print(f"Motores onde a RUL foi subestimada (Erro <= 0): {np.sum(erros <= 0)} em {len(erros)}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfico 1: RUL Real vs RUL Prevista
axes[0].scatter(y_test, y_pred, alpha=0.7, color='royalblue', edgecolors='k')
axes[0].plot([0, 145], [0, 145], 'r--', lw=2, label='Previsão Ideal (y = x)')
axes[0].set_title('RUL Real vs. RUL Prevista (LSTM - FD001)')
axes[0].set_xlabel('RUL Real (ciclos)')
axes[0].set_ylabel('RUL Prevista (ciclos)')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Gráfico 2: Erro de Previsão em função da RUL Real
axes[1].scatter(y_test, erros, alpha=0.7, color='darkorange', edgecolors='k')
axes[1].axhline(0, color='black', linestyle='--', lw=1.5)
axes[1].fill_between([0, 145], 0, 60, color='red', alpha=0.08, label='Zona de Risco (Sobrestimativa)')
axes[1].fill_between([0, 145], -60, 0, color='green', alpha=0.08, label='Zona Conservadora (Subestimativa)')
axes[1].set_title('Distribuição do Erro vs. Ciclos Restantes')
axes[1].set_xlabel('RUL Real (ciclos)')
axes[1].set_ylabel('Erro (Previsto - Real)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analise_erros_lstm.png', dpi=300)
plt.show()