import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Definir nomes das colunas segundo a documentação do C-MAPSS
index_names = ['unit_nr', 'time_cycles']
setting_names = ['setting_1', 'setting_2', 'setting_3']
sensor_names = [f's_{i}' for i in range(1, 22)]
col_names = index_names + setting_names + sensor_names

# 2. Carregar os dados (ajusta o caminho se necessário)
train = pd.read_csv('data/train_FD001.txt', sep=r'\s+', header=None, names=col_names)
test = pd.read_csv('data/test_FD001.txt', sep=r'\s+', header=None, names=col_names)
y_test = pd.read_csv('data/RUL_FD001.txt', sep=r'\s+', header=None, names=['RUL'])

print(f"Motores no treino: {train['unit_nr'].nunique()} | Total linhas: {len(train)}")
print(f"Motores no teste: {test['unit_nr'].nunique()} | Total linhas: {len(test)}")
print(f"Ciclo mínimo no teste: {test.groupby('unit_nr')['time_cycles'].max().min()}")

# 3. Calcular RUL no treino (max_cycle - time_cycles)
max_cycles = train.groupby('unit_nr')['time_cycles'].max().reset_index()
max_cycles.columns = ['unit_nr', 'max_cycle']
train = train.merge(max_cycles, on='unit_nr', how='left')
train['RUL'] = train['max_cycle'] - train['time_cycles']
train.drop('max_cycle', axis=1, inplace=True)

# RUL Clipping (teto máximo de 125 ciclos - fundamental para evitar ruído inicial)
train['RUL_clipped'] = train['RUL'].clip(upper=125)

# 4. Identificar colunas constantes ou quase constantes (desvio padrão muito baixo)
stats = train[setting_names + sensor_names].describe().T
const_cols = stats[stats['std'] < 1e-4].index.tolist()
print("\nColunas constantes/pouco informativas a remover:", const_cols)

# 5. Gráfico 1: Distribuição da duração das trajetórias de treino
plt.figure(figsize=(8, 4))
sns.histplot(max_cycles['max_cycle'], bins=20, kde=True, color='steelblue')
plt.title('Distribuição da Duração das Trajetórias até à Falha (FD001)')
plt.xlabel('Número de Ciclos')
plt.ylabel('Número de Motores')
plt.tight_layout()
plt.savefig('distribuicao_ciclos.png')
plt.show()

# 6. Gráfico 2: Evolução de sensores relevantes ao longo da RUL (Motores 1 a 5)
sensores_interessantes = ['s_2', 's_4', 's_7', 's_11', 's_12', 's_15']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for idx, sensor in enumerate(sensores_interessantes):
    for motor in range(1, 6):
        df_m = train[train['unit_nr'] == motor]
        axes[idx].plot(df_m['RUL'], df_m[sensor], label=f'Motor {motor}', alpha=0.8)
    axes[idx].set_title(f'Evolução do Sensor {sensor}')
    axes[idx].set_xlabel('RUL (Ciclos restantes)')
    axes[idx].invert_xaxis() # RUL vai diminuindo até 0 (falha)
    axes[idx].grid(True, alpha=0.3)

axes[0].legend()
plt.tight_layout()
plt.savefig('evolucao_sensores.png')
plt.show()