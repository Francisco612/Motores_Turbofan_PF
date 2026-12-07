import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

st.set_page_config(page_title="Manutenção Preditiva - Turbofan RUL", layout="wide")

st.title("Previsão de Vida Útil Remanescente (RUL) - Motores Turbofan")
st.markdown("Protótipo de suporte à decisão baseado no dataset **NASA C-MAPSS (FD001 – FD004)**.")

@st.cache_resource
def carregar_subconjunto(fd_name):
    import tensorflow as tf

    prep = joblib.load(f'models/prep_{fd_name}.pkl')
    lstm = tf.keras.models.load_model(f'models/lstm_{fd_name}.keras', compile=False)
    mlp = tf.keras.models.load_model(f'models/mlp_{fd_name}.keras', compile=False)
    cnn = tf.keras.models.load_model(f'models/cnn_{fd_name}.keras', compile=False)

    index_names = ['unit_nr', 'time_cycles']
    setting_names = ['setting_1', 'setting_2', 'setting_3']
    sensor_names = [f's_{i}' for i in range(1, 22)]
    col_names = index_names + setting_names + sensor_names

    test = pd.read_csv(f'data/test_{fd_name}.txt', sep=r'\s+', header=None, names=col_names)
    y_test = pd.read_csv(f'data/RUL_{fd_name}.txt', sep=r'\s+', header=None, names=['RUL'])
    return prep, lstm, mlp, cnn, test, y_test

# Barra lateral: Seleção de Subconjunto, Motor e Modelo
st.sidebar.header("Configuração da Análise")
subconjuntos_disp = [fd for fd in ['FD001', 'FD002', 'FD003', 'FD004'] if os.path.exists(f'models/prep_{fd}.pkl')]

if not subconjuntos_disp:
    st.error("Nenhum modelo encontrado. Execute primeiro 'python avaliacao_global_cmapss.py'.")
    st.stop()

fd_escolhido = st.sidebar.selectbox("Subconjunto C-MAPSS:", subconjuntos_disp)

with st.spinner(f"A carregar modelos e dados de {fd_escolhido}..."):
    prep, lstm, mlp, cnn, test_df, y_test_df = carregar_subconjunto(fd_escolhido)

motor_id = st.sidebar.selectbox("Selecionar Motor de Teste (ID):", test_df['unit_nr'].unique())
modelo_escolhido = st.sidebar.radio("Modelo de Aprendizagem Profunda:", ["LSTM", "MLP", "1D-CNN"])

# Pré-processar dados do motor selecionado usando o K-Means e Scalers respetivos
dados_motor = test_df[test_df['unit_nr'] == motor_id].copy()
rul_real = y_test_df.iloc[motor_id - 1]['RUL']

sensores_validos = prep['sensores_validos']
dados_norm_df = dados_motor.copy()
dados_norm_df[sensores_validos] = dados_norm_df[sensores_validos].astype('float64')
dados_norm_df['regime'] = prep['kmeans'].predict(dados_norm_df[['setting_1', 'setting_2', 'setting_3']])

for r, scaler in prep['scalers'].items():
    mask = dados_norm_df['regime'] == r
    if mask.sum() > 0:
        dados_norm_df.loc[mask, sensores_validos] = scaler.transform(dados_norm_df.loc[mask, sensores_validos])

# Construir última janela de 30 ciclos (com padding inicial se histórico < 30)
WINDOW_SIZE = 30
seq = dados_norm_df[sensores_validos].values
if len(seq) >= WINDOW_SIZE:
    janela = seq[-WINDOW_SIZE:]
else:
    pad = np.repeat(seq[0:1], WINDOW_SIZE - len(seq), axis=0)
    janela = np.vstack([pad, seq])

janela_3d = np.expand_dims(janela, axis=0)

if modelo_escolhido == "LSTM":
    rul_prevista = float(lstm(janela_3d, training=False).numpy()[0][0])
elif modelo_escolhido == "MLP":
    rul_prevista = float(mlp(janela_3d.reshape(1, -1), training=False).numpy()[0][0])
else:
    rul_prevista = float(cnn(janela_3d, training=False).numpy()[0][0])

# --- 1. MÉTRICAS PRINCIPAIS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Ciclos Registados", f"{len(dados_motor)} ciclos")
col2.metric("RUL Prevista", f"{rul_prevista:.1f} ciclos")
col3.metric("RUL Real (Referência)", f"{rul_real} ciclos")
erro = rul_prevista - rul_real
col4.metric("Erro de Previsão", f"{erro:+.1f} ciclos", delta_color="inverse")

if rul_prevista <= 25:
    st.error("ALERTA CRÍTICO: Motor próximo do limite de falha. Agendar manutenção imediata.")
elif rul_prevista <= 60:
    st.warning("AVISO: Degradação moderada detetada. Planear intervenção preventiva.")
else:
    st.success("ESTADO NORMAL: Motor a operar dentro dos parâmetros esperados.")

# --- 2. VISUALIZAÇÃO DOS SENSORES ---
st.subheader(f"Evolução Temporal dos Sensores Normalizados ({fd_escolhido})")
default_sensores = [s for s in ['s_2', 's_4', 's_11', 's_15'] if s in sensores_validos]
sensores_plot = st.multiselect("Escolha os sensores:", options=sensores_validos, default=default_sensores)

if sensores_plot:
    fig, ax = plt.subplots(figsize=(10, 4))
    for s in sensores_plot:
        ax.plot(dados_norm_df['time_cycles'], dados_norm_df[s], label=s)
    if len(dados_motor) > WINDOW_SIZE:
        ax.axvline(x=len(dados_motor) - WINDOW_SIZE, color='red', linestyle='--', label='Início Janela Análise (30 ciclos)')
    ax.set_xlabel("Ciclo de Funcionamento")
    ax.set_ylabel("Valor Normalizado por Regime (0-1)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

# --- 3. TABELA DE RESULTADOS GLOBAIS (SE EXISTIR) ---
if os.path.exists('resultados_globais_cmapss.csv'):
    with st.expander("Ver Tabela Comparativa Global (FD001 – FD004)"):
        st.dataframe(pd.read_csv('resultados_globais_cmapss.csv'), use_container_width=True)