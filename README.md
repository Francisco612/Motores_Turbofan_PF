# Manutenção Preditiva em Motores Turbofan: Estimação de RUL com Aprendizagem Profunda

Este repositório contém o desenvolvimento de uma solução de manutenção preditiva aplicada ao conjunto de dados de referência **NASA C-MAPSS** (*Commercial Modular Aero-Propulsion System Simulation*). O objetivo principal consiste na estimação da Vida Útil Remanescente (**RUL** — *Remaining Useful Life*) de motores aeronáuticos turbofan com base em séries temporais multivariadas provenientes de sensores operacionais.

## Arquitetura do Repositório

```text
ProjetoFinal/
├── data/                           # Ficheiros originais do benchmark NASA C-MAPSS (FD001 a FD004)
├── models/                         # Artefactos serializados (modelos .keras e pré-processamento .pkl)
├── avaliacao_global_cmapss.py      # Pipeline completo de treino, validação e avaliação comparativa (FD001-FD004)
├── app_prototipo.py                # Aplicação interativa de suporte à decisão desenvolvida em Streamlit
├── resultados_globais_cmapss.csv   # Métricas consolidadas de desempenho (MAE, RMSE, R2 e tempo de treino)
├── comparacao_global_rmse.png      # Gráfico comparativo do erro RMSE por subconjunto e arquitetura
├── requirements.txt                # Dependências Python necessárias para reprodutibilidade
└── README.md                       # Documentação técnica e instruções de execução
```

## Metodologia Implementada

1. **Análise Exploratória e Integridade de Dados:**
   * Verificação de ausência de valores omissos (`NaN`) nos conjuntos de treino, teste e referência.
   * Remoção dinâmica de sensores sem variância informativa (desvio-padrão nulo), retendo 14 sensores relevantes nos subconjuntos de regime único (`FD001` e `FD003`) e adaptando-se automaticamente aos restantes.

2. **Pré-processamento e Engenharia de Atributos:**
   * **RUL Clipping:** Limitação do alvo linear de degradação a um patamar máximo de **125 ciclos**, mitigando o ruído associado à fase inicial saudável do motor e alinhando o alvo com o início físico da degradação observada nos sensores.
   * **Normalização Condicionada ao Regime Operacional:** Utilização de agrupamento *K-Means* sobre as variáveis operacionais (`setting_1`, `setting_2`, `setting_3`) para identificar os regimes de voo ($k=1$ para `FD001`/`FD003`; $k=6$ para `FD002`/`FD004`), aplicando um `MinMaxScaler` independente dentro de cada regime.
   * **Prevenção de Data Leakage:** Divisão entre treino (80%) e validação (20%) efetuada ao nível da unidade do motor (`GroupShuffleSplit`), garantindo que todas as leituras de um mesmo motor pertencem exclusivamente a um dos conjuntos.
   * **Janelas Deslizantes:** Construção de sequências temporais de **30 ciclos** (`WINDOW_SIZE = 30`), com aplicação de *padding* inicial apenas nas trajetórias de teste com histórico inferior a 30 ciclos.

3. **Modelação e Avaliação Comparativa:**
   * **Random Forest Regressor (Baseline):** Modelo clássico de referência aplicado sobre representações tabulares achatadas.
   * **MLP (*Multilayer Perceptron*):** Rede neuronal totalmente ligada para avaliação de relações não lineares sem preservação explícita da ordem sequencial.
   * **1D-CNN (*1D Convolutional Neural Network*):** Arquitetura convolucional unidimensional para extração de padrões locais ao longo do eixo temporal.
   * **LSTM (*Long Short-Term Memory*):** Rede recorrente projetada para capturar dependências temporais de longo prazo e a natureza cumulativa da degradação mecânica.

## Requisitos e Instalação

Recomenda-se a utilização de um ambiente virtual Python (Python 3.10 ou superior).

1. **Clonar o repositório:**
   ```bash
   git clone <URL_DO_REPOSITORIO>
   cd ProjetoFinal
   ```

2. **Criar e ativar o ambiente virtual:**
   * Em Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   * Em Linux / macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

## Instruções de Execução

### 1. Treino e Avaliação Global (FD001 a FD004)
Para executar o pipeline completo de pré-processamento, treino dos quatro modelos, exportação das métricas para CSV e serialização dos modelos treinados na diretoria `models/`:

```bash
python avaliacao_global_cmapss.py
```

### 2. Protótipo Interativo de Suporte à Decisão
Após garantir que os modelos e artefactos de pré-processamento se encontram na pasta `models/`, iniciar a interface web em Streamlit:

```bash
streamlit run app_prototipo.py
```

A aplicação ficará acessível no navegador através do endereço local indicado no terminal (por omissão, `http://localhost:8501`), permitindo selecionar o subconjunto (`FD001` a `FD004`), o identificador do motor de teste e a arquitetura neuronal (`LSTM`, `MLP` ou `1D-CNN`) para inspeção da RUL prevista e da evolução normalizada dos sensores.