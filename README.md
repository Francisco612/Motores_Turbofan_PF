# Manutenção Preditiva em Motores Turbofan: Estimação de RUL com Aprendizagem Profunda

**Unidade Curricular:** Redes Neuronais e Aprendizagem Profunda (2026/2027)  
**Curso:** Licenciatura em Inteligência Artificial e Ciência de Dados — Universidade da Beira Interior  
**Fonte dos Dados:** NASA Prognostics Center of Excellence — *Commercial Modular Aero-Propulsion System Simulation* (C-MAPSS)

Este repositório contém o desenvolvimento completo de uma solução de manutenção preditiva aplicada aos quatro subconjuntos do benchmark **NASA C-MAPSS** (`FD001`, `FD002`, `FD003` e `FD004`). O objetivo consiste na estimação da Vida Útil Remanescente (**RUL** — *Remaining Useful Life*) de motores aeronáuticos turbofan a partir de séries temporais multivariadas recolhidas por sensores operacionais.

## Arquitetura do Repositório

```
ProjetoFinal/
├── data/                                   # Ficheiros originais do benchmark NASA C-MAPSS (FD001 a FD004)
├── models/                                 # Artefactos serializados (12 modelos .keras e 4 pacotes prep_FD00x.pkl)
├── Projeto_Final_CMAPSS_Completo.ipynb     # Caderno experimental completo (AED, experiências, análise de erros e extensões)
├── avaliacao_global_cmapss.py              # Pipeline automatizado de pré-processamento, treino e avaliação (FD001-FD004)
├── app_prototipo.py                        # Protótipo funcional interativo desenvolvido em Streamlit
├── resultados_globais_cmapss.csv           # Métricas consolidadas de desempenho (MAE, RMSE, R2 e tempo de treino)
├── comparacao_global_rmse.png              # Gráfico comparativo do erro RMSE por subconjunto e arquitetura
├── requirements.txt                        # Dependências Python necessárias para reprodutibilidade
└── README.md                               # Documentação técnica e instruções de execução
```

## Metodologia Implementada

1. **Análise Exploratória e Integridade de Dados:**
   * Verificação de ausência de valores omissos (`NaN`) nos conjuntos de treino, teste e referência.
   * Caracterização da distribuição das trajetórias até à falha e identificação dinâmica de variáveis constantes ou sem variância informativa.
   * Análise da relação entre as condições operacionais e as leituras dos sensores nos cenários de regime único (`FD001`, `FD003`) e de múltiplos regimes (`FD002`, `FD004`).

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

### 1. Treino Global e Serialização dos Modelos (Opcional se a pasta `models/` já existir)
Para executar o pipeline completo de pré-processamento, treinar todas as arquiteturas nos subconjuntos `FD001` a `FD004`, exportar a tabela de métricas para CSV e guardar os 12 modelos `.keras` e 4 ficheiros `.pkl` na diretoria `models/`:
```bash
python avaliacao_global_cmapss.py
```

### 2. Caderno Experimental (Jupyter Notebook)
O ficheiro `Projeto_Final_CMAPSS_Completo.ipynb` contém toda a análise exploratória, os testes controlados de *RUL clipping* e engenharia de características, a análise de erros assimétricos e a avaliação global. Para acelerar a execução, o notebook carrega diretamente os modelos pré-treinados presentes na pasta `models/`:
```bash
jupyter notebook Projeto_Final_CMAPSS_Completo.ipynb
```

### 3. Protótipo Interativo de Suporte à Decisão (Streamlit)
Para iniciar a aplicação web de demonstração e diagnóstico por motor:
```bash
streamlit run app_prototipo.py
```
A interface ficará acessível no navegador através do endereço local indicado no terminal (por omissão, `http://localhost:8501`), permitindo selecionar o subconjunto (`FD001` a `FD004`), o identificador do motor de teste e a arquitetura neuronal (`LSTM`, `MLP` ou `1D-CNN`) para inspeção da RUL prevista, comparação com a RUL real, alertas de manutenção e evolução temporal dos sensores normalizados.