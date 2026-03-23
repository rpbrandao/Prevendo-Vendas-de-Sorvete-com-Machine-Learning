# 🍦 Gelato Mágico — Previsão de Vendas com Machine Learning

> Modelo preditivo de regressão que prevê a quantidade diária de sorvetes vendidos com base na temperatura e outros fatores, auxiliando donos de sorveterias a otimizar sua produção.

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-2.10+-0194E2?style=flat&logo=mlflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

</div>

---

## 📋 Sobre o Projeto

A **Gelato Mágico** é uma sorveteria litorânea que percebeu forte correlação entre temperatura e vendas. Sem planejamento adequado, o proprietário sofria com dois problemas:

- 🔴 **Excesso de produção** → desperdício e prejuízo
- 🔴 **Produção insuficiente** → perda de vendas e clientes insatisfeitos

**Solução:** modelo de Machine Learning capaz de prever as vendas do dia seguinte com base na previsão meteorológica.

---

## 🏗️ Arquitetura do Pipeline

```
inputs/                         outputs/
dataset_descricao.txt   ──►     dataset.csv (365 dias gerados)
                                resultados_modelos.csv

src/
├── data_generator.py   ──►  Geração de dataset sintético realista
├── train.py            ──►  Pipeline de treino + MLflow logging
└── predict.py          ──►  Previsão CLI + API Flask

models/
├── melhor_modelo.joblib        Modelo serializado (Ridge)
└── meta.json                   Metadados das features

images/
└── dashboard.png               Visualizações dos resultados
```

---

## 📊 Resultados — Comparação de Modelos

| Modelo | MAE | RMSE | R² | CV R² |
|--------|-----|------|----|-------|
| **Ridge (alpha=10)** ⭐ | **15.64** | **19.92** | **0.9510** | **0.9556** |
| LinearRegression | 15.81 | 20.24 | 0.9494 | 0.9567 |
| RandomForest | 19.57 | 24.31 | 0.9270 | 0.9365 |
| GradientBoosting | 19.99 | 25.43 | 0.9201 | 0.9377 |

> 📌 **Melhor modelo: Ridge Regression (alpha=10)**
> - R² = **0.9510** → o modelo explica 95,1% da variação nas vendas
> - MAE = **15.64** → erro médio de apenas ~16 sorvetes por dia
> - Correlação temperatura × vendas: **0.9403** (muito forte)

---

## 🖼️ Dashboard de Análise

![Dashboard](images/dashboard.png)

### Interpretação dos gráficos

1. **Temperatura vs Vendas** — Correlação positiva forte (r=0.94). A linha branca mostra o ajuste do modelo.
2. **Predito vs Real** — Pontos próximos da diagonal vermelha indicam alta precisão.
3. **Análise de Resíduos** — Distribuição aleatória sem padrões indica que o modelo captura bem a relação.
4. **Comparação de Modelos** — Ridge e LinearRegression superam os modelos de ensemble neste dataset.
5. **Distribuição dos Erros** — Distribuição aproximadamente normal centrada em zero (comportamento ideal).
6. **Previsão por Temperatura** — Visualização clara do impacto do fim de semana nas vendas.

---

## 🚀 Como Usar

### Instalação

```bash
git clone https://github.com/SEU_USUARIO/gelato-magico.git
cd gelato-magico
pip install -r requirements.txt
```

### Treinar o modelo

```bash
# Treinar todos os modelos e comparar
python src/train.py --model all

# Treinar e já fazer previsão para 32°C
python src/train.py --temp 32
```

### Fazer previsões

```bash
# Previsão simples
python src/predict.py --temp 34

# Fim de semana ensolarado
python src/predict.py --temp 36 --fds

# Dia quente mas chuvoso
python src/predict.py --temp 33 --chuva

# Iniciar API REST
python src/predict.py --api
```

### API REST

```bash
# Health check
curl http://localhost:5000/

# Previsão via GET
curl "http://localhost:5000/prever/34.5?fds=1"

# Previsão via POST
curl -X POST http://localhost:5000/prever \
     -H "Content-Type: application/json" \
     -d '{"temperatura": 34, "fim_de_semana": 1, "chuva": 0}'

# Resposta
{
  "temperatura": 34,
  "fim_de_semana": true,
  "chuva": false,
  "vendas_previstas": 387,
  "intervalo_min": 357,
  "intervalo_max": 417,
  "recomendacao": "Produção alta — dia quente! Prepare estoques extras."
}
```

### MLflow

```bash
# Com MLflow instalado, acompanhe os experimentos
mlflow ui
# Acesse http://localhost:5000 para ver as runs
```

### Testes

```bash
pytest tests/ -v
```

---

## 🧠 Features do Modelo

| Feature | Tipo | Descrição |
|---------|------|-----------|
| `temperatura` | Float | Temperatura máxima do dia (°C) |
| `fim_de_semana` | Binary | 1 = sáb/dom (+15% vendas médias) |
| `chuva` | Binary | 1 = chuva prevista (-20% vendas) |
| `temp²` | Float | Componente quadrática (não-linearidade) |
| `temp × fds` | Float | Interação: calor amplifica o efeito do fds |

---

## 💡 Insights e Aprendizados

### Por que Ridge supera Random Forest aqui?

A relação temperatura × vendas é **fundamentalmente linear** (com componente quadrática suave). Modelos de ensemble como Random Forest são poderosos para relações complexas, mas tendem a **overfitar** em datasets pequenos com relações simples. Ridge adiciona regularização L2 que evita overfitting sem sacrificar a interpretabilidade.

### Sazonalidade importa

O dataset foi gerado com sazonalidade anual realista. Em produção, adicionar features como `mês`, `trimestre` ou `temperatura_media_7dias` melhoraria ainda mais o modelo.

### Intervalo de confiança

O modelo retorna um intervalo de ±30 unidades. Com dados reais e maior volume histórico, técnicas como **Bootstrap Prediction Intervals** ou **Quantile Regression** produziriam intervalos mais precisos.

### Possibilidades de evolução

- 📡 Integrar com API de previsão do tempo (OpenWeatherMap) para previsões automáticas
- ☁️  Deploy no Azure ML ou AWS SageMaker para inferência em produção
- 📱 Dashboard Streamlit para o proprietário consultar diariamente
- 🔄 Retreinamento automático com dados reais acumulados (MLOps)
- 📊 Adicionar features: feriados, eventos locais, concorrência

---

## 📚 Referências

- [scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Hands-On Machine Learning — Aurélien Géron](https://www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/)
- [DIO Bootcamp NTT DATA](https://www.dio.me/)
