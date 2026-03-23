"""
src/train.py
~~~~~~~~~~~~
Pipeline de treinamento do modelo preditivo de vendas de sorvete.
Treina, avalia, registra métricas no MLflow e salva o modelo.

Uso:
    python src/train.py
    python src/train.py --model all          # treina e compara múltiplos modelos
    python src/train.py --temp 32            # faz previsão rápida ao final
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings("ignore")

# Paths
ROOT    = Path(__file__).parent.parent
DATA    = ROOT / "outputs" / "dataset.csv"
MODELS  = ROOT / "models"
OUTPUTS = ROOT / "outputs"
MODELS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)

# MLflow (opcional — usa stub se não estiver instalado)
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("⚠  MLflow não instalado. Métricas serão salvas em JSON.")


# ── Carregamento e features ───────────────────────────────────────────────────

def carregar_dados(path: Path = DATA) -> pd.DataFrame:
    if not path.exists():
        from data_generator import gerar_dataset
        print("Dataset não encontrado — gerando automaticamente...")
        return gerar_dataset()
    return pd.read_csv(path)


def criar_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Engenharia de features para o modelo.

    Features utilizadas:
        - temperatura_celsius  (feature principal)
        - fim_de_semana        (indicador binário)
        - chuva                (indicador binário)
        - temp_quadratica      (captura relação não-linear)
        - temp_x_fds           (interação: calor no fim de semana)
    """
    X = pd.DataFrame({
        "temperatura":  df["temperatura_celsius"],
        "fim_de_semana": df["fim_de_semana"],
        "chuva":        df["chuva"],
        "temp2":        df["temperatura_celsius"] ** 2,
        "temp_x_fds":   df["temperatura_celsius"] * df["fim_de_semana"],
    })
    y = df["vendas"]
    return X, y


# ── Avaliação ─────────────────────────────────────────────────────────────────

def avaliar_modelo(nome: str, modelo, X_test, y_test, cv_scores=None) -> dict:
    y_pred = modelo.predict(X_test)
    metricas = {
        "modelo":  nome,
        "mae":     round(mean_absolute_error(y_test, y_pred), 3),
        "rmse":    round(np.sqrt(mean_squared_error(y_test, y_pred)), 3),
        "r2":      round(r2_score(y_test, y_pred), 4),
        "cv_r2":   round(cv_scores.mean(), 4) if cv_scores is not None else None,
        "cv_std":  round(cv_scores.std(),  4) if cv_scores is not None else None,
    }
    print(
        f"  {nome:<28}  "
        f"MAE={metricas['mae']:>6.2f}  "
        f"RMSE={metricas['rmse']:>6.2f}  "
        f"R²={metricas['r2']:.4f}"
        + (f"  CV-R²={metricas['cv_r2']:.3f}±{metricas['cv_std']:.3f}" if cv_scores is not None else "")
    )
    return metricas


# ── Modelos candidatos ────────────────────────────────────────────────────────

def build_pipelines() -> dict:
    return {
        "LinearRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LinearRegression()),
        ]),
        "Ridge(alpha=10)": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  Ridge(alpha=10)),
        ]),
        "RandomForest": Pipeline([
            ("model", RandomForestRegressor(
                n_estimators=200, max_depth=8,
                random_state=42, n_jobs=-1,
            )),
        ]),
        "GradientBoosting": Pipeline([
            ("model", GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05,
                max_depth=4, random_state=42,
            )),
        ]),
    }


# ── MLflow logging ─────────────────────────────────────────────────────────────

def log_com_mlflow(nome: str, pipeline, metricas: dict, params: dict):
    if not MLFLOW_AVAILABLE:
        return
    mlflow.set_experiment("gelato-magico-vendas")
    with mlflow.start_run(run_name=nome):
        mlflow.log_params(params)
        mlflow.log_metrics({k: v for k, v in metricas.items()
                            if isinstance(v, (int, float))})
        mlflow.sklearn.log_model(pipeline, artifact_path="model",
                                 registered_model_name=f"gelato_{nome.lower()}")
        print(f"  ✅ MLflow run registrado: {nome}")


# ── Pipeline principal ────────────────────────────────────────────────────────

def treinar(model_name: str = "all", temp_previsao: float | None = None):
    print("\n🍦 Gelato Mágico — Pipeline de Treinamento\n" + "="*50)

    # 1. Dados
    df = carregar_dados()
    print(f"  Registros: {len(df)}  |  Período: {df['data'].min()} → {df['data'].max()}")
    print(f"  Temp. média: {df['temperatura_celsius'].mean():.1f}°C"
          f"  |  Vendas médias: {df['vendas'].mean():.0f} unid./dia\n")

    # 2. Features
    X, y = criar_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Treino: {len(X_train)} amostras  |  Teste: {len(X_test)} amostras\n")

    # 3. Modelos
    pipelines = build_pipelines()
    if model_name != "all":
        pipelines = {k: v for k, v in pipelines.items()
                     if k.lower().startswith(model_name.lower())}
        if not pipelines:
            raise ValueError(f"Modelo '{model_name}' não encontrado. "
                             f"Opções: {list(build_pipelines().keys())}")

    print(f"{'Modelo':<28}  {'MAE':>6}  {'RMSE':>6}  {'R²':>7}")
    print("-" * 60)

    resultados = []
    melhor_r2  = -999
    melhor_nome, melhor_pipeline = "", None

    for nome, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)

        cv_scores = cross_val_score(pipeline, X_train, y_train,
                                    cv=5, scoring="r2")
        metricas = avaliar_modelo(nome, pipeline, X_test, y_test, cv_scores)
        resultados.append(metricas)

        params = {"features": list(X.columns), "test_size": 0.2}
        log_com_mlflow(nome, pipeline, metricas, params)

        if metricas["r2"] > melhor_r2:
            melhor_r2       = metricas["r2"]
            melhor_nome     = nome
            melhor_pipeline = pipeline

    print("-" * 60)
    print(f"\n  🏆 Melhor modelo: {melhor_nome}  (R²={melhor_r2:.4f})\n")

    # 4. Salvar melhor modelo
    model_path = MODELS / "melhor_modelo.joblib"
    joblib.dump(melhor_pipeline, model_path)
    print(f"  💾 Modelo salvo: {model_path}")

    # Salvar feature names para uso posterior
    meta = {"feature_names": list(X.columns), "melhor_modelo": melhor_nome}
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2))

    # 5. Salvar resultados
    pd.DataFrame(resultados).to_csv(OUTPUTS / "resultados_modelos.csv", index=False)

    # 6. Previsão pontual
    if temp_previsao is not None:
        print()
        prever_vendas(temp_previsao, fim_de_semana=0)
        prever_vendas(temp_previsao, fim_de_semana=1)

    return melhor_pipeline, pd.DataFrame(resultados)


# ── Previsão ──────────────────────────────────────────────────────────────────

def prever_vendas(
    temperatura:    float,
    fim_de_semana:  int = 0,
    chuva:          int = 0,
    model_path:     Path = MODELS / "melhor_modelo.joblib",
) -> int:
    """Prevê a quantidade de sorvetes para a temperatura informada.

    Args:
        temperatura:   Temperatura máxima prevista (°C).
        fim_de_semana: 1 se for sábado/domingo, 0 caso contrário.
        chuva:         1 se há previsão de chuva, 0 caso contrário.
        model_path:    Caminho para o modelo serializado.

    Returns:
        Previsão de vendas em unidades inteiras.
    """
    modelo = joblib.load(model_path)
    X = pd.DataFrame([{
        "temperatura":  temperatura,
        "fim_de_semana": fim_de_semana,
        "chuva":        chuva,
        "temp2":        temperatura ** 2,
        "temp_x_fds":   temperatura * fim_de_semana,
    }])
    pred = int(max(0, round(modelo.predict(X)[0])))

    dia = "fim de semana" if fim_de_semana else "dia útil"
    clima = " (com chuva)" if chuva else ""
    print(f"  🌡️  {temperatura}°C  |  {dia}{clima}  →  📦 {pred} sorvetes previstos")
    return pred


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Gelato Mágico — ML Pipeline")
    parser.add_argument("--model", default="all",
                        help="Modelo a treinar: all | linear | ridge | random | gradient")
    parser.add_argument("--temp",  type=float, default=None,
                        help="Temperatura para previsão rápida ao final")
    args = parser.parse_args()

    treinar(model_name=args.model, temp_previsao=args.temp)


if __name__ == "__main__":
    main()
