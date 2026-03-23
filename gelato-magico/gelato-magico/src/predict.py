"""
src/predict.py
~~~~~~~~~~~~~~
Serviço de previsão de vendas para uso standalone ou como API Flask.

Uso CLI:
    python src/predict.py --temp 34
    python src/predict.py --temp 34 --fds --chuva

Uso como API (Flask):
    python src/predict.py --api
    curl -X POST http://localhost:5000/prever \
         -H "Content-Type: application/json" \
         -d '{"temperatura": 34, "fim_de_semana": 1, "chuva": 0}'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT       = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "melhor_modelo.joblib"
META_PATH  = ROOT / "models" / "meta.json"


# ── Core ───────────────────────────────────────────────────────────────────────

def carregar_modelo():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {MODEL_PATH}. "
            "Execute 'python src/train.py' primeiro."
        )
    return joblib.load(MODEL_PATH)


def construir_features(
    temperatura: float,
    fim_de_semana: int = 0,
    chuva: int = 0,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "temperatura":   temperatura,
        "fim_de_semana": fim_de_semana,
        "chuva":         chuva,
        "temp2":         temperatura ** 2,
        "temp_x_fds":    temperatura * fim_de_semana,
    }])


def prever(
    temperatura: float,
    fim_de_semana: int = 0,
    chuva: int = 0,
) -> dict:
    """Realiza uma previsão de vendas.

    Args:
        temperatura:   Temperatura máxima prevista (°C).
        fim_de_semana: 1 = sábado ou domingo.
        chuva:         1 = previsão de chuva.

    Returns:
        Dicionário com previsão e metadados.
    """
    if not (0 <= temperatura <= 55):
        raise ValueError("Temperatura fora do intervalo esperado (0–55°C).")

    modelo = carregar_modelo()
    X      = construir_features(temperatura, fim_de_semana, chuva)
    pred   = int(max(0, round(modelo.predict(X)[0])))

    # Intervalo de confiança aproximado (± 1.5 desvio padrão do MAE)
    margem = 30
    return {
        "temperatura":      temperatura,
        "fim_de_semana":    bool(fim_de_semana),
        "chuva":            bool(chuva),
        "vendas_previstas": pred,
        "intervalo_min":    max(0, pred - margem),
        "intervalo_max":    pred + margem,
        "unidade":          "sorvetes",
        "recomendacao":     _recomendar(pred),
    }


def _recomendar(pred: int) -> str:
    if pred < 100:
        return "Produção mínima — dia de baixa demanda."
    if pred < 200:
        return "Produção moderada — demanda abaixo da média."
    if pred < 350:
        return "Produção padrão — demanda média esperada."
    if pred < 450:
        return "Produção alta — dia quente! Prepare estoques extras."
    return "Produção máxima — dia de pico! Mobilize toda a equipe."


# ── API Flask (opcional) ───────────────────────────────────────────────────────

def criar_app():
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        raise ImportError("Flask não instalado: pip install flask")

    app = Flask(__name__)

    @app.route("/", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "servico": "Gelato Mágico Predictor"})

    @app.route("/prever", methods=["POST"])
    def prever_endpoint():
        data = request.get_json(silent=True) or {}
        try:
            temperatura    = float(data.get("temperatura", 0))
            fim_de_semana  = int(data.get("fim_de_semana", 0))
            chuva          = int(data.get("chuva", 0))
            resultado      = prever(temperatura, fim_de_semana, chuva)
            return jsonify(resultado), 200
        except (ValueError, KeyError) as e:
            return jsonify({"erro": str(e)}), 400

    @app.route("/prever/<float:temp>", methods=["GET"])
    def prever_get(temp: float):
        fds   = int(request.args.get("fds", 0))
        chuva = int(request.args.get("chuva", 0))
        try:
            return jsonify(prever(temp, fds, chuva)), 200
        except ValueError as e:
            return jsonify({"erro": str(e)}), 400

    return app


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Previsão de vendas de sorvete")
    parser.add_argument("--temp",  type=float, required=False, default=30.0,
                        help="Temperatura máxima prevista (°C)")
    parser.add_argument("--fds",   action="store_true", help="É fim de semana?")
    parser.add_argument("--chuva", action="store_true", help="Há previsão de chuva?")
    parser.add_argument("--api",   action="store_true", help="Inicia servidor Flask")
    args = parser.parse_args()

    if args.api:
        app = criar_app()
        print("🍦 Gelato Mágico API rodando em http://localhost:5000")
        app.run(debug=True, port=5000)
        return

    resultado = prever(args.temp, int(args.fds), int(args.chuva))
    print("\n🍦 Gelato Mágico — Previsão de Vendas")
    print("─" * 40)
    print(f"  Temperatura:       {resultado['temperatura']}°C")
    print(f"  Fim de semana:     {'Sim' if resultado['fim_de_semana'] else 'Não'}")
    print(f"  Chuva:             {'Sim' if resultado['chuva'] else 'Não'}")
    print(f"  Vendas previstas:  {resultado['vendas_previstas']} sorvetes")
    print(f"  Intervalo:         [{resultado['intervalo_min']}, {resultado['intervalo_max']}]")
    print(f"  Recomendação:      {resultado['recomendacao']}")
    print("─" * 40)


if __name__ == "__main__":
    main()
