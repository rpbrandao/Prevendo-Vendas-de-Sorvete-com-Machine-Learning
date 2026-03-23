"""
src/data_generator.py
~~~~~~~~~~~~~~~~~~~~~
Gera um dataset sintético realista de temperatura × vendas de sorvete.
Inclui ruído gaussiano, sazonalidade e efeitos de fim de semana.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


# Seed para reprodutibilidade
RNG = np.random.default_rng(42)


def gerar_dataset(n_dias: int = 365, salvar: bool = True) -> pd.DataFrame:
    """Gera dataset sintético de vendas de sorvete ao longo de n_dias.

    Modelo de geração:
        vendas = a * temperatura + b + ruido_normal + efeito_fds + efeito_chuva

    Args:
        n_dias:  Número de dias a simular (padrão: 365).
        salvar:  Se True, salva o CSV em outputs/dataset.csv.

    Returns:
        DataFrame com colunas: data, temperatura_celsius, vendas,
        dia_semana, fim_de_semana, chuva.
    """
    # Datas
    datas = pd.date_range(start="2024-01-01", periods=n_dias, freq="D")

    # Temperatura com sazonalidade (senoidal anual) + ruído diário
    dia_do_ano  = np.arange(n_dias)
    temp_base   = 28 + 12 * np.sin(2 * np.pi * (dia_do_ano - 80) / 365)  # pico ~jan
    temp_ruido  = RNG.normal(0, 2.5, n_dias)
    temperatura = np.clip(temp_base + temp_ruido, 10, 42).round(1)

    # Indicadores
    dia_semana  = datas.dayofweek                          # 0=seg … 6=dom
    fim_de_semana = (dia_semana >= 5).astype(int)
    chuva         = RNG.binomial(1, 0.18, n_dias)          # 18% chance de chuva

    # Vendas = f(temperatura) + efeitos + ruído
    vendas_base    = (10.5 * temperatura - 120).clip(min=20)
    efeito_fds     = fim_de_semana * RNG.uniform(25, 50, n_dias)
    efeito_chuva   = -chuva * RNG.uniform(30, 60, n_dias)
    ruido_vendas   = RNG.normal(0, 18, n_dias)

    vendas = (vendas_base + efeito_fds + efeito_chuva + ruido_vendas).clip(min=5).round().astype(int)

    df = pd.DataFrame({
        "data":              datas.strftime("%Y-%m-%d"),
        "temperatura_celsius": temperatura,
        "vendas":            vendas,
        "dia_semana":        dia_semana,
        "fim_de_semana":     fim_de_semana,
        "chuva":             chuva,
    })

    if salvar:
        out = Path(__file__).parent.parent / "outputs" / "dataset.csv"
        out.parent.mkdir(exist_ok=True)
        df.to_csv(out, index=False)
        print(f"Dataset salvo em: {out}  ({len(df)} registros)")

    return df


if __name__ == "__main__":
    df = gerar_dataset()
    print(df.describe().round(2))
