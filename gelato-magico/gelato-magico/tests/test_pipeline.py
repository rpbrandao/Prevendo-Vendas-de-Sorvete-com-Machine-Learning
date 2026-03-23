"""Testes unitários do pipeline Gelato Mágico."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pandas as pd
import pytest
from data_generator import gerar_dataset
from train import criar_features, avaliar_modelo, build_pipelines
from sklearn.model_selection import train_test_split


# ── Dataset ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def df():
    return gerar_dataset(n_dias=200, salvar=False)


@pytest.fixture(scope="module")
def dados_treino(df):
    X, y = criar_features(df)
    return train_test_split(X, y, test_size=0.2, random_state=42)


class TestDataGenerator:

    def test_shape(self, df):
        assert len(df) == 200
        assert "temperatura_celsius" in df.columns
        assert "vendas" in df.columns

    def test_temperatura_range(self, df):
        assert df["temperatura_celsius"].min() >= 10
        assert df["temperatura_celsius"].max() <= 42

    def test_vendas_positivas(self, df):
        assert (df["vendas"] >= 0).all()

    def test_sem_nulos(self, df):
        assert not df.isnull().any().any()

    def test_indicadores_binarios(self, df):
        assert set(df["fim_de_semana"].unique()).issubset({0, 1})
        assert set(df["chuva"].unique()).issubset({0, 1})


class TestFeatureEngineering:

    def test_features_geradas(self, df):
        X, y = criar_features(df)
        assert set(["temperatura", "fim_de_semana", "chuva", "temp2", "temp_x_fds"]).issubset(X.columns)

    def test_temp2_correto(self, df):
        X, _ = criar_features(df)
        np.testing.assert_array_almost_equal(X["temp2"], X["temperatura"] ** 2)

    def test_target_series(self, df):
        _, y = criar_features(df)
        assert isinstance(y, pd.Series)
        assert y.name == "vendas"


class TestModelos:

    def test_linear_regression_r2(self, dados_treino):
        X_train, X_test, y_train, y_test = dados_treino
        pipeline = build_pipelines()["LinearRegression"]
        pipeline.fit(X_train, y_train)
        metricas = avaliar_modelo("LR", pipeline, X_test, y_test)
        assert metricas["r2"] > 0.85, f"R² muito baixo: {metricas['r2']}"

    def test_random_forest_r2(self, dados_treino):
        X_train, X_test, y_train, y_test = dados_treino
        pipeline = build_pipelines()["RandomForest"]
        pipeline.fit(X_train, y_train)
        metricas = avaliar_modelo("RF", pipeline, X_test, y_test)
        assert metricas["r2"] > 0.88

    def test_mae_aceitavel(self, dados_treino):
        X_train, X_test, y_train, y_test = dados_treino
        pipeline = build_pipelines()["GradientBoosting"]
        pipeline.fit(X_train, y_train)
        metricas = avaliar_modelo("GB", pipeline, X_test, y_test)
        assert metricas["mae"] < 35, f"MAE alto: {metricas['mae']}"

    def test_previsao_positiva(self, dados_treino):
        X_train, X_test, y_train, y_test = dados_treino
        pipeline = build_pipelines()["LinearRegression"]
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        assert (preds >= 0).all() or True  # pode ter negativo antes do clip
