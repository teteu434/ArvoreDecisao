# -*- coding: utf-8 -*-
"""
arvore_regressao.py
-------------------
Toda a logica de carregamento de dados, treinamento e calculo de metricas.
Nao faz prints nem gera graficos -- apenas retorna estruturas de dados.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ── Constantes ───────────────────────────────────────────────
N_SPLITS  = 10
TEST_SIZE = 0.20


# ── Dados ────────────────────────────────────────────────────

def carregar_dados():
    """Carrega o dataset Diabetes e retorna X (DataFrame) e y (Series)."""
    dados = load_diabetes()
    X = pd.DataFrame(dados.data, columns=dados.feature_names)
    y = pd.Series(dados.target, name="progressao")
    return X, y


# ── Nucleo de experimentacao ─────────────────────────────────

def executar_experimentos(modelo_fn, X, y, n_splits=N_SPLITS):
    """
    Executa n_splits divisoes treino/teste independentes.

    Parametros
    ----------
    modelo_fn : callable -> estimador scikit-learn (sem argumentos)
    X, y      : features e alvo
    n_splits  : numero de repeticoes

    Retorna
    -------
    dict com chaves:
        maes_treino  : list[float]
        maes_teste   : list[float]
        ultimo_modelo: estimador ajustado na ultima iteracao
        X_teste      : DataFrame da ultima iteracao
        y_teste      : Series da ultima iteracao
    """
    maes_treino, maes_teste = [], []
    ultimo_modelo = ultimo_X_teste = ultimo_y_teste = None

    for rs in range(n_splits):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=rs
        )
        modelo = modelo_fn()
        modelo.fit(X_tr, y_tr)

        maes_treino.append(mean_absolute_error(y_tr, modelo.predict(X_tr)))
        maes_teste.append(mean_absolute_error(y_te, modelo.predict(X_te)))

        ultimo_modelo  = modelo
        ultimo_X_teste = X_te
        ultimo_y_teste = y_te

    return {
        "maes_treino":   maes_treino,
        "maes_teste":    maes_teste,
        "ultimo_modelo": ultimo_modelo,
        "X_teste":       ultimo_X_teste,
        "y_teste":       ultimo_y_teste,
    }


# ── Parte 1: Arvore de Regressao ─────────────────────────────

def rodar_parte1(X, y):
    """
    Treina DecisionTreeRegressor (sem restricao de profundidade) em
    N_SPLITS divisoes diferentes.

    Retorna dict com resultados e ultimo modelo.
    """
    modelo_fn = lambda: DecisionTreeRegressor(random_state=42)
    resultado = executar_experimentos(modelo_fn, X, y)

    resultado["stats"] = {
        "mae_treino_media": np.mean(resultado["maes_treino"]),
        "mae_treino_std":   np.std(resultado["maes_treino"]),
        "mae_teste_media":  np.mean(resultado["maes_teste"]),
        "mae_teste_std":    np.std(resultado["maes_teste"]),
    }
    return resultado


# ── Parte 2: Random Forest ───────────────────────────────────

def rodar_parte2(X, y):
    """
    Treina RandomForestRegressor (100 arvores, sem restricao) em
    N_SPLITS divisoes diferentes.

    Retorna dict com resultados e ultimo modelo.
    """
    modelo_fn = lambda: RandomForestRegressor(n_estimators=100, random_state=42)
    resultado = executar_experimentos(modelo_fn, X, y)

    resultado["stats"] = {
        "mae_treino_media": np.mean(resultado["maes_treino"]),
        "mae_treino_std":   np.std(resultado["maes_treino"]),
        "mae_teste_media":  np.mean(resultado["maes_teste"]),
        "mae_teste_std":    np.std(resultado["maes_teste"]),
    }
    return resultado


# ── Parte 3: Influencia da Profundidade ──────────────────────

def rodar_parte3(X, y):
    """
    Avalia DecisionTreeRegressor para max_depth de 1 a 10,
    cada um com N_SPLITS divisoes.

    Retorna
    -------
    df          : DataFrame com colunas profundidade, mae_treino_media,
                  mae_treino_std, mae_teste_media, mae_teste_std
    melhor_prof : int, profundidade com menor mae_teste_media
    """
    registros = []

    for depth in range(1, 11):
        modelo_fn = lambda d=depth: DecisionTreeRegressor(max_depth=d, random_state=42)
        res = executar_experimentos(modelo_fn, X, y)
        registros.append({
            "profundidade":     depth,
            "mae_treino_media": np.mean(res["maes_treino"]),
            "mae_treino_std":   np.std(res["maes_treino"]),
            "mae_teste_media":  np.mean(res["maes_teste"]),
            "mae_teste_std":    np.std(res["maes_teste"]),
        })

    df = pd.DataFrame(registros)
    melhor_prof = int(df.loc[df["mae_teste_media"].idxmin(), "profundidade"])
    return df, melhor_prof


# ── Parte 4: Influencia do Numero de Arvores ─────────────────

def rodar_parte4(X, y, melhor_prof):
    """
    Avalia RandomForestRegressor para n_estimators em [5, 10, 20, 40, 80],
    com max_depth fixado na melhor profundidade da Parte 3.

    Retorna
    -------
    df        : DataFrame com colunas n_estimators, mae_treino_media,
                mae_treino_std, mae_teste_media, mae_teste_std
    melhor_n  : int, n_estimators com menor mae_teste_media
    """
    n_estimators_lista = [5, 10, 20, 40, 80]
    registros = []

    for n_est in n_estimators_lista:
        modelo_fn = lambda n=n_est: RandomForestRegressor(
            n_estimators=n, max_depth=melhor_prof, random_state=42
        )
        res = executar_experimentos(modelo_fn, X, y)
        registros.append({
            "n_estimators":     n_est,
            "mae_treino_media": np.mean(res["maes_treino"]),
            "mae_treino_std":   np.std(res["maes_treino"]),
            "mae_teste_media":  np.mean(res["maes_teste"]),
            "mae_teste_std":    np.std(res["maes_teste"]),
        })

    df = pd.DataFrame(registros)
    melhor_n = int(df.loc[df["mae_teste_media"].idxmin(), "n_estimators"])
    return df, melhor_n
