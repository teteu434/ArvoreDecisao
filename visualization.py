# -*- coding: utf-8 -*-
"""
visualization.py
----------------
Responsavel unicamente por gerar e salvar os graficos.
Nao executa modelos, nao imprime tabelas.
"""

import matplotlib.pyplot as plt


def grafico_profundidade(df, melhor_prof, save_path="parte3_profundidade.png"):
    """
    Gera o grafico MAE x Profundidade (Parte 3).

    Parametros
    ----------
    df          : DataFrame com colunas profundidade, mae_treino_media,
                  mae_treino_std, mae_teste_media, mae_teste_std
    melhor_prof : int, marcado com linha vertical tracejada
    save_path   : caminho do arquivo PNG a ser salvo
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        df["profundidade"], df["mae_treino_media"],
        yerr=df["mae_treino_std"],
        fmt="-o", capsize=4, color="steelblue", label="MAE Treino"
    )
    ax.errorbar(
        df["profundidade"], df["mae_teste_media"],
        yerr=df["mae_teste_std"],
        fmt="-s", capsize=4, color="darkorange", label="MAE Teste"
    )
    ax.axvline(
        melhor_prof, linestyle="--", color="gray", alpha=0.7,
        label=f"Melhor depth = {melhor_prof}"
    )

    ax.set_title("Influencia da Profundidade da Arvore no MAE", fontsize=13)
    ax.set_xlabel("Profundidade Maxima (max_depth)")
    ax.set_ylabel("MAE (Erro Medio Absoluto)")
    ax.set_xticks(df["profundidade"].tolist())
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.show()
    return save_path


def grafico_n_estimators(df, melhor_n, melhor_prof, save_path="parte4_n_estimators.png"):
    """
    Gera o grafico MAE x Numero de Arvores (Parte 4).

    Parametros
    ----------
    df          : DataFrame com colunas n_estimators, mae_treino_media,
                  mae_treino_std, mae_teste_media, mae_teste_std
    melhor_n    : int, marcado com linha vertical tracejada
    melhor_prof : int, exibido no titulo do grafico
    save_path   : caminho do arquivo PNG a ser salvo
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        df["n_estimators"], df["mae_treino_media"],
        yerr=df["mae_treino_std"],
        fmt="-o", capsize=4, color="steelblue", label="MAE Treino"
    )
    ax.errorbar(
        df["n_estimators"], df["mae_teste_media"],
        yerr=df["mae_teste_std"],
        fmt="-s", capsize=4, color="darkorange", label="MAE Teste"
    )
    ax.axvline(
        melhor_n, linestyle="--", color="gray", alpha=0.7,
        label=f"Melhor n_estimators = {melhor_n}"
    )

    ax.set_title(
        f"Influencia do Numero de Arvores no MAE\n(max_depth = {melhor_prof})",
        fontsize=13
    )
    ax.set_xlabel("Numero de Arvores (n_estimators)")
    ax.set_ylabel("MAE (Erro Medio Absoluto)")
    ax.set_xticks(df["n_estimators"].tolist())
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.show()
    return save_path
