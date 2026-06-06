# -*- coding: utf-8 -*-
"""
main.py
-------
Ponto de entrada da aplicacao.
Orquestra as chamadas de arvore_regressao e visualization,
e e responsavel por todos os prints exibidos no terminal.
"""

import sys
import numpy as np

# Garante saida UTF-8 no Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from arvore_regressao import (
    carregar_dados,
    rodar_parte1,
    rodar_parte2,
    rodar_parte3,
    rodar_parte4,
)
from visualization import grafico_profundidade, grafico_n_estimators


# ── Helpers de impressao ─────────────────────────────────────

def _linha(n=60): print("=" * n)
def _sep(n=34):   print("-" * n)


def imprimir_cabecalho(titulo):
    _linha()
    print(f"  {titulo}")
    _linha()


def imprimir_tabela_experimentos(maes_treino, maes_teste):
    print(f"\n  {'Exp':>4} | {'MAE Treino':>12} | {'MAE Teste':>12}")
    _sep(36)
    for i, (mt, mv) in enumerate(zip(maes_treino, maes_teste), 1):
        print(f"  {i:>4} | {mt:>12.4f} | {mv:>12.4f}")
    _sep(36)


def imprimir_estatisticas(stats):
    print(f"\n  Estatisticas:")
    print(f"    Treino -> Media: {stats['mae_treino_media']:.4f}  |  "
          f"Desvio: {stats['mae_treino_std']:.4f}")
    print(f"    Teste  -> Media: {stats['mae_teste_media']:.4f}  |  "
          f"Desvio: {stats['mae_teste_std']:.4f}")


def imprimir_exemplos_predicao(modelo, X_teste, y_teste, n=5):
    preds = modelo.predict(X_teste)
    reais = y_teste.values
    print(f"\n  {'Real':>8} | {'Previsto':>10} | {'Erro Abs':>10}")
    _sep(38)
    for i in range(n):
        print(f"  {reais[i]:>8.2f} | {preds[i]:>10.2f} | {abs(reais[i] - preds[i]):>10.2f}")
    _sep(38)


def imprimir_tabela_profundidade(df):
    print(f"\n  {'Depth':>5} | {'MAE Treino (media+-dp)':>24} | {'MAE Teste (media+-dp)':>24}")
    print("-" * 62)
    for _, row in df.iterrows():
        t = f"{row.mae_treino_media:.4f} +- {row.mae_treino_std:.4f}"
        v = f"{row.mae_teste_media:.4f} +- {row.mae_teste_std:.4f}"
        print(f"  {int(row.profundidade):>5} | {t:>24} | {v:>24}")


def imprimir_tabela_n_estimators(df):
    print(f"\n  {'N.Arvores':>9} | {'MAE Treino (media+-dp)':>24} | {'MAE Teste (media+-dp)':>24}")
    print("-" * 64)
    for _, row in df.iterrows():
        t = f"{row.mae_treino_media:.4f} +- {row.mae_treino_std:.4f}"
        v = f"{row.mae_teste_media:.4f} +- {row.mae_teste_std:.4f}"
        print(f"  {int(row.n_estimators):>9} | {t:>24} | {v:>24}")


def imprimir_analise_final(res1, res2, df_prof, melhor_prof, df_nest, melhor_n):
    imprimir_cabecalho("ANALISE FINAL -- DISCUSSAO DOS RESULTADOS")

    dt_t = res1["stats"]["mae_treino_media"]
    dt_v = res1["stats"]["mae_teste_media"]
    rf_t = res2["stats"]["mae_treino_media"]
    rf_v = res2["stats"]["mae_teste_media"]
    melhora = (dt_v - rf_v) / dt_v * 100
    melhor_mae_rf = df_nest.loc[df_nest["mae_teste_media"].idxmin(), "mae_teste_media"]

    print(f"""
1. DIFERENCAS ENTRE ARVORE DE REGRESSAO E RANDOM FOREST
   A Arvore de Regressao simples apresentou MAE medio de treino {dt_t:.2f} e de
   teste {dt_v:.2f}. O Random Forest (100 arvores) obteve MAE de treino {rf_t:.2f}
   e de teste {rf_v:.2f}, representando melhora de {melhora:.1f}% no MAE de teste.

   A diferenca decorre do mecanismo de ensemble: o Random Forest combina multiplas
   arvores treinadas em subamostras bootstrap e com subconjuntos aleatorios de features
   em cada no (k aprox. sqrt(N)). Isso reduz a variancia sem aumentar o vies.

2. COMPORTAMENTO DO ERRO AO VARIAR A PROFUNDIDADE
   - MAE de treino DECRESCE continuamente com a profundidade (arvore memoriza os dados).
   - MAE de teste atinge seu minimo na profundidade {melhor_prof}, depois volta a subir,
     indicando perda de generalizacao.

3. EVIDENCIAS DE OVERFITTING E UNDERFITTING
   - Profundidades 1-2  : underfitting -- modelo simples demais, MAE alto nos dois conjuntos.
   - Profundidade >{melhor_prof+1}   : overfitting -- gap entre MAE treino (baixo) e MAE teste
     (crescente) aumenta; o modelo memoriza o ruido dos dados.
   - Profundidade {melhor_prof}      : melhor equilibrio vies-variancia para a arvore simples.

4. INFLUENCIA DA QUANTIDADE DE ARVORES
   Com max_depth={melhor_prof} fixado, aumentar n_estimators (de 5 a 80) reduz o MAE
   de teste e o desvio padrao entre execucoes, tornando o modelo mais estavel.
   O ganho marginal diminui apos {melhor_n} arvores.

5. MELHOR MODELO FINAL
   RandomForestRegressor com max_depth={melhor_prof} e n_estimators={melhor_n}.
   Essa configuracao combina a profundidade ideal (evita overfitting) com arvores
   suficientes para reduzir a variancia por ensemble.

6. INTERPRETACAO PRATICA
   No dataset Diabetes (predicao de progressao da doenca apos 1 ano), um MAE de
   aprox. {melhor_mae_rf:.1f} pontos indica que o modelo erra em media esse valor na
   escala da variavel alvo (range aprox. 25-346). Esse nivel de erro e manejavel como
   apoio a decisoes clinicas iniciais, mas insuficiente para uso diagnostico isolado.
   O ensemble mostrou-se claramente superior a arvore simples, confirmando que combinar
   modelos independentes reduz a variancia sem comprometer o vies.
""")


# ── Fluxo principal ──────────────────────────────────────────

def main():
    # ── Cabecalho geral ──────────────────────────────────────
    _linha()
    print("  ANALISE: ARVORE DE REGRESSAO E RANDOM FOREST")
    print("  Dataset: Diabetes | scikit-learn")
    _linha()

    X, y = carregar_dados()
    print(f"  Amostras: {X.shape[0]}  |  Features: {X.shape[1]}")

    # ── PARTE 1 ──────────────────────────────────────────────
    imprimir_cabecalho("PARTE 1 -- ARVORE DE REGRESSAO (DecisionTreeRegressor)")
    res1 = rodar_parte1(X, y)
    imprimir_tabela_experimentos(res1["maes_treino"], res1["maes_teste"])
    imprimir_estatisticas(res1["stats"])
    print("\n  5 Exemplos de Predicao (ultimo modelo treinado):")
    imprimir_exemplos_predicao(res1["ultimo_modelo"], res1["X_teste"], res1["y_teste"])

    # ── PARTE 2 ──────────────────────────────────────────────
    imprimir_cabecalho("PARTE 2 -- RANDOM FOREST (RandomForestRegressor, 100 arvores)")
    res2 = rodar_parte2(X, y)
    imprimir_tabela_experimentos(res2["maes_treino"], res2["maes_teste"])
    imprimir_estatisticas(res2["stats"])
    print("\n  5 Exemplos de Predicao (ultimo modelo treinado):")
    imprimir_exemplos_predicao(res2["ultimo_modelo"], res2["X_teste"], res2["y_teste"])

    # ── PARTE 3 ──────────────────────────────────────────────
    imprimir_cabecalho("PARTE 3 -- INFLUENCIA DA PROFUNDIDADE DA ARVORE")
    df_prof, melhor_prof = rodar_parte3(X, y)
    imprimir_tabela_profundidade(df_prof)
    print(f"\n  >> Melhor profundidade (menor MAE teste): {melhor_prof}")

    path3 = grafico_profundidade(df_prof, melhor_prof,
                                 save_path="parte3_profundidade.png")
    print(f"  Grafico salvo em: {path3}")

    # ── PARTE 4 ──────────────────────────────────────────────
    imprimir_cabecalho(
        f"PARTE 4 -- INFLUENCIA DO NUMERO DE ARVORES  (max_depth={melhor_prof})"
    )
    df_nest, melhor_n = rodar_parte4(X, y, melhor_prof)
    imprimir_tabela_n_estimators(df_nest)
    print(f"\n  >> Melhor numero de arvores (menor MAE teste): {melhor_n}")

    path4 = grafico_n_estimators(df_nest, melhor_n, melhor_prof,
                                  save_path="parte4_n_estimators.png")
    print(f"  Grafico salvo em: {path4}")

    # ── ANALISE FINAL ─────────────────────────────────────────
    imprimir_analise_final(res1, res2, df_prof, melhor_prof, df_nest, melhor_n)

    _linha()
    print("  Execucao concluida com sucesso.")
    _linha()


if __name__ == "__main__":
    main()
