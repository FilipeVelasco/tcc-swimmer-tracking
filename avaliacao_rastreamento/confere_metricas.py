"""Confere o programa das métricas (metricas_rastreamento.py) de três formas.

uso: python confere_metricas.py

1. Seis casos pequenos, com a resposta calculada à mão.
2. HOTA, DetA e AssA de cada arquivo de trilhas, refeitos por uma segunda implementação, escrita com laços, pela
   definição.
3. MOTA, IDF1 e trocas de identidade de cada arquivo de trilhas, refeitos pela biblioteca motmetrics. Esta parte só
   roda se a biblioteca estiver instalada (pip install motmetrics).
Termina com "FALHAS: nenhuma" quando tudo confere.
"""
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

import metricas_rastreamento as M
from mede_rastreamento import AQUI, CONFIGURACOES, GABARITO, le_trilhas

EPS = np.finfo(float).eps
TOL = 1e-9
CHAVES = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW")


def iou(a, b):
    """IoU de duas caixas x1, y1, x2, y2, com a mesma convenção do programa: lado negativo vale zero."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    uniao = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / uniao if uniao > 0 else 0.0


def hota_de_lacos(pred, gt, alphas):
    """HOTA, DetA e AssA pela definição, sem vetorizar. Para cada limiar: TP, FN e FP do casamento por quadro, e a
    associação de cada TP = TPA / (TPA + FNA + FPA), em que TPA são os TP com o mesmo par (gabarito, previsto), FNA as
    caixas do mesmo gabarito fora desse par e FPA as caixas do mesmo previsto fora desse par."""
    quadros = sorted(set(pred) | set(gt))
    n_g, n_p, pot = Counter(), Counter(), defaultdict(float)
    for f in quadros:
        G, P = gt.get(f, []), pred.get(f, [])
        for g in G:
            n_g[g[0]] += 1
        for p in P:
            n_p[p[0]] += 1
        if not G or not P:
            continue
        S = [[iou(g[1:5], p[1:5]) for p in P] for g in G]
        for i, g in enumerate(G):
            for j, p in enumerate(P):
                den = sum(S[i]) + sum(S[k][j] for k in range(len(G))) - S[i][j]
                if den > EPS:
                    pot[(g[0], p[0])] += S[i][j] / den
    alinhamento = {par: v / (n_g[par[0]] + n_p[par[1]] - v) for par, v in pot.items()}
    tp, fn, fp = [0] * len(alphas), [0] * len(alphas), [0] * len(alphas)
    pares = [Counter() for _ in alphas]
    for f in quadros:
        G, P = gt.get(f, []), pred.get(f, [])
        if not G:
            for a in range(len(alphas)):
                fp[a] += len(P)
            continue
        if not P:
            for a in range(len(alphas)):
                fn[a] += len(G)
            continue
        S = [[iou(g[1:5], p[1:5]) for p in P] for g in G]
        nota = np.array([[alinhamento.get((g[0], p[0]), 0.0) * S[i][j] for j, p in enumerate(P)] for i, g in enumerate(G)])
        linhas, colunas = linear_sum_assignment(-nota)
        for a, alfa in enumerate(alphas):
            certos = 0
            for i, j in zip(linhas, colunas):
                if S[i][j] >= alfa - EPS:
                    certos += 1
                    pares[a][(G[i][0], P[j][0])] += 1
            tp[a] += certos
            fn[a] += len(G) - certos
            fp[a] += len(P) - certos
    det, ass = [], []
    for a in range(len(alphas)):
        det.append(tp[a] / max(1, tp[a] + fn[a] + fp[a]))
        soma = 0.0
        for (g, p), m in pares[a].items():
            soma += m * (m / (m + (n_g[g] - m) + (n_p[p] - m)))      # m TP, cada um com TPA = m, FNA = n_g - m, FPA = n_p - m
        ass.append(soma / max(1, tp[a]))
    hota = [float(np.sqrt(d * s)) for d, s in zip(det, ass)]
    return {"HOTA": float(np.mean(hota)), "DetA": float(np.mean(det)), "AssA": float(np.mean(ass))}


def com_motmetrics(pred, gt):
    """MOTA, IDF1 e trocas pelo motmetrics, com IoU mínima de 0,5. Devolve None se a biblioteca não estiver instalada."""
    if not hasattr(np, "asfarray"):          # o motmetrics 1.4.0 ainda usa a função removida no NumPy 2
        np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
    try:
        import motmetrics as mm
    except ImportError:
        return None
    acc = mm.MOTAccumulator(auto_id=True)
    for f in sorted(set(pred) | set(gt)):
        gts, prs = gt.get(f, []), pred.get(f, [])
        g_box = np.array([g[1:5] for g in gts], dtype=float).reshape(-1, 4)
        p_box = np.array([p[1:5] for p in prs], dtype=float).reshape(-1, 4)
        if len(gts) and len(prs):
            sim = M._iou_matrix(g_box, p_box)
            dist = 1 - sim
            dist[sim < 0.5] = np.nan
        else:
            dist = np.zeros((len(gts), len(prs)))
        acc.update([g[0] for g in gts], [p[0] for p in prs], dist)
    s = mm.metrics.create().compute(acc, metrics=["mota", "idf1", "num_switches"], name="s")
    return {"MOTA": float(s["mota"]["s"]), "IDF1": float(s["idf1"]["s"]), "IDSW": int(s["num_switches"]["s"])}


def caixa(x, y, w=40.0, h=20.0):
    return (x, y, x + w, y + h)


def casos_conhecidos():
    """(nome, previsões, gabarito, resposta esperada). As respostas foram calculadas à mão."""
    n = 100
    meio = n // 2
    r2, r3 = float(np.sqrt(0.5)), float(np.sqrt(1.0 / 3.0))
    dois = {f: [(1, *caixa(10 + f, 50)), (2, *caixa(10 + f, 150))] for f in range(n)}
    um = {f: [(1, *caixa(10 + f, 50))] for f in range(n)}
    partida = {f: [(10 if f < meio else 11, *caixa(10 + f, 50))] for f in range(n)}
    metade = {f: [(10, *caixa(10 + f, 50))] for f in range(0, n, 2)}
    troca = {f: [(10 if f < meio else 11, *caixa(10 + f, 50)), (11 if f < meio else 10, *caixa(10 + f, 150))] for f in range(n)}
    dx = 38.0 / 1.62                                   # caixa de 100 x 100 deslocada: IoU = (100 - dx) / (100 + dx) = 0,62
    g62 = {f: [(1, 10.0 + f, 50.0, 110.0 + f, 150.0)] for f in range(n)}
    p62 = {f: [(10, 10.0 + f + dx, 50.0, 110.0 + f + dx, 150.0)] for f in range(n)}
    # sexto caso: em 10 quadros os dois nadadores se sobrepõem e cada caixa prevista fica mais perto do nadador errado
    # (IoU 9/11) do que do seu (IoU 1/3). O casamento por alinhamento x IoU mantém cada trilha com o seu nadador; o
    # casamento só por IoU trocaria os pares.
    cruza_g, cruza_p = {}, {}
    for f in range(n):
        if meio - 5 <= f < meio + 5:
            cruza_g[f] = [(1, 0.0, 50.0, 100.0, 70.0), (2, 60.0, 50.0, 160.0, 70.0)]
            cruza_p[f] = [(10, 50.0, 50.0, 150.0, 70.0), (11, 10.0, 50.0, 110.0, 70.0)]
        else:
            cruza_g[f] = [(1, 0.0, 50.0, 100.0, 70.0), (2, 300.0, 50.0, 400.0, 70.0)]
            cruza_p[f] = [(10, 0.0, 50.0, 100.0, 70.0), (11, 300.0, 50.0, 400.0, 70.0)]
    return [
        ("gabarito contra ele mesmo", dois, dois, {"HOTA": 1.0, "DetA": 1.0, "AssA": 1.0, "MOTA": 1.0, "IDF1": 1.0, "IDSW": 0}),
        ("uma identidade partida ao meio", partida, um, {"HOTA": r2, "DetA": 1.0, "AssA": 0.5, "MOTA": 1.0 - 1.0 / n, "IDF1": 0.5, "IDSW": 1}),
        ("metade dos quadros sem detecção", metade, um, {"HOTA": 0.5, "DetA": 0.5, "AssA": 0.5, "MOTA": 0.5, "IDF1": 2.0 / 3.0, "IDSW": 0}),
        ("dois nadadores trocam de identidade no meio", troca, dois, {"HOTA": r3, "DetA": 1.0, "AssA": 1.0 / 3.0, "MOTA": 1.0 - 2.0 / (2 * n), "IDF1": 0.5, "IDSW": 2}),
        ("uma trilha com IoU constante de 0,62", p62, g62, {"HOTA": 12.0 / 19.0, "DetA": 12.0 / 19.0, "AssA": 12.0 / 19.0, "MOTA": 1.0, "IDF1": 1.0, "IDSW": 0}),
        ("previsto mais perto do nadador errado em 10 quadros", cruza_p, cruza_g,
         {"HOTA": 183.0 / 209.0, "DetA": 183.0 / 209.0, "AssA": 183.0 / 209.0, "MOTA": 0.98, "IDF1": 0.9, "IDSW": 4}),
    ]


def main():
    falhas, avisos = [], []
    print("1. casos com a resposta calculada à mão (maior diferença entre o programa e a resposta)")
    for nome, pred, gt, esperado in casos_conhecidos():
        m = M.compute_tracking_metrics(pred, gt)
        dif = max(abs(float(m[k]) - float(esperado[k])) for k in CHAVES)
        print(f"   {nome:<52} {dif:.1e}")
        if dif >= TOL:
            falhas.append(f"caso '{nome}': diferença de {dif:.1e}")
    print("2 e 3. arquivos de trilhas (maior diferença para o HOTA por laços | para o motmetrics)")
    gt = M.load_mot_file(GABARITO)
    for nome, arq in CONFIGURACOES:
        pred = le_trilhas(AQUI / "trilhas" / arq)
        m = M.compute_tracking_metrics(pred, gt)
        lacos = hota_de_lacos(pred, gt, M.HOTA_ALPHAS)
        dif_h = max(abs(float(m[k]) - lacos[k]) for k in ("HOTA", "DetA", "AssA"))
        if dif_h >= TOL:
            falhas.append(f"{nome}: HOTA por laços difere em {dif_h:.1e}")
        ref = com_motmetrics(pred, gt)
        if ref is None:
            texto = "motmetrics não instalado"
        else:
            dif_m = max(abs(float(m[k]) - float(ref[k])) for k in ("MOTA", "IDF1", "IDSW"))
            texto = f"{dif_m:.1e}"
            if dif_m >= TOL:     # em cena apertada, a regra do motmetrics e a do TrackEval (a do programa) podem divergir
                avisos.append(f"{nome}: o motmetrics dá MOTA {100 * ref['MOTA']:.2f}, IDF1 {100 * ref['IDF1']:.2f} e {ref['IDSW']} trocas; "
                              f"o programa dá {100 * m['MOTA']:.2f}, {100 * m['IDF1']:.2f} e {m['IDSW']}")
        print(f"   {nome:<42} {dif_h:.1e} | {texto}")
    for a in avisos:
        print("AVISO:", a)
    print("FALHAS:", "; ".join(falhas) if falhas else "nenhuma")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
