"""Métricas de rastreamento das configurações comparadas no trabalho, no vídeo natacao_teste_4_c1.

uso: python mede_rastreamento.py

Lê o gabarito (gabarito/natacao_teste_4_c1/gt.txt) e as trilhas de cada configuração (trilhas/*.csv) e imprime, para
cada uma, HOTA, IDF1, MOTA, as trocas de identidade, as caixas perdidas, as caixas falsas e o número de identidades
criadas. Só precisa de numpy e scipy.
"""
import csv
from collections import defaultdict
from pathlib import Path

import metricas_rastreamento as M

AQUI = Path(__file__).resolve().parent
GABARITO = AQUI / "gabarito" / "natacao_teste_4_c1" / "gt.txt"
CONFIGURACOES = [
    ("detector atual, sistema final", "detector_atual_sistema_final.csv"),
    ("detector atual, sem a etapa de raias", "detector_atual_sem_raias.csv"),
    ("detector atual, valores padrão", "detector_atual_valores_padrao.csv"),
    ("detector anterior, sistema final", "detector_anterior_sistema_final.csv"),
    ("detector anterior, sem a etapa de raias", "detector_anterior_sem_raias.csv"),
    ("detector anterior, valores padrão", "detector_anterior_valores_padrao.csv"),
    ("primeira versão, três limiares ajustados", "primeira_versao_limiares_ajustados.csv"),
    ("primeira versão, como estava", "primeira_versao_como_estava.csv"),
]


def le_trilhas(arq):
    """Arquivo de trilhas (quadro, raia, x1, y1, x2, y2) -> {quadro: [(identidade, x1, y1, x2, y2), ...]}."""
    trilhas = defaultdict(list)
    with open(arq, encoding="utf-8", newline="") as f:
        for l in csv.DictReader(f):
            trilhas[int(l["quadro"])].append((int(l["raia"]), float(l["x1"]), float(l["y1"]), float(l["x2"]), float(l["y2"])))
    return dict(trilhas)


def main():
    gt = M.load_mot_file(GABARITO)
    nadadores = {g[0] for caixas in gt.values() for g in caixas}
    print(f"gabarito: {sum(len(v) for v in gt.values())} caixas, {len(nadadores)} nadadores, {len(gt)} quadros")
    print(f"{'configuração':<42} {'HOTA':>5} {'IDF1':>5} {'MOTA':>5} {'trocas':>6} {'perdidas':>8} {'falsas':>6} {'identidades':>11}")
    for nome, arq in CONFIGURACOES:
        m = M.compute_tracking_metrics(le_trilhas(AQUI / "trilhas" / arq), gt)
        print(f"{nome:<42} {100 * m['HOTA']:5.1f} {100 * m['IDF1']:5.1f} {100 * m['MOTA']:5.1f} {m['IDSW']:6d} "
              f"{m['CLEAR_FN']:8d} {m['CLEAR_FP']:6d} {m['predicted_identities']:11d}")


if __name__ == "__main__":
    main()
