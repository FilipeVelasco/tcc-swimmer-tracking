"""Trilhas das duas configurações de comparação do rastreamento, a partir das detecções que o sistema guarda.

uso: python faz_trilhas_de_comparacao.py <deteccoes.csv> <número de quadros> <quadros por segundo> <pasta de saída>
  sem_raias : rastreamento.suprime_contidas e rastreamento.bytetrack com os parâmetros do sistema, sem a etapa de raias
  padrao    : caixas com confiança acima de 0,25 (o corte padrão do Ultralytics) e sv.ByteTrack(frame_rate=fps) com os
              valores padrão da biblioteca; sem a supressão de caixa contida e sem a etapa de raias
O deteccoes.csv é o que o roda_video.py grava na pasta de saída do vídeo. As trilhas saem no formato do trilhas.csv do
sistema; a coluna raia guarda a identidade do ByteTrack.
"""
import csv
import hashlib
import sys
import warnings
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
arq_det, n_quadros, fps, saida = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sistema_final"))

import numpy as np
import supervision as sv

import rastreamento as R


def bytetrack_literal(por_frame, n_quadros, corte, fps):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bt = sv.ByteTrack(frame_rate=fps)
    trilhas = defaultdict(dict)
    for fr in range(n_quadros):
        ds = [d for d in por_frame.get(fr, []) if d[4] > corte]
        if ds:
            arr = np.asarray(ds, dtype=np.float32)
            det = sv.Detections(xyxy=arr[:, :4], confidence=arr[:, 4], class_id=np.zeros(len(arr), dtype=int))
        else:
            det = sv.Detections.empty()
            det.confidence = np.empty((0,), dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = bt.update_with_detections(det)
        if out.tracker_id is not None:
            for box, tid in zip(out.xyxy, out.tracker_id):
                trilhas[int(tid)][fr] = box.astype(float)
    return trilhas


def grava_trilhas(trilhas, arq):
    arq.parent.mkdir(parents=True, exist_ok=True)
    linhas = sorted((int(fr), int(tid), *(float(x) for x in b)) for tid, cad in trilhas.items() for fr, b in cad.items())
    with open(arq, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator=chr(10))
        w.writerow(["quadro", "raia", "x1", "y1", "x2", "y2"])
        for fr, tid, x1, y1, x2, y2 in linhas:
            w.writerow([fr, tid, repr(x1), repr(y1), repr(x2), repr(y2)])
    return len(linhas)


por_frame = R.carrega_cache(arq_det)
print("detecções:", arq_det, "| SHA-1", hashlib.sha1(Path(arq_det).read_bytes()).hexdigest(), "| caixas", sum(len(v) for v in por_frame.values()))
sem_raias = R.bytetrack(R.suprime_contidas(por_frame), n_quadros, R.DET_CONF, R.TRACK_ACTIVATION, R.MATCH_THRESHOLD, R.LOST_BUFFER)
padrao = bytetrack_literal(por_frame, n_quadros, 0.25, fps)
for nome, tr in (("sem_raias", sem_raias), ("padrao", padrao)):
    arq = saida / nome / "trilhas.csv"
    n = grava_trilhas(tr, arq)
    print("  %-10s %2d identidades | %4d caixas | SHA-1 %s | %s" % (nome, len(tr), n, hashlib.sha1(arq.read_bytes()).hexdigest(), arq))
