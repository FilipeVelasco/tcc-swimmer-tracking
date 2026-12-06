"""
Métricas de rastreamento: MOTA e trocas de identidade, IDSW (Bernardin e Stiefelhagen, 2008),
IDF1 (Ristani et al., 2016) e HOTA, DetA e AssA (Luiten et al., 2021).

Tudo sai de uma única função, compute_tracking_metrics, só com numpy e scipy.

O procedimento segue a implementação de referência (TrackEval):
  HOTA   para cada limiar alfa em {0,05; ...; 0,95}, casamento ótimo (Húngaro) por quadro
         maximizando  alinhamento_global(gt, pred) x IoU ; TP/FN/FP por alfa; AssA como
         média, sobre os TP, de TPA/(TPA+FNA+FPA); HOTA_alfa = sqrt(DetA_alfa x AssA_alfa).
  CLEAR  casamento por quadro com IoU >= 0,5, preferindo manter o par do quadro anterior;
         IDSW quando um atleta anotado passa a ser coberto por outro ID previsto.
  IDF1   correspondência ótima global entre trajetórias anotadas e previstas.

Formato de entrada: {quadro: [(id, x1, y1, x2, y2), ...]}.
O programa confere_metricas.py compara os valores com casos calculados à mão, com uma segunda
implementação do HOTA e com a biblioteca motmetrics.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

HOTA_ALPHAS = np.arange(0.05, 0.99, 0.05)  # 19 limiares: 0,05 ... 0,95
_EPS = np.finfo(float).eps


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)))
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0, None) * np.clip(boxes_a[:, 3] - boxes_a[:, 1], 0, None)
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0, None) * np.clip(boxes_b[:, 3] - boxes_b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def _prepare(predictions_by_frame: dict, gt_by_frame: dict):
    """Reindexa os IDs para 0..N-1 e pré-calcula a IoU de cada quadro."""
    frames = sorted(set(predictions_by_frame) | set(gt_by_frame))
    gt_ids = sorted({int(g[0]) for f in frames for g in gt_by_frame.get(f, [])})
    pr_ids = sorted({int(p[0]) for f in frames for p in predictions_by_frame.get(f, [])})
    gt_index = {identity: i for i, identity in enumerate(gt_ids)}
    pr_index = {identity: i for i, identity in enumerate(pr_ids)}
    per_frame = []
    for f in frames:
        gts = gt_by_frame.get(f, [])
        prs = predictions_by_frame.get(f, [])
        g_idx = np.array([gt_index[int(g[0])] for g in gts], dtype=int)
        p_idx = np.array([pr_index[int(p[0])] for p in prs], dtype=int)
        g_box = np.array([g[1:5] for g in gts], dtype=float).reshape(-1, 4)
        p_box = np.array([p[1:5] for p in prs], dtype=float).reshape(-1, 4)
        per_frame.append((g_idx, p_idx, _iou_matrix(g_box, p_box)))
    return per_frame, len(gt_ids), len(pr_ids)


def compute_hota(predictions_by_frame: dict, gt_by_frame: dict, alphas: np.ndarray = HOTA_ALPHAS) -> dict:
    """HOTA, DetA, AssA (médias sobre os limiares) e os valores por limiar."""
    per_frame, n_gt, n_pr = _prepare(predictions_by_frame, gt_by_frame)
    n_alpha = len(alphas)
    tp = np.zeros(n_alpha)
    fn = np.zeros(n_alpha)
    fp = np.zeros(n_alpha)
    loc_sum = np.zeros(n_alpha)
    if n_gt == 0 or n_pr == 0:
        total_gt = sum(len(g) for g, _, _ in per_frame)
        total_pr = sum(len(p) for _, p, _ in per_frame)
        zeros = [0.0] * n_alpha
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 0.0, "DetRe": 0.0, "DetPr": 0.0,
                "AssRe": 0.0, "AssPr": 0.0, "HOTA_per_alpha": zeros, "DetA_per_alpha": zeros,
                "AssA_per_alpha": zeros, "alphas": [float(a) for a in alphas],
                "HOTA_TP@0.5": 0, "HOTA_FN@0.5": int(total_gt), "HOTA_FP@0.5": int(total_pr)}

    # 1ª passada: alinhamento global entre cada par (atleta anotado, trajetória prevista)
    potential = np.zeros((n_gt, n_pr))
    gt_count = np.zeros(n_gt)
    pr_count = np.zeros(n_pr)
    for g_idx, p_idx, iou in per_frame:
        gt_count[g_idx] += 1
        pr_count[p_idx] += 1
        if len(g_idx) == 0 or len(p_idx) == 0:
            continue
        denom = iou.sum(0)[None, :] + iou.sum(1)[:, None] - iou
        sim = np.zeros_like(iou)
        mask = denom > _EPS
        sim[mask] = iou[mask] / denom[mask]
        potential[g_idx[:, None], p_idx[None, :]] += sim
    global_alignment = potential / (gt_count[:, None] + pr_count[None, :] - potential)

    # 2ª passada: casamento por quadro e contagens por limiar
    matches = np.zeros((n_alpha, n_gt, n_pr))
    for g_idx, p_idx, iou in per_frame:
        if len(g_idx) == 0:
            fp += len(p_idx)
            continue
        if len(p_idx) == 0:
            fn += len(g_idx)
            continue
        score = global_alignment[g_idx[:, None], p_idx[None, :]] * iou
        rows, cols = linear_sum_assignment(-score)
        matched_iou = iou[rows, cols]
        for a, alpha in enumerate(alphas):
            ok = matched_iou >= alpha - _EPS
            n_ok = int(ok.sum())
            tp[a] += n_ok
            fn[a] += len(g_idx) - n_ok
            fp[a] += len(p_idx) - n_ok
            if n_ok:
                loc_sum[a] += matched_iou[ok].sum()
                matches[a, g_idx[rows[ok]], p_idx[cols[ok]]] += 1

    det_a = tp / np.maximum(1.0, tp + fn + fp)
    det_re = tp / np.maximum(1.0, tp + fn)
    det_pr = tp / np.maximum(1.0, tp + fp)
    ass_a = np.zeros(n_alpha)
    ass_re = np.zeros(n_alpha)
    ass_pr = np.zeros(n_alpha)
    for a in range(n_alpha):
        m = matches[a]
        ass_a[a] = (m * (m / np.maximum(1.0, gt_count[:, None] + pr_count[None, :] - m))).sum() / max(1.0, tp[a])
        ass_re[a] = (m * (m / np.maximum(1.0, gt_count[:, None]))).sum() / max(1.0, tp[a])
        ass_pr[a] = (m * (m / np.maximum(1.0, pr_count[None, :]))).sum() / max(1.0, tp[a])
    hota = np.sqrt(det_a * ass_a)
    loc_a = np.where(tp > 0, loc_sum / np.maximum(1.0, tp), 1.0)
    i50 = int(np.argmin(np.abs(alphas - 0.5)))
    return {
        "HOTA": float(hota.mean()), "DetA": float(det_a.mean()), "AssA": float(ass_a.mean()),
        "LocA": float(loc_a.mean()), "DetRe": float(det_re.mean()), "DetPr": float(det_pr.mean()),
        "AssRe": float(ass_re.mean()), "AssPr": float(ass_pr.mean()),
        "HOTA_per_alpha": [float(v) for v in hota], "DetA_per_alpha": [float(v) for v in det_a],
        "AssA_per_alpha": [float(v) for v in ass_a], "alphas": [float(a) for a in alphas],
        "HOTA_TP@0.5": int(tp[i50]), "HOTA_FN@0.5": int(fn[i50]), "HOTA_FP@0.5": int(fp[i50]),
    }


def compute_clear(predictions_by_frame: dict, gt_by_frame: dict, iou_threshold: float = 0.5) -> dict:
    """MOTA, MOTP, FN, FP e IDSW (trocas de identidade)."""
    per_frame, n_gt, n_pr = _prepare(predictions_by_frame, gt_by_frame)
    tp = fn = fp = idsw = 0
    motp_sum = 0.0
    total_gt = 0
    last_pred_of_gt = np.full(max(n_gt, 1), -1, dtype=int)       # último ID previsto casado com cada atleta
    prev_frame_pred_of_gt = np.full(max(n_gt, 1), -1, dtype=int)  # ID previsto casado no quadro anterior
    for g_idx, p_idx, iou in per_frame:
        total_gt += len(g_idx)
        current = np.full(max(n_gt, 1), -1, dtype=int)
        if len(g_idx) == 0:
            fp += len(p_idx)
            prev_frame_pred_of_gt = current
            continue
        if len(p_idx) == 0:
            fn += len(g_idx)
            prev_frame_pred_of_gt = current
            continue
        # prefere manter o par do quadro anterior (bônus), depois maximiza a IoU
        keep = (prev_frame_pred_of_gt[g_idx][:, None] == p_idx[None, :]) & (prev_frame_pred_of_gt[g_idx][:, None] >= 0)
        score = keep * 1000.0 + iou
        score[iou < iou_threshold - _EPS] = 0.0
        rows, cols = linear_sum_assignment(-score)
        ok = score[rows, cols] > _EPS
        rows, cols = rows[ok], cols[ok]
        matched_gt, matched_pr = g_idx[rows], p_idx[cols]
        previous = last_pred_of_gt[matched_gt]
        idsw += int(np.sum((previous >= 0) & (previous != matched_pr)))
        last_pred_of_gt[matched_gt] = matched_pr
        current[matched_gt] = matched_pr
        prev_frame_pred_of_gt = current
        n_match = len(rows)
        tp += n_match
        fn += len(g_idx) - n_match
        fp += len(p_idx) - n_match
        motp_sum += float(iou[rows, cols].sum())
    mota = 1.0 - (fn + fp + idsw) / total_gt if total_gt else 0.0
    return {
        "MOTA": float(mota), "MOTP": float(motp_sum / tp) if tp else 0.0,
        "IDSW": int(idsw), "CLEAR_TP": int(tp), "CLEAR_FN": int(fn), "CLEAR_FP": int(fp),
        "GT_detections": int(total_gt), "GT_identities": int(n_gt), "predicted_identities": int(n_pr),
        "recall": float(tp / total_gt) if total_gt else 0.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
    }


def compute_identity(predictions_by_frame: dict, gt_by_frame: dict, iou_threshold: float = 0.5) -> dict:
    """IDF1, IDP, IDR e as contagens IDTP, IDFP, IDFN."""
    per_frame, n_gt, n_pr = _prepare(predictions_by_frame, gt_by_frame)
    potential = np.zeros((n_gt, n_pr))
    gt_count = np.zeros(n_gt)
    pr_count = np.zeros(n_pr)
    for g_idx, p_idx, iou in per_frame:
        gt_count[g_idx] += 1
        pr_count[p_idx] += 1
        if len(g_idx) and len(p_idx):
            potential[g_idx[:, None], p_idx[None, :]] += (iou >= iou_threshold - _EPS)
    total_gt, total_pr = gt_count.sum(), pr_count.sum()
    if n_gt == 0 or n_pr == 0:
        return {"IDF1": 0.0, "IDP": 0.0, "IDR": 0.0, "IDTP": 0, "IDFP": int(total_pr), "IDFN": int(total_gt)}
    size = n_gt + n_pr
    fn_mat = np.zeros((size, size))
    fp_mat = np.zeros((size, size))
    fp_mat[n_gt:, :n_pr] = 1e10
    fn_mat[:n_gt, n_pr:] = 1e10
    for g in range(n_gt):
        fn_mat[g, :n_pr] = gt_count[g]
        fn_mat[g, n_pr + g] = gt_count[g]
    for p in range(n_pr):
        fp_mat[:n_gt, p] = pr_count[p]
        fp_mat[n_gt + p, p] = pr_count[p]
    fn_mat[:n_gt, :n_pr] -= potential
    fp_mat[:n_gt, :n_pr] -= potential
    rows, cols = linear_sum_assignment(fn_mat + fp_mat)
    idfn = float(fn_mat[rows, cols].sum())
    idfp = float(fp_mat[rows, cols].sum())
    idtp = float(total_gt - idfn)
    return {
        "IDF1": float(idtp / max(1.0, idtp + 0.5 * idfp + 0.5 * idfn)),
        "IDP": float(idtp / max(1.0, idtp + idfp)), "IDR": float(idtp / max(1.0, idtp + idfn)),
        "IDTP": int(round(idtp)), "IDFP": int(round(idfp)), "IDFN": int(round(idfn)),
    }


def compute_tracking_metrics(predictions_by_frame: dict, gt_by_frame: dict) -> dict:
    """Todas as métricas de rastreamento num único dicionário."""
    result = {}
    result.update(compute_clear(predictions_by_frame, gt_by_frame))
    result.update(compute_identity(predictions_by_frame, gt_by_frame))
    result.update(compute_hota(predictions_by_frame, gt_by_frame))
    return result


def load_mot_file(path) -> dict:
    """Lê um arquivo no formato MOTChallenge (frame,id,x,y,w,h,...) -> {quadro0: [(id, x1, y1, x2, y2)]}.

    O quadro do arquivo começa em 1; a chave devolvida começa em 0.
    """
    by_frame: dict = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            frame, identity = int(float(parts[0])) - 1, int(float(parts[1]))
            x, y, w, h = (float(v) for v in parts[2:6])
            by_frame.setdefault(frame, []).append((identity, x, y, x + w, y + h))
    return by_frame
