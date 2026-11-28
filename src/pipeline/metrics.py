from types import SimpleNamespace

import cv2
import numpy as np
import torch

bins = 65536


def to_bits(amap):
    bits = amap.to(torch.float16).numpy().view(np.uint16).copy()
    bits[bits == 0x8000] = 0
    return bits


class PixelHist:
    def __init__(self, d=None):
        d = d or {}
        self.neg = np.asarray(d.get("neg", np.zeros(bins, np.int64)), np.int64)
        self.pos = np.asarray(d.get("pos", np.zeros(bins, np.int64)), np.int64)
        self.pro = np.asarray(d.get("pro", np.zeros(bins)), np.float64)
        self.n_regions = int(d.get("n_regions", 0))

    def add(self, bits, mask):
        self.neg += np.bincount(bits[~mask], minlength=bins)
        if mask.any():
            self.pos += np.bincount(bits[mask], minlength=bins)
            n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
            sizes = np.bincount(labels.ravel(), minlength=n).astype(np.float64)
            self.pro += np.bincount(bits[mask], weights=1.0 / sizes[labels[mask]], minlength=bins)
            self.n_regions += n - 1

    def save_dict(self):
        return {"neg": self.neg, "pos": self.pos, "pro": self.pro, "n_regions": self.n_regions}


def trapz(y, x):
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def get_pixel_scores(hist, limits):
    idx = np.nonzero(hist.neg + hist.pos)[0][::-1]
    fp = np.cumsum(hist.neg[idx]).astype(np.float64)
    tp = np.cumsum(hist.pos[idx]).astype(np.float64)
    res = {}

    fpr_all = np.r_[0.0, np.minimum(fp / fp[-1], 1.0)]
    pro_all = np.r_[0.0, np.minimum(np.cumsum(hist.pro[idx]) / hist.n_regions, 1.0)]
    for lim in limits:
        f_lim = float(np.float32(lim))
        i = int(np.nonzero(fpr_all <= f_lim)[0][-1])
        fpr = fpr_all[:i + 1]
        pro = pro_all[:i + 1]
        if fpr_all[i] < f_lim and i + 1 < fpr_all.size:
            f1, f2 = fpr_all[i], fpr_all[i + 1]
            p1, p2 = pro_all[i], pro_all[i + 1]
            fpr = np.r_[fpr, f_lim]
            pro = np.r_[pro, p1 + (p2 - p1) * (f_lim - f1) / (f2 - f1)]
        res["AUPRO@" + str(round(lim * 100)) + "%"] = trapz(pro, fpr) / fpr[-1]

    res["P-AUROC"] = trapz(np.r_[0.0, tp] / tp[-1], np.r_[0.0, fp] / fp[-1])
    prec = np.r_[(tp / (tp + fp))[::-1], 1.0]
    rec = np.r_[(tp / tp[-1])[::-1], 0.0]
    order = np.argsort(rec, kind="stable")
    res["P-AUPR"] = trapz(prec[order], rec[order])
    res["P-F1max"] = float(np.max(2 * prec * rec / (prec + rec + 1e-10)))
    return res


def calc_f1(tp, fp, fn):
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def get_seg_f1(hist, thr):
    on = np.arange(bins, dtype=np.uint16).view(np.float16).astype(np.float64) > thr
    on[0x7C00:] = False
    tp = hist.pos[on].sum()
    fp = hist.neg[on].sum()
    fn = hist.pos.sum() - tp
    return calc_f1(tp, fp, fn)


def get_class_f1(maxes, labels, thr):
    pred = np.asarray(maxes) > thr
    y = np.asarray(labels).astype(bool)
    tp = (pred & y).sum()
    fp = (pred & ~y).sum()
    fn = (~pred & y).sum()
    return calc_f1(tp, fp, fn)


def get_image_scores(scores, labels):
    from anomalib.metrics import AUPR, AUROC, F1Max

    batch = SimpleNamespace(pred_score=torch.as_tensor(np.asarray(scores, np.float32)),
                            gt_label=torch.as_tensor(np.asarray(labels, np.int64)))
    res = {}
    for name, metric_class in [("I-AUROC", AUROC), ("I-AUPR", AUPR), ("I-F1max", F1Max)]:
        m = metric_class(fields=["pred_score", "gt_label"])
        m.update(batch)
        res[name] = float(m.compute())
    return res
