"""向かい合う 2 本の辺が合うかどうかの点数（小さいほど合う）。白いパズルなので、形のずれだけを見る。"""
import numpy as np

from extract import BLANK, TAB

NO_FIT = 30.0   # 組めない組（出っ張りどうし、へこみどうし、平らな辺、同じピースの辺）の点数


def shape_scores(pieces):
    """すべての辺どうしの点数。fit[ピース a の番号 × 4 + 辺, ピース b の番号 × 4 + 辺]。合う組でおよそ 2"""
    edges = [e for p in pieces for e in p["edges"]]
    types = np.array([e["type"] for e in edges])
    tabs, blanks = np.where(types == TAB)[0], np.where(types == BLANK)[0]
    # へこみを 180 度回して、出っ張りに重ねる（辺の中点を合わせる）。点どうしの距離の、平均と最大を見る
    ca = np.stack([edges[i]["curve"] - [edges[i]["L"] / 2, 0] for i in tabs])
    cb = np.stack([-(edges[j]["curve"] - [edges[j]["L"] / 2, 0])[::-1] for j in blanks])
    la, lb = np.array([edges[i]["L"] for i in tabs]), np.array([edges[j]["L"] for j in blanks])
    lm = 0.5 * (la[:, None] + lb[None, :])
    d = np.linalg.norm(ca[:, None] - cb[None], axis=3)
    shape = (d.mean(2) + 0.5 * d.max(2)) / lm + np.abs(la[:, None] - lb[None, :]) / lm
    # 合う組のふつうの値（行ごと・列ごとの最小値の中央値）が 2 になるように、大きさをそろえる
    shape = 2.0 * shape / max(0.5 * (np.median(shape.min(1)) + np.median(shape.min(0))), 1e-6)
    fit = np.full((len(types), len(types)), NO_FIT)
    fit[np.ix_(tabs, blanks)] = np.minimum(shape, NO_FIT * 0.5)
    fit[np.ix_(blanks, tabs)] = np.minimum(shape, NO_FIT * 0.5).T
    return fit, types.reshape(-1, 4)
