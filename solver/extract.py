"""準備: バラした画像から、ピースを 1 枚ずつ取り出して、形を数字にする。

  準備 1  机とピースを分ける … segment、find_pieces
  準備 2  輪郭を細かく取る   … refine（fine=False のときは行わない）
  準備 3  角と辺を調べる     … find_corners、measure
"""
import itertools
import math

import cv2
import numpy as np

FLAT, TAB, BLANK = 0, 1, -1   # 辺の種類: 平ら、出っ張り、へこみ
NPTS = 64                     # 辺 1 本を何点で表すか
# 角の位置を決めるときに、角の両側で直線を当てる範囲（マス 1 辺に対する割合）。細かい輪郭では、角に近い短い範囲にする
CORNER_FIT = {False: (0.03, 0.16), True: (0.02, 0.08)}


# ---------------------------------------------------------------- 準備 1  机とピースを分ける
def distance(img, desk, brightest):
    """机の色との差。机を暗くしただけの色（=ピースの影）は、差が小さくなるようにする"""
    k = np.clip((img * desk).sum(2) / ((desk * desk).sum(2) + 1e-3), 0.3, brightest)
    d = img - k[..., None] * desk
    return np.sqrt((d * d).sum(2))


def smooth_desk(img, piece, sigma):
    """ピース以外の画素だけで、机の色をならす。机の色はなだらかなので、縮小した画像で計算する"""
    w = (~piece).astype(np.float32)
    f = min(1.0, 8.0 / sigma)
    size = (max(int(img.shape[1] * f), 1), max(int(img.shape[0] * f), 1))
    num = cv2.GaussianBlur(cv2.resize(img * w[..., None], size, interpolation=cv2.INTER_AREA), (0, 0), sigma * f)
    den = cv2.GaussianBlur(cv2.resize(w, size, interpolation=cv2.INTER_AREA), (0, 0), sigma * f)
    return cv2.resize(num / np.maximum(den, 1e-3)[..., None], img.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def segment(img):
    """机の色を推定し、色の差が大きい場所をピースとする。戻り値はマスク（ピースが 1）"""
    h, w = img.shape[:2]
    img = cv2.GaussianBlur(img, (0, 0), 1.0).astype(np.float32)
    # 最初の見当: 縮小して大きくぼかすと、ピースが消えて机の色だけが残る
    f = 320.0 / max(h, w)
    desk = cv2.resize(cv2.medianBlur(cv2.resize(img.astype(np.uint8), None, fx=f, fy=f, interpolation=cv2.INTER_AREA), 99), (w, h),
                      interpolation=cv2.INTER_CUBIC).astype(np.float32)
    for _ in range(3):  # ピースと影をよけて机の色を推定し直す、をくり返す
        dist = distance(img, desk, 1.35)
        spread = float(np.median(dist))               # 机の色のばらつき（机が画像の半分以上を占める前提）
        thr = max(9.0, 4.0 * spread)
        piece = cv2.dilate((dist > thr).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        piece |= (img.mean(2) - desk.mean(2)) < -max(6.0, 3 * spread)
        desk = smooth_desk(img, piece, max(h, w) / 30.0)
    dist = distance(img, desk, 1.12)
    rough = (dist > thr).astype(np.uint8)
    # ふちの位置は「近くでいちばん大きい色の差の 4 割」を境目にする（影や色のにじみで、輪郭が外へ太らないように）
    fine = (dist > np.maximum(thr, 0.4 * np.minimum(cv2.dilate(dist, np.ones((7, 7), np.uint8)), 120.0))).astype(np.uint8)
    mask = np.where(cv2.erode(rough, np.ones((9, 9), np.uint8)) > 0, rough, fine).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def find_pieces(mask):
    """マスクをかたまりごとに分ける。かたまり 1 つが、ピース 1 枚。戻り値は輪郭（時計回り）のリスト"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.4 * np.median(areas[areas > 150]):
            continue  # 小さすぎるかたまりは、ピースではない
        x, y, bw, bh = stats[i, :4]
        sub = cv2.copyMakeBorder((lab[y:y + bh, x:x + bw] == i).astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT)
        c = max(cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        c = c[:, 0, :].astype(np.float64) + [x - 2, y - 2]
        if np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]) < 0:
            c = c[::-1].copy()  # 画面で見て時計回りにそろえる
        out.append(c)
    return out


# ---------------------------------------------------------------- 準備 2  輪郭を細かく取る
def refine(img, mask, contours, reach=2.5):
    """輪郭の点を、1 画素より細かい位置に動かす。戻り値は、動かした輪郭のリスト

    find_pieces の輪郭は、境目の画素をたどったもので、位置は画素の単位になっている。
    ふちの画素は、ピースの色と机の色の中間の色なので、輪郭の点ごとに、輪郭と垂直な向きに
    「机の色からの離れ具合」を調べ、ピースの内側の値の半分になる位置へ、点を動かす。"""
    h, w = mask.shape
    f = img.astype(np.float32)
    desk = smooth_desk(f, cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0, max(h, w) / 30.0)
    away = distance(f, desk, 1.12)                                # 机の色からの離れ具合（影の所は小さくなる）
    inner = cv2.erode(mask, np.ones((11, 11), np.uint8)) > 0      # ふちから離れた、ピースの内側
    ts = np.linspace(-reach, reach, 41)                           # 垂直な向きに調べる位置（外側が正）
    out = []
    for c in contours:
        tang = np.gradient(smooth_closed(c, 2.0), axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
        normal = np.stack([tang[:, 1], -tang[:, 0]], 1)           # 時計回りの輪郭なので、これが外向き
        x0, y0, x1, y1 = max(int(c[:, 0].min()) - 6, 0), max(int(c[:, 1].min()) - 6, 0), int(c[:, 0].max()) + 7, int(c[:, 1].max()) + 7
        inside = float(np.median(away[y0:y1, x0:x1][inner[y0:y1, x0:x1]]))
        p = c[:, None, :] + ts[None, :, None] * normal[:, None, :]
        v = cv2.remap(away, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_LINEAR) / inside
        cross = (v[:, :-1] >= 0.5) & (v[:, 1:] < 0.5)             # 内側（半分以上）から外側（半分未満）に変わる所
        k = np.where(cross, np.abs(ts[:-1] + ts[1:])[None], 99).argmin(1)   # 元の位置にいちばん近い変わり目
        i = np.arange(len(c))
        t = ts[k] + (v[i, k] - 0.5) / np.maximum(v[i, k] - v[i, k + 1], 1e-6) * (ts[1] - ts[0])
        out.append(c + np.where(cross[i, k], t, 0.0)[:, None] * normal)
    return out


# ---------------------------------------------------------------- 準備 3  角と辺を調べる
def smooth_closed(pts, sigma):
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    ext = np.concatenate([pts[-r:], pts, pts[:r]])
    return np.stack([np.convolve(ext[:, i], k / k.sum(), mode="valid") for i in range(2)], 1)


def find_corners(contour, area, fit):
    """輪郭から 4 つの角を求める。戻り値は（輪郭の中の位置 4 つ、角の座標 4×2）"""
    n, s = len(contour), math.sqrt(area)              # s: マス 1 辺のおおよその長さ
    pts = smooth_closed(contour, max(1.0, s * 0.012))
    idx = np.arange(n)
    # 角らしさ: 前後に少し離れた点への 2 本の線が、90 度に近く、外に出っ張っていて、両側がまっすぐ
    d = max(4, int(round(s * 0.12)))
    va, vb = pts[(idx - d) % n] - pts, pts[(idx + d) % n] - pts
    na, nb = np.linalg.norm(va, axis=1) + 1e-9, np.linalg.norm(vb, axis=1) + 1e-9
    ang = np.degrees(np.arccos(np.clip((va * vb).sum(1) / (na * nb), -1, 1)))
    half = max(2, d // 2)
    ma, mb = pts[(idx - half) % n] - pts, pts[(idx + half) % n] - pts
    bend = np.maximum(np.abs(ma[:, 0] * va[:, 1] - ma[:, 1] * va[:, 0]) / na, np.abs(mb[:, 0] * vb[:, 1] - mb[:, 1] * vb[:, 0]) / nb) / d
    score = -np.abs(ang - 90.0) / 45.0 - bend * 6.0
    score[(va[:, 0] * vb[:, 1] - va[:, 1] * vb[:, 0] >= 0) | (ang < 50) | (ang > 130)] = -9   # へこんだ点、鋭すぎる点、開きすぎた点
    # 角らしい点を、近いものどうしが重ならないように最大 14 個選ぶ
    cand = []
    for i in np.argsort(-score):
        if score[i] < -1.5 or len(cand) >= 14:
            break
        if all(min((i - j) % n, (j - i) % n) > max(3, int(s * 0.08)) for j in cand):
            cand.append(int(i))
    cand.sort()

    def quality(comb):
        """4 点が、ピースの四隅らしいか: 面積が大きく、角度が 90 度に近く、向かい合う辺の長さがそろっている"""
        q = pts[list(comb)]
        e = np.roll(q, -1, 0) - q
        ln = np.linalg.norm(e, axis=1)
        if ln.min() < 0.45 * s:
            return -1e9
        qa = 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        angs = [math.degrees(math.acos(np.clip(-e[k - 1] / ln[k - 1] @ (e[k] / ln[k]), -1, 1))) for k in range(4)]
        return qa / area - np.abs(np.array(angs) - 90).mean() / 25.0 - (abs(ln[0] - ln[2]) + abs(ln[1] - ln[3])) / s + 0.15 * sum(score[i] for i in comb)

    best = list(max(itertools.combinations(cand, 4), key=quality))
    # 角の両側の輪郭に直線を当て、その交点を角の位置にする
    corners, lo, hi = [], max(2, int(s * fit[0])), max(5, int(s * fit[1]))
    for i in best:
        (c1, d1), (c2, d2) = [(q.mean(0), np.linalg.svd(q - q.mean(0))[2][0]) for q in (contour[(i - np.arange(lo, hi)) % n], contour[(i + np.arange(lo, hi)) % n])]
        a = np.array([d1, -d2]).T
        p = c1 + np.linalg.solve(a, c2 - c1)[0] * d1 if abs(np.linalg.det(a)) > 1e-6 else pts[i]
        corners.append(p if np.linalg.norm(p - pts[i]) <= 0.12 * s else pts[i])
    return best, np.array(corners)


def measure(contour, fit):
    """ピース 1 枚の、4 つの角と 4 本の辺（種類、形）を測る"""
    area = cv2.contourArea(contour.astype(np.float32))
    cidx, corners = find_corners(contour, area, fit)
    n, edges = len(contour), []
    for k in range(4):
        i0, i1 = cidx[k], cidx[(k + 1) % 4]
        poly = contour[np.arange(i0, i1 + 1) if i1 > i0 else np.arange(i0, i1 + n + 1) % n]
        c0, c1 = corners[k], corners[(k + 1) % 4]
        poly = np.concatenate([[c0], poly[1:-1], [c1]])
        L = np.linalg.norm(c1 - c0)
        ux = (c1 - c0) / L
        out = np.array([ux[1], -ux[0]])               # 辺から見て、ピースの外側の向き
        v = (poly - c0) @ out
        # 種類: 角と角を結ぶ線からのずれが小さければ平ら。外に出ていれば出っ張り、内に入っていればへこみ
        kind = FLAT if max(v.max(), -v.min()) < 0.09 * L else TAB if v.max() > -v.min() else BLANK
        # 形: 辺に沿って等間隔に NPTS 点を取り、辺の座標（辺に沿った位置、外側へのずれ）で表す
        seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
        u = np.linspace(0, seg[-1], NPTS)
        rs = np.stack([np.interp(u, seg, poly[:, 0]), np.interp(u, seg, poly[:, 1])], 1)
        curve = np.stack([(rs - c0) @ ux, (rs - c0) @ out], 1)
        edges.append(dict(type=kind, L=L, curve=curve, out=out))
    return dict(x=float(contour[:, 0].mean()), y=float(contour[:, 1].mean()), corners=corners, edges=edges, contour=contour)


def extract(img, fine=True):
    """バラした画像 → ピースのリストと、マスク。fine=False にすると、輪郭を 1 画素きざみのままにする"""
    mask = segment(img)
    contours = find_pieces(mask)
    if fine:
        contours = refine(img, mask, contours)
    return [measure(c, CORNER_FIT[fine]) for c in contours], mask
