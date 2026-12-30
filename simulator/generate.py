"""ジグソーパズルを作る。好きな画像をピースに切り、机に並べた画像にする。

  python simulator/generate.py --image photo.png --rows 8 --cols 14 --out out/p112

  作る 1  切れ目を入れる      格子の交点を少しずらす … cut
  作る 2  凸を付ける          辺ごとに、出っ張りかへこみを付ける … tab、edge
  作る 3  バラして机に並べる  1 枚ずつ回して、重ならない場所に置く … main

出力は、バラした画像（scene.png）、完成図（picture.png）、正解（truth.json）。
解く側に渡すのは scene.png と picture.png。truth.json は採点にだけ使う。
"""
import argparse
import json
import os

import cv2
import numpy as np

CELL = 240      # 1 ピースの大きさ（画素）
SPREAD = 2.0    # 机の広さ（ピースを敷き詰めた広さの何倍か）


def smooth(P, n=10):
    """制御点を通るなめらかな曲線（Catmull-Rom）"""
    P = np.vstack([P[0], P, P[-1]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1:i + 3]
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3))
    return np.vstack(out + [P[-2:-1]])


VARY = 0.5      # 形のばらつき（1 で元のまま、0 ですべての凸が同じ形、格子もずらさない）。--vary で変える


def uni(rng, lo, hi, size=None):
    """lo〜hi の乱数。VARY が小さいほど、まん中の値に寄せる"""
    m, w = (lo + hi) / 2, (hi - lo) / 2 * VARY
    return rng.uniform(m - w, m + w, size)


def tab(rng):
    """作る 2  凸を付ける: 辺 1 本ぶんの凸の形（(0,0)→(1,0)、凸は +y 側）。辺ごとに、位置と大きさを乱数で変える"""
    c, h = uni(rng, 0.44, 0.56), uni(rng, 0.18, 0.24)
    nl, nr = uni(rng, 0.055, 0.08, 2)   # 首の幅（左右）
    wl, wr = uni(rng, 0.115, 0.15, 2)   # 頭の幅（左右）
    j = uni(rng, -0.012, 0.012, 2)
    return smooth(np.array([
        [0, 0], [c - nl - 0.12, j[0]], [c - nl * 1.25, 0.02], [c - nl, h * 0.35],
        [c - wl, h * 0.62], [c - wl * 0.6, h * 0.96], [c, h],
        [c + wr * 0.6, h * 0.96], [c + wr, h * 0.62],
        [c + nr, h * 0.35], [c + nr * 1.25, 0.02], [c + nr + 0.12, j[1]], [1, 0]]))


def edge(rng, a, b, flat):
    """作る 2  凸を付ける: 交点 a→b の辺。外周は平らなまま、内側は出っ張りかへこみ（どちらになるかも乱数）"""
    if flat:
        return np.array([a, b])
    t, d = tab(rng), b - a
    return a + t[:, :1] * d + rng.choice([-1, 1]) * t[:, 1:] * np.array([-d[1], d[0]])


def cut(rng, rows, cols, s):
    """作る 1  切れ目を入れる: rows×cols のマスに分け、ピースごとの輪郭（絵柄の中の座標）を返す"""
    v = np.array([[[c * s, r * s] for c in range(cols + 1)] for r in range(rows + 1)], float)
    v[1:-1, 1:-1] += uni(rng, -0.04, 0.04, (rows - 1, cols - 1, 2)) * s  # 格子の交点を少しずらす（マスの 1 辺の 4% まで）
    hor = [[edge(rng, v[r, c], v[r, c + 1], r in (0, rows)) for c in range(cols)] for r in range(rows + 1)]
    ver = [[edge(rng, v[r, c], v[r + 1, c], c in (0, cols)) for c in range(cols + 1)] for r in range(rows)]
    return {(r, c): np.vstack([hor[r][c], ver[r][c + 1], hor[r + 1][c][::-1], ver[r][c][::-1]])
            for r in range(rows) for c in range(cols)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--image", help="絵柄にする画像（省略すると、白いパズル）")
    ap.add_argument("--cell", type=int, default=CELL, help="1 ピースの大きさ（画素）。大きいほど、形を細かく測れる")
    ap.add_argument("--vary", type=float, default=0.5, help="形のばらつき（1 で元のまま、0 ですべての凸が同じ形）")
    ap.add_argument("--desk", default="170,100,40", help="机の色（B,G,R）。ピースと区別しやすい色にする")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    global VARY
    VARY = args.vary
    rng = np.random.default_rng(args.seed)
    rows, cols, s = args.rows, args.cols, args.cell

    # 絵柄を用意する（凸のぶんだけ、外側に余白を足しておく）
    if args.image:
        img = cv2.imread(args.image)  # 縦横のマス数に合わせて、中央を切り抜く
    else:  # 白いパズル: 紙の目のような、ごく弱いむらだけを付ける
        tex = rng.normal(0, 3, (rows * s // 4, cols * s // 4, 3)).astype(np.float32)
        img = np.clip(235 + cv2.resize(tex, (cols * s, rows * s), interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    cw, ch = min(w, h * cols // rows), min(h, w * rows // cols)
    img = img[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw]
    pic = cv2.resize(img, (cols * s, rows * s), interpolation=cv2.INTER_AREA).astype(np.float32)
    pad = int(0.4 * s)
    padded = cv2.copyMakeBorder(pic, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    # 机: ピースと区別しやすい色に、なだらかな色むらを付ける
    n = rows * cols
    area = n * (SPREAD * s) ** 2
    W = int((area * 4 / 3) ** 0.5)
    H = int(area / W)
    bg = np.array(args.desk.split(","), np.float32) + cv2.resize(rng.normal(0, 5, (8, 8, 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]

    # 作る 3  バラして机に並べる: 1 枚ずつ切り出し、好きな角度に回して、ほかと重ならない場所に置く
    polys = cut(rng, rows, cols, s)
    color = np.zeros((H, W, 3), np.float32)
    alpha = np.zeros((H, W), np.float32)
    gap = np.ones((int(0.12 * s),) * 2, np.uint8)
    pieces = []
    for i in rng.permutation(n).tolist():
        r, c = divmod(i, cols)
        poly = polys[r, c] + pad
        x0, y0 = np.floor(poly.min(0)).astype(int) - 2
        x1, y1 = np.ceil(poly.max(0)).astype(int) + 2
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round((poly - [x0, y0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        ang = float(rng.uniform(0, 360))  # 反時計回り（度）
        D = int(np.hypot(*m.shape)) + 4
        M = cv2.getRotationMatrix2D(((x1 - x0) / 2, (y1 - y0) / 2), ang, 1)
        M[:, 2] += D / 2 - np.array([(x1 - x0) / 2, (y1 - y0) / 2])
        rgb = cv2.warpAffine(padded[y0:y1, x0:x1], M, (D, D), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        a = cv2.warpAffine(m, M, (D, D), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        rim = cv2.GaussianBlur(a - cv2.erode(a, np.ones((3, 3), np.uint8), iterations=2), (0, 0), 1)
        rgb = rgb * (1 - 0.35 * rim[..., None])  # 切り口を少し暗くする
        near = cv2.dilate((a > 0.02).astype(np.uint8), gap)
        for _ in range(5000):
            px, py = int(rng.integers(8, W - D - 8)), int(rng.integers(8, H - D - 8))
            if not (near * (alpha[py:py + D, px:px + D] > 0.02)).any():
                break
        else:
            raise SystemExit("置く場所が見つかりません。--spread を大きくしてください")
        roi = np.s_[py:py + D, px:px + D]
        color[roi] = color[roi] * (1 - a[..., None]) + rgb * a[..., None]
        alpha[roi] = np.maximum(alpha[roi], a)
        mo = cv2.moments(a)
        pieces.append(dict(id=i, row=r, col=c, angle=round(ang, 2),
                           x=round(px + mo["m10"] / mo["m00"], 1), y=round(py + mo["m01"] / mo["m00"], 1)))

    # ピースが机に落とす薄い影を付けてから、ピースを重ねる
    shift = np.float32([[1, 0, 0.05 * s], [0, 1, 0.07 * s]])
    sh = cv2.GaussianBlur(cv2.warpAffine(alpha, shift, (W, H)), (0, 0), 0.04 * s)
    scene = bg * (1 - 0.35 * sh[..., None])
    scene = scene * (1 - alpha[..., None]) + color * alpha[..., None]

    os.makedirs(args.out, exist_ok=True)
    cv2.imwrite(f"{args.out}/scene.png", np.clip(scene, 0, 255).astype(np.uint8))
    cv2.imwrite(f"{args.out}/picture.png", pic.astype(np.uint8))
    truth = dict(seed=args.seed, vary=args.vary, cell=s, width=W, height=H, rows=rows, cols=cols, pieces=sorted(pieces, key=lambda q: q["id"]))
    with open(f"{args.out}/truth.json", "w") as f:
        json.dump(truth, f, indent=1)
    print(f"{args.out}/scene.png {W}x{H} pieces={n}")


if __name__ == "__main__":
    main()
