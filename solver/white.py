"""白いパズルを、辺の形だけで解く（完成図は使わない）。

  python3 solver/white.py <バラした画像> <answer.json> [--truth truth.json]

  何も指定しないと、次の方法で解く（1 ピース 240 画素のパズルに合わせてある）。
    輪郭を 1 画素より細かく取り、四隅 → 外周 → 内側の順に 1 枚ずつ置く。置けるのは、平らな辺が外周に来て、
    もう置いてある隣との形の点数がしきい値（6.0）以下のピースだけ。置けるピースが無くなったら、1 枚戻って、別の候補を試す。

  比べるための切り替え
    --order row     左上から 1 行ずつ置く
    --no-fine       輪郭を 1 画素きざみで取る
    --fit-ok 4.5    しきい値を変える
    --beam 1000     戻らずに、隣どうしの形の点数の合計が小さい並べ方を、決めた数だけ残しながら進む（しきい値は使わない）

--truth を付けると、採点し、正解と照らして調べた結果（正しい相手が 1 位になる割合など）を表示する。
--llm を付けると、解いた記録を Claude（Amazon Bedrock）に渡して、実況を書いてもらう（llm.py。AWS の認証情報が必要）。
"""
import argparse
import json
import math
import os
import pickle
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulator"))
from edges import NO_FIT, shape_scores
from extract import FLAT, extract
from score import score

SIDES = ((-1, 0), (0, 1), (1, 0), (0, -1))   # 上・右・下・左。ピースの辺の番号も、この順（時計回り）


def grid_size(types):
    """平らな辺を持つピースの枚数（= 外周の枚数）と全体の枚数から、縦横のマス数を決める（横長とする）"""
    n, border = len(types), int(((types == FLAT).sum(1) > 0).sum())
    half = (border + 4) / 2                      # 縦 + 横
    rows = round((half - math.sqrt(max(half * half - 4 * n, 0))) / 2)
    return rows, n // max(rows, 1)


def search(fit, types, rows, cols, fit_ok, max_tries, kind):
    """決めた順番で置き、置けなくなったら 1 枚戻る。戻り値は（盤面、手順、試した回数、いちばん進んだ枚数）"""
    n = len(types)
    order = cell_order(rows, cols, kind)
    pk = np.arange(n)[:, None] * 4 + (np.arange(4)[None] + np.arange(4)[:, None, None]) % 4   # pk[辺の向き][ピース, 向き] = 辺の番号
    flat = types.reshape(-1)[pk] == FLAT                                                        # flat[辺の向き][ピース, 向き]
    board, used, steps = {}, np.zeros(n, bool), []

    def fits(cell):
        """このマスに置けるピースと向きを、点数の良い順に"""
        r, c = cell
        ok = ~used[:, None] & np.ones((n, 4), bool)
        for side, (dr, dc) in enumerate(SIDES):
            wall = not (0 <= r + dr < rows and 0 <= c + dc < cols)
            ok &= flat[side] == wall
        total, worst = np.zeros((n, 4)), np.zeros((n, 4))
        for side in range(4):  # もう置いてある隣との、形の点数
            q = (r + SIDES[side][0], c + SIDES[side][1])
            if q in board:
                p2, k2 = board[q]
                e = fit[p2 * 4 + (k2 + side + 2) % 4][pk[side]]
                total, worst = total + e, np.maximum(worst, e)
        ok &= worst <= fit_ok
        ps, ks = np.where(ok)
        return [(int(ps[i]), int(ks[i])) for i in np.argsort(total[ps, ks], kind="stable")]

    stack, tries, deepest = [fits(order[0])], 0, 0
    while stack and tries < max_tries:
        cell = order[len(stack) - 1]
        if not stack[-1]:  # 行き詰まり: 1 枚戻る
            stack.pop()
            if stack:
                cell = order[len(stack) - 1]
                p, k = board.pop(cell)
                used[p] = False
                steps.append(("remove", cell, p, k))
            continue
        p, k = stack[-1].pop(0)
        board[cell], used[p] = (p, k), True
        steps.append(("place", cell, p, k))
        tries += 1
        deepest = max(deepest, len(board))
        if len(board) == len(order):
            break
        stack.append(fits(order[len(stack)]))
    return board, steps, tries, deepest


def cell_order(rows, cols, kind):
    """マスを埋める順番。frame は人のやり方に寄せた順番で、四隅 → 外周（四隅に近い順）→ 内側へ 1 周ずつ。row は左上から 1 行ずつ"""
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    if kind == "frame":
        def key(q):
            d = [abs(q[0] - a) + abs(q[1] - b) for a, b in ((0, 0), (0, cols - 1), (rows - 1, cols - 1), (rows - 1, 0))]
            return min(q[0], q[1], rows - 1 - q[0], cols - 1 - q[1]), min(d), d.index(min(d))
        return sorted(cells, key=key)
    return cells


def beam(fit, types, rows, cols, width, kind):
    """1 通りに決めずに、点数の合計が小さい並べ方を width 通り残しながら、1 マスずつ進む。
    戻り値は（点数の合計がいちばん小さい盤面、マスごとに「その時点で 1 位だった並べ方」の記録）"""
    n = len(types)
    order = cell_order(rows, cols, kind)
    index = {q: i for i, q in enumerate(order)}
    pk = np.arange(n)[:, None] * 4 + (np.arange(4)[None] + np.arange(4)[:, None, None]) % 4   # pk[辺の向き][ピース, 向き] = 辺の番号
    flat = types.reshape(-1)[pk] == FLAT
    placed = np.zeros((1, 0), int)          # placed[並べ方, 何枚目] = ピース × 4 + 向き
    used, cost, history = np.zeros((1, n), bool), np.zeros(1), []
    for t, (r, c) in enumerate(order):
        ok = np.ones((n, 4), bool)
        add = np.zeros((len(cost), n, 4))
        for side, (dr, dc) in enumerate(SIDES):
            ok &= flat[side] == (not (0 <= r + dr < rows and 0 <= c + dc < cols))   # 平らな辺は、外周にだけ
            if index.get((r + dr, c + dc), t) < t:                                   # もう置いてある隣との、形の点数
                q = placed[:, index[r + dr, c + dc]]
                add += fit[q // 4 * 4 + (q % 4 + side + 2) % 4][:, pk[side]]
        total = cost[:, None, None] + add
        total[~(ok[None] & ~used[:, :, None]) | (add >= NO_FIT)] = np.inf
        total = total.reshape(-1)
        keep = np.argpartition(total, min(width, total.size - 1))[:width]
        keep = keep[np.isfinite(total[keep])]
        keep = keep[np.argsort(total[keep], kind="stable")]
        if not len(keep):
            break
        b, pkid = keep // (n * 4), keep % (n * 4)
        placed = np.concatenate([placed[b], pkid[:, None]], 1)
        used = used[b].copy()
        used[np.arange(len(b)), pkid // 4] = True
        cost = total[keep]
        history.append(placed[0].copy())
    board = {order[i]: (int(q) // 4, int(q) % 4) for i, q in enumerate(placed[0])}
    return board, history


def total_score(fit, board):
    """盤面の、隣どうしの点数の合計"""
    return float(sum(fit[p * 4 + (k + side) % 4, board[q][0] * 4 + (board[q][1] + side + 2) % 4]
                     for (r, c), (p, k) in board.items() for side in (1, 2)
                     for q in [(r + SIDES[side][0], c + SIDES[side][1])] if q in board))


def entry(pieces, cell, p, k):
    """ピース 1 枚の置き方。x, y は画像の中の位置、rot は完成形の向きにするために反時計回りに回す角度（度）"""
    pc = pieces[p]
    a = np.radians([90.0 - 90.0 * d - math.degrees(math.atan2(-e["out"][1], e["out"][0])) for d, e in enumerate(np.roll(pc["edges"], -k))])
    rot = np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360
    return dict(p=int(p), x=round(pc["x"], 2), y=round(pc["y"], 2), row=cell[0], col=cell[1], rot=round(float(rot), 2))


def correct_pieces(truth, answer, rows, cols):
    """位置と向きが合ったピースの番号。白いパズルは 180 度回したものも完成形なので、両方で数えて多いほうを採る"""
    turned = [dict(a, row=rows - 1 - a["row"], col=cols - 1 - a["col"], rot=(a["rot"] + 180) % 360) for a in answer]
    return max(([a["p"] for a in ans if score(truth, [a])[0]] for ans in (answer, turned)), key=len)


def score_white(truth, answer, rows, cols):
    """採点。戻り値は（位置と向きが合ったピースの数、ピースの総数）"""
    return len(correct_pieces(truth, answer, rows, cols)), len(truth["pieces"])


def history_steps(order, history):
    """マスごとの「その時点で 1 位の並べ方」の記録を、画面で動かす手順（置く・外す）に直す。
    1 位が入れ替わったときは、変わったマスのピースを外して、置き直す"""
    steps, board = [], {}
    for best in history:
        new = {order[i]: (int(q) // 4, int(q) % 4) for i, q in enumerate(best)}
        for cell in [c for c in board if new[c] != board[c]][::-1]:
            steps.append(("remove", cell, *board.pop(cell)))
        for cell in new:
            if cell not in board:
                board[cell] = new[cell]
                steps.append(("place", cell, *new[cell]))
    return steps


def stage(cell, rows, cols, kind):
    """マスが、解く流れのどの段階に当たるか（実況に渡す記録の区切り）"""
    r, c = cell
    ring = min(r, c, rows - 1 - r, cols - 1 - c)
    if kind != "frame":
        return f"{r + 1} 行目"
    return f"内側 {ring} 周目" if ring else "四隅" if r in (0, rows - 1) and c in (0, cols - 1) else "外周"


def make_record(steps, rows, cols, kind):
    """実況に渡す記録。段階ごとの、マスの数、置いた回数、外した回数"""
    stages = {}
    for cell in cell_order(rows, cols, kind):
        stages.setdefault(stage(cell, rows, cols, kind), dict(マスの数=0, 置いた回数=0, 外した回数=0))["マスの数"] += 1
    for op, cell, p, k in steps:
        stages[stage(cell, rows, cols, kind)]["置いた回数" if op == "place" else "外した回数"] += 1
    return [dict(段階=name, **v) for name, v in stages.items()]


def diagnose(pieces, fit, types, truth, fit_ok):
    """正解と照らして、正しい組なのに置けない場所を調べる"""
    rows, cols = truth["rows"], truth["cols"]
    true = {}  # マス → (ピース, 向き)
    for p, pc in enumerate(pieces):
        t = min(truth["pieces"], key=lambda q: (q["x"] - pc["x"]) ** 2 + (q["y"] - pc["y"]) ** 2)
        cell = (t["row"], t["col"])
        k = min(range(4), key=lambda k: abs((entry(pieces, cell, p, k)["rot"] + t["angle"] + 180) % 360 - 180))
        true[cell] = (p, k)
    print(f"[調査] 取り出せたピース {len(pieces)} 枚 / 正解 {len(truth['pieces'])} 枚、対応がとれたマス {len(true)}")
    bad_flat, bad_fit, vals, ranks = [], [], [], []
    for (r, c), (p, k) in sorted(true.items()):
        for side, (dr, dc) in enumerate(SIDES):
            wall = not (0 <= r + dr < rows and 0 <= c + dc < cols)
            if (types[p, (k + side) % 4] == FLAT) != wall:
                bad_flat.append(((r, c), "上右下左"[side], int(types[p, (k + side) % 4])))
        for side in (1, 2):  # 右と下の隣との点数
            q = (r + SIDES[side][0], c + SIDES[side][1])
            if q in true:
                p2, k2 = true[q]
                row = fit[p * 4 + (k + side) % 4]
                v = row[p2 * 4 + (k2 + side + 2) % 4]
                rank = int((row.reshape(-1, 4).min(1) < v).sum()) + 1   # 正しい相手が、形の点数で何位か（ピース単位）
                vals.append(v), ranks.append(rank)
                if v > fit_ok:
                    bad_fit.append(((r, c), q, round(float(v), 2), rank))
    vals, ranks = np.array(vals), np.array(ranks)
    print(f"[調査] 辺の種類（平ら・出っ張り・へこみ）のまちがい: {len(bad_flat)} 本 {bad_flat[:10]}")
    print(f"[調査] 正しい組の点数: 中央値 {np.median(vals):.2f}、最大 {vals.max():.2f}、しきい値 {fit_ok} を超えた組: {len(bad_fit)} {bad_fit[:10]}")
    print(f"[調査] 正しい相手が 1 位: {(ranks == 1).mean() * 100:.1f}%、3 位以内: {(ranks <= 3).mean() * 100:.1f}%、最下位 {ranks.max()} 位")
    # 正しくない組で、しきい値以下に入ってしまうものの数（1 本の辺あたり）
    inner = fit[fit.min(1) < NO_FIT]
    print(f"[調査] 1 本の辺に対して、しきい値以下になる相手の数: 平均 {(inner <= fit_ok).sum(1).mean():.2f}、最大 {(inner <= fit_ok).sum(1).max()}")
    return dict(bad_flat=len(bad_flat), bad_fit=len(bad_fit), top1=round(float((ranks == 1).mean()), 3),
                rivals=round(float((inner <= fit_ok).sum(1).mean()), 2), true_total=round(total_score(fit, true), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("answer")
    ap.add_argument("--truth", help="正解（採点と、原因の調査に使う）")
    ap.add_argument("--fine", action=argparse.BooleanOptionalAction, default=True, help="輪郭を 1 画素より細かく取る（--no-fine で、1 画素きざみ）")
    ap.add_argument("--fit-ok", type=float, default=6.0, help="隣との形の点数がこれ以下なら、置けると見なす")
    ap.add_argument("--max-tries", type=int, default=200000)
    ap.add_argument("--order", default="frame", choices=("frame", "row"), help="マスを埋める順番")
    ap.add_argument("--beam", type=int, default=0, help="1 以上なら、点数の合計が小さい並べ方をこの数だけ残しながら進む方法で解く")
    ap.add_argument("--llm", action="store_true", help="解いた記録を Claude（Amazon Bedrock）に渡して、実況を書いてもらう")
    args = ap.parse_args()
    cache = args.scene + (".pieces.fine.pkl" if args.fine else ".pieces.pkl")  # ピースを取り出した結果。同じ画像では使い回す
    if not os.path.exists(cache):
        pickle.dump(extract(cv2.imread(args.scene), args.fine), open(cache, "wb"))
    pieces, _ = pickle.load(open(cache, "rb"))
    fit, types = shape_scores(pieces)
    rows, cols = grid_size(types)
    start = time.time()
    if args.beam:
        board, history = beam(fit, types, rows, cols, args.beam, args.order)
        steps = history_steps(cell_order(rows, cols, args.order), history)
        tries, deepest = sum(op == "place" for op, *_ in steps), len(board)
    else:
        board, steps, tries, deepest = search(fit, types, rows, cols, args.fit_ok, args.max_tries, args.order)
    seconds = round(time.time() - start, 2)
    rots = {}  # 同じピース・同じ向きの角度は、1 回だけ計算する

    def put(cell, p, k):
        if (p, k) not in rots:
            rots[p, k] = entry(pieces, cell, p, k)
        return dict(rots[p, k], row=cell[0], col=cell[1])

    # shapes は、画面でピースを動かすための、輪郭と、マスの中心に合わせる点（4 つの角の平均）
    shapes = [dict(ax=round(float(pc["corners"][:, 0].mean()), 1), ay=round(float(pc["corners"][:, 1].mean()), 1),
                   poly=cv2.approxPolyDP(pc["contour"].astype(np.float32), 0.8, True).reshape(-1, 2).round(1).tolist()) for pc in pieces]
    side = float(np.median([np.linalg.norm(pc["corners"] - np.roll(pc["corners"], -1, 0), axis=1).mean() for pc in pieces]))
    ans = dict(rows=rows, cols=cols, side=round(side, 1), shapes=shapes, pieces=[put(cell, p, k) for cell, (p, k) in board.items()],
               steps=[dict(op=op, **put(cell, p, k)) for op, cell, p, k in steps])
    out = dict(pieces=len(pieces), rows=rows, cols=cols, placed=len(board), deepest=deepest, seconds=seconds,
               tried=tries, returned=sum(op == "remove" for op, *_ in steps), total=round(total_score(fit, board), 2))
    if args.truth:
        truth = json.load(open(args.truth))
        ans["correct"] = correct_pieces(truth, ans["pieces"], rows, cols)
        out["correct"] = len(ans["correct"])
        out.update(diagnose(pieces, fit, types, truth, args.fit_ok))
    if args.llm:  # 実況（Amazon Bedrock を呼ぶ。解く時間には含めない）
        import llm
        record = dict(ピース数=len(pieces), 縦=rows, 横=cols, 置いたピース=len(board), 置いた回数=tries, 外した回数=out["returned"],
                      正解したピース=out.get("correct"), 段階ごと=make_record(steps, rows, cols, args.order))
        t = time.time()
        text, tin, tout = llm.commentary(record)
        ans["llm"] = dict(commentary=text, record=record, seconds=round(time.time() - t, 1), input_tokens=tin, output_tokens=tout)
    json.dump(ans, open(args.answer, "w"))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
