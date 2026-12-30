"""採点。正解（truth.json）と解答を比べて、位置と向きが合ったピースを数える。

解答の形式（枚数も、縦横のマス数も、解く側が決める）:
  {"pieces": [{"x": 812.0, "y": 455.5, "row": 0, "col": 3, "rot": 123.4}, ...]}
    x, y     バラした画像の中での、そのピースの位置
    row, col 完成形でのマスの位置
    rot      完成形の向きにするために、そのピースを反時計回りに回す角度（度）
"""
ROT_TOL = 20  # 向きが合ったと見なす誤差（度）


def score(truth, answer):
    """戻り値は（位置と向きが合ったピースの数、ピースの総数）"""
    ok, used = 0, set()
    for a in answer:
        # 解く側はピースの番号を知らないので、画像の中の位置がいちばん近い正解のピースと比べる
        t = min(truth["pieces"], key=lambda p: (p["x"] - a["x"]) ** 2 + (p["y"] - a["y"]) ** 2)
        if t["id"] in used or (t["x"] - a["x"]) ** 2 + (t["y"] - a["y"]) ** 2 > (0.5 * truth["cell"]) ** 2:
            continue
        used.add(t["id"])
        ok += (a["row"], a["col"]) == (t["row"], t["col"]) and abs((a["rot"] + t["angle"] + 180) % 360 - 180) <= ROT_TOL
    return ok, len(truth["pieces"])
