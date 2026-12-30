"""条件を変えて、白いパズルをまとめて解き、結果を 1 行ずつ JSON で出す。

  python3 scripts/measure.py --varies 1.0 0.5 0.25 --seeds 1 2 3 4 5 > result.jsonl
  python3 scripts/measure.py --cells 120 240 --no-fine --order row --fit-ok 4.5 > result_plain.jsonl

  cell   1 ピースの大きさ（画素）       vary     形のばらつき
  top1   正しい相手が、形の点数で 1 位になる辺の割合
  rivals しきい値以下になる相手の数（辺 1 本あたりの平均）
  beamN  点数の合計で比べる方法（残す数 N）で、位置と向きが合った枚数
  back   行き詰まったら戻る方法で、位置と向きが合った枚数（back_tries は試した回数）
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "solver"), os.path.join(ROOT, "simulator")]
import white
from edges import shape_scores
from extract import extract

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--cols", type=int, default=14)
ap.add_argument("--cells", type=int, nargs="+", default=[240])
ap.add_argument("--varies", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--beams", type=int, nargs="+", default=[10, 100, 1000, 10000])
ap.add_argument("--fine", action=argparse.BooleanOptionalAction, default=True, help="輪郭を 1 画素より細かく取る（--no-fine で、1 画素きざみ）")
ap.add_argument("--order", default="frame", choices=("row", "shell", "frame"), help="マスを埋める順番")
ap.add_argument("--fit-ok", type=float, default=6.0)
ap.add_argument("--max-tries", type=int, default=200000)
args = ap.parse_args()
rows, cols = args.rows, args.cols

for cell in args.cells:
    for vary in args.varies:
        for seed in args.seeds:
            out = os.path.join(ROOT, "out", f"m{rows * cols}_c{cell}_v{vary}_s{seed}")
            subprocess.run([sys.executable, os.path.join(ROOT, "simulator", "generate.py"), "--rows", str(rows), "--cols", str(cols),
                            "--seed", str(seed), "--vary", str(vary), "--cell", str(cell), "--out", out], check=True, capture_output=True)
            pieces, _ = extract(cv2.imread(out + "/scene.png"), args.fine)
            truth = json.load(open(out + "/truth.json"))
            fit, types = shape_scores(pieces)
            rec = dict(pieces=len(pieces), cell=cell, vary=vary, seed=seed, fine=args.fine, order=args.order, fit_ok=args.fit_ok)
            with contextlib.redirect_stdout(io.StringIO()):
                rec.update(white.diagnose(pieces, fit, types, truth, args.fit_ok))
            for width in args.beams:
                board, _ = white.beam(fit, types, rows, cols, width, args.order)
                rec[f"beam{width}"] = white.score_white(truth, [white.entry(pieces, c, p, k) for c, (p, k) in board.items()], rows, cols)[0]
                rec[f"total{width}"] = round(white.total_score(fit, board), 2)
            board, _, rec["back_tries"], _ = white.search(fit, types, rows, cols, args.fit_ok, args.max_tries, args.order)
            rec["back"] = white.score_white(truth, [white.entry(pieces, c, p, k) for c, (p, k) in board.items()], rows, cols)[0]
            print(json.dumps(rec), flush=True)
