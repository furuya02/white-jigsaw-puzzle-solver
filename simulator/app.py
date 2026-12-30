"""ブラウザの画面。白いジグソーパズルを作って、形だけで解く様子をその場で見る。

  python3 simulator/app.py → http://127.0.0.1:8000

  「パズルを作る」… generate.py（白いパズル。形のばらつきは 0.5、1 ピースは 240 画素）
  「解く」        … solver/white.py。返ってきた手順（置く・外す）を、画面で順に動かす
                    解き方は 1 つに決めてある（四隅 → 外周 → 内側の順に、形が合うピースだけを置き、行き詰まったら戻る）
                    解き終わったら、記録を Claude（Amazon Bedrock）に渡して、実況を書いてもらう（AWS の認証情報が必要）
"""
import json
import os
import subprocess
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

SIZES = {28: (4, 7), 112: (8, 14)}   # ピース数 → 縦横のマス数
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "out", "web")
URL = "http://127.0.0.1:8000"

# 実況を任せるモデル（Amazon Bedrock）。画面には "Opus 4.8" のような名前で出す
MODEL = os.environ.setdefault("JIGSAW_LLM_MODEL", "anthropic.claude-opus-4-8")
MODEL_NAME = MODEL.split("claude-")[-1].replace("-", " ", 1).replace("-", ".").capitalize()

HTML = """<!doctype html><meta charset="utf-8"><title>White Jigsaw Solver</title>
<style>
 body{font-family:system-ui;margin:20px;background:#1e2227;color:#e6e6e6}
 label{margin-right:14px} input,select,button{font-size:15px;padding:4px 8px}
 #info{font-size:20px;margin:10px 0;min-height:28px}
 canvas{width:100%;background:#16191d;border-radius:6px;display:block}
 #stage{position:relative}
 /* ログの欄: 盤面の下。スクロールして前の行を見返せる */
 #con{position:absolute;left:1%;top:71.1%;width:98%;height:27.8%;overflow-y:auto;box-sizing:border-box;padding:6px 12px;
      background:#0e1013;font:13px/1.55 ui-monospace,Menlo,monospace;white-space:pre-wrap;word-break:break-all}
</style>
<h2>White Jigsaw Solver</h2>
<p>
 <label>ピース数 <select id="n"><option>28</option><option selected>112</option></select></label>
 <label>seed <input id="seed" type="number" value="1" style="width:64px"></label>
 <button id="make">パズルを作る</button>
</p>
<p>
 <label>試す回数の上限 <select id="tries"><option>2000</option><option selected>20000</option><option>200000</option></select></label>
 <button id="solve" disabled>解く</button>
 <label>速さ <input id="speed" type="range" min="0" max="100" value="45"></label>
 <button id="replay" disabled>もう一度見る</button>

</p>
<div id="info"></div>

<div id="stage"><canvas id="cv" width="1920" height="900"></canvas><div id="con"></div></div>
<script>
const $ = id => document.getElementById(id), cv = $("cv"), ctx = cv.getContext("2d");
let scene = null, sol = null, sprites = [], t0 = 0, raf = 0, log = [];
$("make").onclick = make;
$("solve").onclick = solve;
$("replay").onclick = () => play();

// 進み具合とエラーは、下のログの欄に出す
const GRAY = "#aeb6bf", GREEN = "#8fd694", RED = "#f08a8a", YELLOW = "#f0c674", CYAN = "#7fd4e8";
let pre = [], lastT = 0;
function say(text, color) { pre.push({text, color: color || GRAY}); draw(lastT); }
async function post(url, body, busy) {
  say(busy);
  let res;
  try { res = await fetch(url, {method: "POST", body}); }
  catch (e) { say("エラー: サーバーに接続できません。python3 simulator/app.py で起動してください", RED); return null; }
  if (!res.ok) { say("エラー: " + await res.text(), RED); return null; }
  return res.json();
}
const load = src => new Promise(ok => { const im = new Image(); im.onload = () => ok(im); im.src = src + "?" + Date.now(); });

// 画面の割り付け: 左にバラした画像、右に組む場所
const L = {x: 20, y: 20, w: 900}, B = {x: 960, y: 20, w: 940, h: 600};
async function make() {
  cancelAnimationFrame(raf); sol = null; pre = []; log = []; $("solve").disabled = $("replay").disabled = true; $("info").textContent = "";
  const q = new URLSearchParams({n: $("n").value, seed: $("seed").value});
  const r = await post("/generate?" + q, null, `パズルを作っています...（白、${$("n").value} ピース、seed ${$("seed").value}）`);
  if (!r) return;
  scene = await load("/out/scene.png");
  $("solve").disabled = false;
  say(`パズルを作った: 縦 ${r.rows} × 横 ${r.cols} = ${r.rows * r.cols} ピース。「解く」を押すと始まる`);
}
async function solve() {
  $("solve").disabled = true;
  cancelAnimationFrame(raf); sol = null; pre = pre.slice(0, 2); log = [];
  const r = await post("/solve?tries=" + $("tries").value, null, "ピースを調べて、解いています...（終わったら、__MODEL__ の実況を待ちます）");
  $("solve").disabled = false;
  if (!r) return;
  sol = r;
  buildLog();
  // ピースごとに、輪郭で切り抜いた絵を作っておく
  sprites = sol.shapes.map(s => {
    const xs = s.poly.map(p => p[0]), ys = s.poly.map(p => p[1]);
    const x0 = Math.floor(Math.min(...xs)) - 2, y0 = Math.floor(Math.min(...ys)) - 2;
    const c = document.createElement("canvas"); c.width = Math.ceil(Math.max(...xs)) - x0 + 4; c.height = Math.ceil(Math.max(...ys)) - y0 + 4;
    const g = c.getContext("2d"); g.beginPath(); s.poly.forEach((p, i) => g[i ? "lineTo" : "moveTo"](p[0] - x0, p[1] - y0)); g.closePath(); g.clip();
    g.drawImage(scene, -x0, -y0);
    return {c, x0, y0};
  });
  play();
}
function play() { cancelAnimationFrame(raf); t0 = performance.now(); $("replay").disabled = false; tick(); }
function tick() { const done = draw((performance.now() - t0) / 1000); if (!done) raf = requestAnimationFrame(tick); }

function piece(p, pos, rot, sc, red) {
  const s = sol.shapes[p], sp = sprites[p];
  ctx.save(); ctx.translate(pos[0], pos[1]); ctx.rotate(-rot * Math.PI / 180); ctx.scale(sc, sc); ctx.translate(-s.ax, -s.ay);
  ctx.drawImage(sp.c, sp.x0, sp.y0);
  if (red) { ctx.globalAlpha = 0.6; ctx.globalCompositeOperation = "source-atop"; ctx.fillStyle = "#f33"; ctx.beginPath(); s.poly.forEach((q, i) => ctx[i ? "lineTo" : "moveTo"](q[0], q[1])); ctx.fill(); }
  ctx.restore();
}
let shownPre = 0, shownLog = 0;
function con(n) {  // ログの欄: 進み具合の行（pre）と、手順の行（log の先頭から n 行）を出す。増えた分だけ足す
  if (pre.length == shownPre && n == shownLog) return;
  const el = $("con"), stick = el.scrollHeight - el.scrollTop - el.clientHeight < 40;  // いちばん下を見ているときだけ、新しい行に付いていく
  let add = log.slice(shownLog, n);
  if (pre.length != shownPre || n < shownLog) { el.textContent = ""; add = pre.concat(log.slice(0, n)); }  // 作り直し
  const frag = document.createDocumentFragment();
  for (const e of add) { const d = document.createElement("div"); d.textContent = e.text; d.style.color = e.color; frag.append(d); }
  el.append(frag);
  shownPre = pre.length; shownLog = n;
  if (stick) el.scrollTop = el.scrollHeight;
}
function draw(t) {
  lastT = t;
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!scene || !sol) con(0);
  if (!scene) return true;
  const ss = Math.min(L.w / scene.width, 620 / scene.height);
  ctx.drawImage(scene, L.x, L.y, scene.width * ss, scene.height * ss);
  if (!sol) return true;
  const cs = Math.min(B.w / (sol.cols + 0.6), B.h / (sol.rows + 0.6)), sb = cs / sol.side;
  const bx = B.x + (B.w - cs * (sol.cols + 0.6)) / 2, by = B.y;
  ctx.fillStyle = "#282c31"; ctx.fillRect(bx, by, cs * (sol.cols + 0.6), cs * (sol.rows + 0.6));
  const home = p => [L.x + sol.shapes[p].ax * ss, L.y + sol.shapes[p].ay * ss];
  const cell = a => [bx + (a.col + 0.8) * cs, by + (a.row + 0.8) * cs];
  // 速さ: 1 秒あたりの手順の数（スライダーは対数）
  const rate = 2 * Math.pow(10, $("speed").value / 100 * 4), fly = Math.min(0.4, 4 / rate);
  const started = Math.min(Math.floor(t * rate) + 1, sol.steps.length);
  const board = new Map(), flying = [], away = new Set();
  let tried = 0, back = 0;
  for (let k = 0; k < started; k++) {
    const st = sol.steps[k], u = Math.min((t - k / rate) / fly, 1);
    if (st.op == "place") { tried++; away.add(st.p); if (u < 1) flying.push([st, u, false]); else board.set(st.p, st); }
    else { back++; board.delete(st.p); if (u < 1) flying.push([st, 1 - u, true]); else away.delete(st.p); }
  }
  for (const [st] of flying) board.delete(st.p);
  // 机: 取り出したピースの場所を机の色で塗る
  ctx.fillStyle = ctx.strokeStyle = sol.desk; ctx.lineWidth = 5;
  for (const p of away) { ctx.beginPath(); sol.shapes[p].poly.forEach((q, i) => ctx[i ? "lineTo" : "moveTo"](L.x + q[0] * ss, L.y + q[1] * ss)); ctx.closePath(); ctx.fill(); ctx.stroke(); }
  const all = started == sol.steps.length && !flying.length;
  for (const a of board.values()) piece(a.p, cell(a), a.rot, sb, all && !good.has(a.p));  // 終わったら、正解と違うピースを赤くする
  for (const [st, u, red] of flying) {
    const e = u * u * (3 - 2 * u), h = home(st.p), c = cell(st);
    piece(st.p, [h[0] + (c[0] - h[0]) * e, h[1] + (c[1] - h[1]) * e], st.rot * e, ss + (sb - ss) * e, red);
  }
  const done = all;
  $("info").textContent = done
    ? `${sol.meta.correct} / ${sol.meta.pieces} ピース正解（置けたのは ${sol.meta.placed} 枚）　解くのにかかった時間 ${sol.meta.seconds.toFixed(2)} 秒　置いた ${tried} 回　外した ${back} 回`
    : `${board.size} / ${sol.meta.pieces} ピース　置いた ${tried} 回　外した ${back} 回`;
  // ログ: いま動いている手順までの行を出す
  let n = 0;
  while (n < log.length && log[n].k < (done ? Infinity : started)) n++;
  con(n);
  return done;
}
// ログの行を、手順の順に作っておく。k は「何番目の手順が始まったら出すか」。手順が多いときは、外した所と節目だけを出す
let good = new Set();
function buildLog() {
  const add = (k, text, color) => log.push({k, text, color});
  const cell = st => `マス (${st.row + 1},${st.col + 1})`, id = st => "#" + String(st.p).padStart(3, "0");
  const m = sol.meta, brief = sol.steps.length > 3000;
  good = new Set(sol.correct);
  log = [];
  add(-1, `準備: 画像からピース ${m.pieces} 枚を切り出し、角と辺を調べた`, GRAY);
  add(-1, `外周のピースの枚数から、縦 ${sol.rows} × 横 ${sol.cols} マスと判断`, GRAY);
  if (brief) add(-1, `手順が ${sol.steps.length} 件あるので、ログは 1,000 件ごとにまとめる`, GRAY);
  sol.steps.forEach((st, k) => {
    if (brief) { if (k && k % 1000 == 0) add(k, `${k} 件目: ${cell(st)} のあたりを試している`, GRAY); return; }
    if (st.op == "place") add(k, `${cell(st)} ← ピース ${id(st)} を置く`, GRAY);
    else add(k, `${cell(st)} × ピース ${id(st)} を外す`, RED);
  });
  const end = sol.steps.length;
  if (m.placed < m.pieces) add(end, `試す回数の上限（${m.tried} 回）に達した、または置けるピースが無くなった`, YELLOW);
  add(end, `完了: ${m.correct} / ${m.pieces} ピース正解（置けたのは ${m.placed} 枚）。解くのにかかった時間 ${m.seconds.toFixed(2)} 秒`, m.correct == m.pieces ? GREEN : RED);
  add(end, `形の点数の合計: この並べ方 ${m.total}、正解の並べ方 ${m.true_total}（小さいほど、形が合っている）`, CYAN);
  add(end, `正しい相手が、形の点数で 1 位になる辺: ${(m.top1 * 100).toFixed(1)}%`, CYAN);
  if (sol.llm) {
    add(end, `[__MODEL__] 実況: ${sol.llm.commentary}`, CYAN);
    add(end, `[__MODEL__] 返事を待った時間 ${sol.llm.seconds} 秒（解く時間には含めていない）`, CYAN);
  }
  if (m.correct < m.pieces) add(end, "赤いピースは、正解と違う場所または向き（180 度回した並べ方も正解として数える）", RED);
}
</script>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self.reply(200, "text/html; charset=utf-8", HTML.replace("__MODEL__", MODEL_NAME).encode())
        f = os.path.join(OUT, os.path.basename(path))  # out/web/ の中のファイルだけ返す
        if not os.path.isfile(f):
            return self.reply(404, "text/plain", b"not found")
        self.reply(200, "application/json" if f.endswith(".json") else "image/png", open(f, "rb").read())

    def do_POST(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        os.makedirs(OUT, exist_ok=True)
        try:
            res = getattr(self, "post_" + url.path.strip("/"))(q, body)
        except Exception as e:
            return self.reply(500, "text/plain; charset=utf-8", str(e).encode())
        self.reply(200, "application/json", json.dumps(res).encode())

    def run(self, cmd):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if r.returncode:
            raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1])
        return r.stdout

    def post_generate(self, q, body):
        rows, cols = SIZES[int(q.get("n", 112))]
        self.run([sys.executable, os.path.join(HERE, "generate.py"), "--seed", str(int(q.get("seed", 1))),
                  "--rows", str(rows), "--cols", str(cols), "--out", OUT])
        for f in ("scene.png.pieces.fine.pkl", "answer.json"):  # 前のパズルの結果を消す
            if os.path.exists(os.path.join(OUT, f)):
                os.remove(os.path.join(OUT, f))
        return dict(rows=rows, cols=cols)

    def post_solve(self, q, body):
        out = self.run([sys.executable, os.path.join(ROOT, "solver", "white.py"), os.path.join(OUT, "scene.png"), os.path.join(OUT, "answer.json"),
                        "--truth", os.path.join(OUT, "truth.json"), "--max-tries", str(int(q.get("tries", 20000))), "--llm"])  # 実況は、いつも LLM に任せる
        ans = json.load(open(os.path.join(OUT, "answer.json")))
        b, g, r = np.median(cv2.imread(os.path.join(OUT, "scene.png"))[::8, ::8].reshape(-1, 3), 0)  # 机の色
        return dict(ans, meta=json.loads(out.strip().splitlines()[-1]), desk=f"rgb({int(r)},{int(g)},{int(b)})")


if __name__ == "__main__":
    try:
        server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)  # 接続ごとに別々に処理する
    except OSError:  # すでに起動している
        print(f"すでに起動しているサーバーがあります（{URL}）。作り直したいときは、そのサーバーを止めてから実行してください")
        webbrowser.open(URL)
        sys.exit()
    print(URL)
    webbrowser.open(URL)
    server.serve_forever()
