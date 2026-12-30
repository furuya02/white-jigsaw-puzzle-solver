# 真っ白なジグソーパズルを、形だけで解く

絵の無い、真っ白なジグソーパズルを作り、ピースの形だけを手がかりにプログラムで解きます。ブラウザの画面で、組み上がっていく様子を見られます。

- パズルを作る: 白い板に切れ目を入れ、辺ごとに凸を付け、バラして机に並べる
- パズルを解く: 四隅 → 外周 → 内側の順に、形が合うピースだけを置き、行き詰まったら戻る

## 構成

| ファイル | 内容 |
|---|---|
| simulator/generate.py | 白いパズルを作る |
| simulator/score.py | 採点（正解と解答を比べる） |
| simulator/app.py | ブラウザの画面 |
| solver/extract.py | 準備（机とピースを分ける、輪郭を細かく取る、角と辺を調べる） |
| solver/edges.py | 辺どうしの形が合うかの点数 |
| solver/white.py | 解く、正解と照らした調査 |
| solver/llm.py | 解いた記録を Claude（Amazon Bedrock）に渡して、実況を書いてもらう |
| scripts/measure.py | 条件を変えて、まとめて測る |

## 必要なもの

- Python 3.10 以上（動作を確認したのは 3.10.13、macOS、Apple M2）
- numpy（確認したのは 2.2.6）、opencv-python（確認したのは 4.10.0）
- anthropic（Amazon Bedrock 用。確認したのは 2.25.0）
- Amazon Bedrock で Claude Opus 4.8 を呼べる AWS の認証情報（画面では、解き終わるたびに実況を 1 回頼みます。呼び出しごとに利用費がかかります）

ピースを置く処理は、LLM を呼ばずに手元の計算だけで行います。コマンドラインでは、`--llm` を付けなければ AWS は不要です。

## 手順

```bash
git clone https://github.com/furuya02/white-jigsaw-puzzle-solver.git
cd white-jigsaw-puzzle-solver
pip install numpy opencv-python "anthropic[bedrock]"
python3 simulator/app.py
```

ブラウザが自動で開きます（http://127.0.0.1:8000）。

## 動作確認

1. ピース数と seed を選んで「パズルを作る」を押す
2. 「解く」を押す
3. 「速さ」で進み方を変える。「もう一度見る」で、同じ解答をもう一度再生する

左にバラしたピース、右に組み上がっていく様子、下に記録が表示されます。終わると「112 / 112 ピース正解」のように結果が出て、正解と違うピースは赤くなります。長方形の白いパズルは、180 度回した並べ方も完成形なので、どちらも正解として数えます。

画面の設定は、次の値に決めてあります。

| 項目 | 値 |
|---|---|
| 1 ピースの大きさ | 240 画素 |
| 形のばらつき | 0.5 |
| 輪郭 | 1 画素より細かく取る |
| 置く順番 | 四隅 → 外周 → 内側 |
| しきい値 | 6.0 |

この設定で、seed 1〜5 を解いた結果です（置いた回数は、戻ってやり直した分を含みます）。

| ピース数 | 全部正解になった数 | 置いた回数 |
|---|---|---|
| 28 | 5 つ中 5 つ | 28〜93 回 |
| 112 | 5 つ中 5 つ | 160〜3,463 回 |

252 ピース（`--rows 12 --cols 21`）は、コマンドラインで試せます。この設定では 5 つ中 2 つ（seed 4 と 5、12,677〜33,759 回）でした。seed 1〜3 は、正しい組の点数がしきい値 6.0 を超える所があり、解けません。画面で選べるのは 28 と 112 です。

### コマンドラインから使う

何も指定しないと、画面と同じ設定で作り、解きます。

```bash
python3 simulator/generate.py --rows 8 --cols 14 --seed 1 --out out/p112
python3 solver/white.py out/p112/scene.png out/p112/answer.json --truth out/p112/truth.json
```

設定を変えて、結果を比べられます。

```bash
python3 solver/white.py out/p112/scene.png out/p112/answer.json --truth out/p112/truth.json --order row
python3 solver/white.py out/p112/scene.png out/p112/answer.json --truth out/p112/truth.json --no-fine --fit-ok 4.5
python3 solver/white.py out/p112/scene.png out/p112/answer.json --truth out/p112/truth.json --beam 1000
```

| 引数 | 内容 | 既定 |
|---|---|---|
| generate.py --vary | 形のばらつき（1.0 で辺ごとにはっきり違う、0.0 ですべて同じ形） | 0.5 |
| generate.py --cell | 1 ピースの大きさ（画素） | 240 |
| generate.py --image | 絵柄にする画像（省略すると白いパズル） | なし |
| white.py --order | 置く順番。frame は四隅 → 外周 → 内側、row は左上から 1 行ずつ | frame |
| white.py --fine / --no-fine | 輪郭を 1 画素より細かく取るか、1 画素きざみで取るか | --fine |
| white.py --fit-ok | 隣との形の点数がこれ以下なら、置けると見なす | 6.0 |
| white.py --max-tries | 試す回数の上限 | 200000 |
| white.py --beam | 戻らずに、隣どうしの形の点数の合計が小さい並べ方を、この数だけ残しながら進む | 0（使わない） |
| white.py --truth | 正解。採点と調査の結果を表示する | なし |
| white.py --llm | 解いた記録を Claude（Amazon Bedrock）に渡して、実況を書いてもらう。モデルは環境変数 JIGSAW_LLM_MODEL、リージョンは AWS_REGION で変えられる | 付けない（画面では、いつも付ける） |

### まとめて測る

```bash
python3 scripts/measure.py --varies 1.0 0.5 0.25 --seeds 1 2 3 4 5 > result.jsonl
python3 scripts/measure.py --cells 120 240 --no-fine --order row --fit-ok 4.5 > result_plain.jsonl
```

1 つのパズルにつき 1 行の JSON が出ます。作ったパズルは `out/` に残ります（1 ピース 240 画素の 112 ピースで、1 つ約 20 MB）。

## ライセンス

MIT License
