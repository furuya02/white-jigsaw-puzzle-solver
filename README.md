# Solving an all-white jigsaw puzzle by shape alone

This project makes an all-white jigsaw puzzle with no picture and solves it by a program that uses only the shapes of the pieces. You can watch the puzzle being assembled in a browser.

- Making a puzzle: cut a white board, add a tab to every edge, scatter the pieces on a desk
- Solving a puzzle: place only pieces whose shapes fit, in the order four corners → border → inside, and go back when stuck

## Files

| File | Contents |
|---|---|
| simulator/generate.py | Make a white puzzle |
| simulator/score.py | Scoring (compare the answer with the truth) |
| simulator/app.py | Browser UI |
| solver/extract.py | Preparation (separate pieces from the desk, take fine contours, find corners and edges) |
| solver/edges.py | Score of how well the shapes of two edges fit |
| solver/white.py | Solve, and diagnosis against the truth |
| solver/llm.py | Pass the solving record to Claude (Amazon Bedrock) and get a commentary |
| scripts/measure.py | Measure many conditions in one run |

## Requirements

- Python 3.10 or later (tested with 3.10.13, macOS, Apple M2)
- numpy (tested with 2.2.6), opencv-python (tested with 4.10.0)
- anthropic (for Amazon Bedrock; tested with 2.25.0)
- AWS credentials that can call Claude Opus 4.8 on Amazon Bedrock (the screen asks for one commentary each time a puzzle is solved; each call is billed)

Placing the pieces is done locally without calling an LLM. On the command line, AWS is not needed unless you add `--llm`.

## Setup

```bash
git clone https://github.com/furuya02/white-jigsaw-puzzle-solver.git
cd white-jigsaw-puzzle-solver
pip install numpy opencv-python "anthropic[bedrock]"
python3 simulator/app.py
```

The browser opens automatically (http://127.0.0.1:8000).

## How to check

1. Choose the number of pieces and the seed, then press "パズルを作る" (make a puzzle)
2. Press "解く" (solve)
3. Change the playback speed with "速さ". Press "もう一度見る" to replay the same answer

Scattered pieces are shown on the left, the assembly on the right, and the log at the bottom. When finished, the result is shown like "112 / 112 ピース正解", and pieces that differ from the truth turn red. A rectangular white puzzle is also complete when rotated by 180 degrees, so both arrangements are counted as correct.

The settings of the UI are fixed to the following values.

| Item | Value |
|---|---|
| Piece size | 240 pixels |
| Shape variation | 0.5 |
| Contours | Finer than one pixel |
| Placing order | Four corners → border → inside |
| Threshold | 6.0 |

Results with these settings for seeds 1 to 5 (the number of placements includes retries after going back):

| Pieces | Fully solved | Placements |
|---|---|---|
| 28 | 5 of 5 | 28 to 93 |
| 112 | 5 of 5 | 160 to 3,463 |

252 pieces (`--rows 12 --cols 21`) can be tried from the command line. With these settings, 2 of 5 were solved (seeds 4 and 5, 12,677 to 33,759 placements). Seeds 1 to 3 are not solved because the score of a correct pair exceeds the threshold 6.0 somewhere. The UI offers 28 and 112 pieces.

### Command line

Without options, a puzzle is made and solved with the same settings as the UI.

```bash
python3 simulator/generate.py --rows 8 --cols 14 --seed 1 --out out/p112
python3 solver/white.py out/p112/scene.png out/p112/answer.json --truth out/p112/truth.json
```

You can change the settings and compare the results.

```bash
python3 solver/white.py out/p112/scene.png out/p112/answer.json --truth out/p112/truth.json --order row
python3 solver/white.py out/p112/scene.png out/p112/answer.json --truth out/p112/truth.json --no-fine --fit-ok 4.5
python3 solver/white.py out/p112/scene.png out/p112/answer.json --truth out/p112/truth.json --beam 1000
```

| Argument | Meaning | Default |
|---|---|---|
| generate.py --vary | Shape variation (1.0: clearly different per edge, 0.0: all the same shape) | 0.5 |
| generate.py --cell | Size of a piece in pixels | 240 |
| generate.py --image | Picture image (a white puzzle when omitted) | none |
| white.py --order | Placing order. frame: four corners → border → inside, row: row by row from the top left | frame |
| white.py --fine / --no-fine | Take contours finer than one pixel, or in whole pixels | --fine |
| white.py --fit-ok | A piece can be placed when the shape score with its neighbors is at most this value | 6.0 |
| white.py --max-tries | Limit of trials | 200000 |
| white.py --beam | Without going back, move forward while keeping this many arrangements whose total shape score between neighbors is small | 0 (off) |
| white.py --truth | Truth. Prints the score and the diagnosis | none |
| white.py --llm | Pass the solving record to Claude (Amazon Bedrock) and get a commentary. The model can be changed with the environment variable JIGSAW_LLM_MODEL, the region with AWS_REGION | off (the screen always adds it) |

### Measuring many conditions

```bash
python3 scripts/measure.py --varies 1.0 0.5 0.25 --seeds 1 2 3 4 5 > result.jsonl
python3 scripts/measure.py --cells 120 240 --no-fine --order row --fit-ok 4.5 > result_plain.jsonl
```

One line of JSON is printed per puzzle. Generated puzzles stay in `out/` (about 20 MB each for 112 pieces at 240 pixels per piece).

## License

MIT License
