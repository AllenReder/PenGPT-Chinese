# PenGPT-Chinese

[中文](README.zh-CN.md)

PenGPT-Chinese extends [PenGPT](https://github.com/greydanus/pengpt), a small transformer that writes by predicting pen-stroke tokens, to Chinese characters. The model changes as well as the data: it is told which character to write by that character's standard strokes, given as tokens of the same kind as the ink. With under 6M parameters it writes hanzi that a recogniser reads correctly about 98% of the time, including characters that were never in its training set.

![Twelve never-trained characters written by three model sizes and in three hands](docs/samples.svg)

*Twelve characters the models never trained on. Top row: the standard strokes each model is given. Below: three model sizes, then the 5.2M model in the hands of three training writers. First sample of each at temperature 0.7.*

## How it works

![Overview of the method](docs/overview.svg)

PenGPT turns ink into a walk on a grid, merges common runs of moves into 526 tokens, and trains a small decoder to predict the next token. This repository adds three things, as a 335-line patch (`pengpt-zh.patch`):

- **One hanzi is one word**, on a finer grid: 0.0075, about 29 cells to a character's height. The median character is 58 tokens.
- **Standard strokes as the condition** (`--glyph skeleton`). The centre lines of a printed kai character, in stroke order ([Make Me a Hanzi](https://github.com/skishore/makemeahanzi)), go through the same tokenizer and the same embedding table as the ink, and the decoder reads them by cross-attention. There is no glyph encoder and no table with one row per character. A character id (`--text_tokens char`) can be used instead.
- **The pen position restarts at every character** (`--pen_reset`), so the standard strokes and the ink being written share one frame.

A hand is imitated as in PenGPT: a few characters by the same writer go in front of the sequence.

## Results

Trained on CASIA-OLHWDB1.0–1.2 with 500 characters held out (`splits/unseen500.txt`); tested on the 60 writers of ICDAR 2013, none of them in the training set. Every model gets the same 3 reference characters of a writer and writes 60 trained and 30 held-out characters, decoded greedily. Scores come from [SDT](https://github.com/dailenson/SDT)'s released evaluators: **Content** is the share of characters its recogniser reads correctly, **DTW** the distance to the writer's own trajectory, **Style** the share of 15-character groups its writer classifier attributes to the right writer.

| Model | Parameters | Content ↑ | Content ↑, held-out characters | DTW ↓ | Style ↑ |
|---|---|---|---|---|---|
| Real handwriting | | 94.4 | 93.7 | 0 | 99.2 |
| SDT, released weights | 62M | 98.8 | | 0.933 | 41.2 |
| InkFormer, released weights | 36.8M | 93.9 | | 0.860 | 53.8 |
| Ours, standard strokes | 5.2M | 98.8 | 98.2 | 0.880 | 11.7 |
| Ours, standard strokes | 1.9M | 98.8 | 97.4 | 0.889 | 8.8 |
| Ours, standard strokes | 0.83M | 97.6 | 96.9 | 0.915 | 8.8 |
| Ours, character id | 9.2M | 98.9 | 0.1 | 0.888 | 15.9 |

The released SDT and InkFormer weights were trained on every character, so they have no held-out column. With their own 15 references per writer they score 99.2 / 0.888 / 74.6 (SDT) and 95.1 / 0.825 / 86.7 (InkFormer).

![Content Score and DTW against parameter count](docs/results.svg)

| Model | Parameters | Checkpoint | Training, one H200 | Characters/s, Xeon | M5 Pro | M5 Pro with MLX |
|---|---|---|---|---|---|---|
| 8 layers, 192 wide | 5.2M | 20 MB | 22 min | 2.6 | 5.0 | 10.5 |
| 6 layers, 128 wide | 1.9M | 7.4 MB | 20 min | 3.5 | 7.3 | 13.7 |
| 4 layers, 96 wide | 0.83M | 3.3 MB | 16 min | 6.8 | 11.8 | 19.2 |

Training is 60,000 steps at batch 128, timed with the periodic evaluations included. Writing was timed on 4 CPU threads of a Xeon Platinum 8558 and of an Apple M5 Pro, and on the M5 Pro's GPU with MLX.

## Use

Write with the trained models (32 MB, also on [Hugging Face](https://huggingface.co/AllenReder/PenGPT-Chinese)); a CPU is enough:

```bash
pip install -r requirements.txt
./setup.sh weights                      # PenGPT with the patch, and the three models of the tables above
python3 scripts/write.py weights/pengpt-chinese-5.2M.pt "床前明月光疑是地上霜举头望明月低头思故乡" out/poem.png --width 3.0
```

![The output of the write command](docs/write_poem.png)

`write.py` takes `--writer` (a training writer), `--temperature`, `--greedy` and `--seed`. The models write the 6,864 characters that have standard strokes in `data/glyph_kai.hand.parquet`.

On Apple silicon, `pip install mlx` and add `--device mlx` to run the same model on the GPU with [MLX](https://github.com/ml-explore/mlx), 1.6 to 2 times as fast.

Train your own:

```bash
./setup.sh                              # the data (0.9 GB) and its conversion
scripts/train.sh skeleton skel          # the 5.2M model; other kinds and sizes are listed at the top of the script
python3 scripts/write.py out/skel/best.pt "床前明月光" out/x.png
```

`setup.sh` downloads CASIA-OLHWDB1.0–1.2 and the ICDAR 2013 test set from their official site; converting them takes about 35 minutes and 25 GB of memory.

Evaluation needs files that have to be fetched by hand from the links in the SDT and InkFormer READMEs:

| Files | Put in | Needed by |
|---|---|---|
| `Chinese_content_iter30k_acc95.pth`, `Chinese_style_iter60k_acc999.pth` | `data/sdt/` | every evaluation |
| `checkpoint-iter199999.pth`; `Chinese_content.pkl` and `test_style_samples/` of the `CASIA_CHINESE` pack | `data/sdt/`, `data/sdt/CASIA_CHINESE/` | `sdt_baseline.py` |
| `competition_set_pp1.npy`, `stand_zi.npy`, `ar_generator_5000.pth` | `data/inkformer/` | `inkformer_baseline.py` |

```bash
python3 scripts/eval.py out/skel/best.pt out/eval_skel          # --refs 1,3,7,15 for other numbers of references
python3 scripts/sdt_baseline.py out/eval_sdt                    # needs a GPU
python3 scripts/inkformer_baseline.py out/eval_inkformer
```

The test is fixed in `splits/eval_manifest.json`. SDT's `evaluate.py` did not reproduce the paper's accuracy on real handwriting for us as released; the settings that do (padding, point reduction, class order, rendering) are described at the top of `scripts/sdt_metrics.py`.

## Limits

- Every number comes from a single training run. InkFormer's decoding draws a mixture component at random at every step, so its rows move a little between runs.
- Imitating a hand is weak: Style is far below SDT and InkFormer given the same references.
- Sampling is less legible than greedy decoding: at temperature 1.0 the 5.2M model's Content falls to 91.4, and to 86.2 on held-out characters.
- Conditioning on a standard character's trajectory is not new; InkFormer does it with the same Make Me a Hanzi data. What differs here is that the standard strokes share the ink's tokens and embedding, and the size of the model.
- Even with the corrected settings, SDT's Style score for its own weights is 74.6 here against 94.5 in its paper, so Style is only comparable within this table.
- Single characters only.

## License

The code is Apache-2.0, like PenGPT. CASIA-OLHWDB and the ICDAR 2013 test set are for research use only, and so are the released weights, which were trained on them: no commercial use. The standard strokes come from Make Me a Hanzi and are under the Arphic Public License.

The handwriting data is described in: C.-L. Liu, F. Yin, D.-H. Wang, Q.-F. Wang, "CASIA online and offline Chinese handwriting databases", ICDAR 2011, pp. 37–41.

Built on [PenGPT](https://github.com/greydanus/pengpt), [SDT](https://github.com/dailenson/SDT), [InkFormer](https://github.com/awei669/InkFormer), [CASIA-OLHWDB](https://nlpr.ia.ac.cn/databases/handwriting/Home.html) and [Make Me a Hanzi](https://github.com/skishore/makemeahanzi).
