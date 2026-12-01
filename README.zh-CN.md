# PenGPT-Chinese

[English](README.md)

PenGPT-Chinese 把 [PenGPT](https://github.com/greydanus/pengpt)（通过预测笔画 token 来写字的小型 Transformer）扩展到汉字。除了数据，模型本身也有改动：告诉它写哪个字的方式，是把这个字的标准笔画编成和手写同一种 token 交给它。模型不到 6M 参数，写出的字约 98% 能被识别器读对，训练时没见过的字也一样。

![三种大小的模型和三种笔迹写的 12 个没训练过的字](docs/samples.svg)

*12 个模型没训练过的字。第一行是给模型的标准笔画，下面依次是三种大小的模型，以及 5.2M 的模型用三位训练集书写者的笔迹写的。每个字都是温度 0.7 下的第一次采样。*

## 做法

![方法总览](docs/overview.svg)

PenGPT 把笔迹变成网格上的一串移动，把常见的移动片段合并成 526 个 token，训练一个小解码器预测下一个 token。本仓库在它上面加了三处改动，是一个 335 行的补丁（`pengpt-zh.patch`）：

- **一个汉字当作一个词**，网格加密到 0.0075，一个字高约 29 格，每个字的 token 数中位数是 58。
- **用标准笔画做条件**（`--glyph skeleton`）。楷体字按笔顺排列的笔画中心线（来自 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)）经过和手写相同的 tokenizer、相同的 embedding 表，由解码器通过交叉注意力读取。没有字形编码器，也没有每字一行的查找表。也可以改用汉字 id（`--text_tokens char`）。
- **笔尖位置在每个字开头归零**（`--pen_reset`），这样标准笔画和正在写的字在同一个坐标系里。

模仿笔迹沿用 PenGPT 的办法：把同一位书写者写的几个字放在序列前面。

## 结果

训练用 CASIA-OLHWDB1.0–1.2，留出 500 个字不参与训练（`splits/unseen500.txt`）；测试用 ICDAR 2013 的 60 位书写者，都不在训练集里。每个模型拿到同一位书写者的同样 3 个参考字，写 60 个训练过的字和 30 个留出的字，贪心解码。分数用 [SDT](https://github.com/dailenson/SDT) 公开的评测器计算：**Content** 是识别器读对的比例，**DTW** 是和这位书写者本人轨迹的距离，**Style** 是书写者分类器看 15 个字后认对的比例。

| 模型 | 参数量 | Content ↑ | Content ↑，留出的字 | DTW ↓ | Style ↑ |
|---|---|---|---|---|---|
| 真实笔迹 | | 94.4 | 93.7 | 0 | 99.2 |
| SDT，公开权重 | 62M | 98.8 | | 0.933 | 41.2 |
| InkFormer，公开权重 | 36.8M | 93.9 | | 0.860 | 53.8 |
| 本仓库，标准笔画 | 5.2M | 98.8 | 98.2 | 0.880 | 11.7 |
| 本仓库，标准笔画 | 1.9M | 98.8 | 97.4 | 0.889 | 8.8 |
| 本仓库，标准笔画 | 0.83M | 97.6 | 96.9 | 0.915 | 8.8 |
| 本仓库，汉字 id | 9.2M | 98.9 | 0.1 | 0.888 | 15.9 |

SDT 和 InkFormer 的公开权重训练时见过全部汉字，所以没有「留出的字」这一栏。按它们各自的设定给 15 个参考时，SDT 是 99.2 / 0.888 / 74.6，InkFormer 是 95.1 / 0.825 / 86.7。

![Content Score 和 DTW 随参数量的变化](docs/results.svg)

| 模型 | 参数量 | 检查点 | 训练，单张 H200 | 每秒写字数，Xeon | M5 Pro | M5 Pro 加 MLX |
|---|---|---|---|---|---|---|
| 8 层，192 维 | 5.2M | 20 MB | 22 分钟 | 2.6 | 5.0 | 10.5 |
| 6 层，128 维 | 1.9M | 7.4 MB | 20 分钟 | 3.5 | 7.3 | 13.7 |
| 4 层，96 维 | 0.83M | 3.3 MB | 16 分钟 | 6.8 | 11.8 | 19.2 |

训练是 6 万步、batch 128，时间包含中途的评估。写字速度分别用 Xeon Platinum 8558 和 Apple M5 Pro 的 4 个 CPU 线程，以及 M5 Pro 的 GPU 加 MLX 测得。

## 使用

用训练好的模型写字（32 MB，[Hugging Face](https://huggingface.co/AllenReder/PenGPT-Chinese) 上也有），有 CPU 就够：

```bash
pip install -r requirements.txt
./setup.sh weights                      # 打好补丁的 PenGPT，以及上面表里的三个模型
python3 scripts/write.py weights/pengpt-chinese-5.2M.pt "床前明月光疑是地上霜举头望明月低头思故乡" out/poem.png --width 3.0
```

![上面那条写字命令的输出](docs/write_poem.png)

`write.py` 可以加 `--writer`（训练集里的书写者）、`--temperature`、`--greedy`、`--seed`。模型能写 `data/glyph_kai.hand.parquet` 里有标准笔画的 6,864 个字。

在 Apple 芯片上，`pip install mlx` 后加 `--device mlx`，就用 [MLX](https://github.com/ml-explore/mlx) 在 GPU 上运行同一个模型，速度是原来的 1.6 到 2 倍。

自己训练：

```bash
./setup.sh                              # 数据（0.9 GB）及其转换
scripts/train.sh skeleton skel          # 5.2M 的模型；其他条件和大小见脚本开头
python3 scripts/write.py out/skel/best.pt "床前明月光" out/x.png
```

`setup.sh` 从官方站点下载 CASIA-OLHWDB1.0–1.2 和 ICDAR 2013 测试集，转换约需 35 分钟和 25 GB 内存。

评测还需要几个文件，要按 SDT 和 InkFormer 的 README 给的链接手工下载：

| 文件 | 放到 | 谁需要 |
|---|---|---|
| `Chinese_content_iter30k_acc95.pth`、`Chinese_style_iter60k_acc999.pth` | `data/sdt/` | 所有评测 |
| `checkpoint-iter199999.pth`；数据包 `CASIA_CHINESE` 里的 `Chinese_content.pkl` 和 `test_style_samples/` | `data/sdt/`、`data/sdt/CASIA_CHINESE/` | `sdt_baseline.py` |
| `competition_set_pp1.npy`、`stand_zi.npy`、`ar_generator_5000.pth` | `data/inkformer/` | `inkformer_baseline.py` |

```bash
python3 scripts/eval.py out/skel/best.pt out/eval_skel          # 加 --refs 1,3,7,15 可以改参考字的个数
python3 scripts/sdt_baseline.py out/eval_sdt                    # 需要 GPU
python3 scripts/inkformer_baseline.py out/eval_inkformer
```

测试内容固定在 `splits/eval_manifest.json`。SDT 的 `evaluate.py` 按原样运行，在我们这里得不到论文报告的真实笔迹准确率；能得到的设置（补齐方式、点的精简、类别顺序、渲染）写在 `scripts/sdt_metrics.py` 的开头。

## 不足

- 每个数字都只来自一次训练。InkFormer 的解码每一步随机取一个混合分量，它那两行重跑会有小幅出入。
- 笔迹模仿弱：给同样的参考字，Style 远低于 SDT 和 InkFormer。
- 采样解码的可读性不如贪心：温度 1.0 时 5.2M 模型的 Content 降到 91.4，留出的字降到 86.2。
- 用标准字的轨迹做条件不是新做法，InkFormer 已经这样做，用的也是 Make Me a Hanzi。这里的不同是标准笔画和手写共用同一套 token 和 embedding，以及模型的大小。
- 即使用修正后的设置，SDT 自己的权重在这里的 Style 是 74.6，论文里是 94.5，所以 Style 只适合在这张表内部比较。
- 只做了单字。

## 许可

代码以 Apache-2.0 发布，和 PenGPT 相同。CASIA-OLHWDB 和 ICDAR 2013 测试集只能用于学术研究，发布的权重是用它们训练的，同样只能用于研究，不得商用。标准笔画来自 Make Me a Hanzi，按 Arphic Public License 发布。

手写数据见：C.-L. Liu, F. Yin, D.-H. Wang, Q.-F. Wang, "CASIA online and offline Chinese handwriting databases", ICDAR 2011, pp. 37–41。

本仓库建立在 [PenGPT](https://github.com/greydanus/pengpt)、[SDT](https://github.com/dailenson/SDT)、[InkFormer](https://github.com/awei669/InkFormer)、[CASIA-OLHWDB](https://nlpr.ia.ac.cn/databases/handwriting/Home.html) 和 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi) 之上。
