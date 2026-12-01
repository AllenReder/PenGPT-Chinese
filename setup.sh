#!/bin/bash
# usage: setup.sh [weights]        Every step is skipped when its result is already there.
#   setup.sh weights   what writing needs: PenGPT with pengpt-zh.patch applied, the trained models (weights/, 32 MB,
#                      research use only) and the standard strokes they are told characters by (data/)
#   setup.sh           what training and evaluation need: PenGPT, SDT (its evaluators) and InkFormer (a baseline),
#                      CASIA-OLHWDB1.0-1.2 and the ICDAR 2013 test set (data/raw/, 0.9 GB, research use only), and their
#                      conversion (data/, about 35 minutes and 25 GB of memory)
set -e
cd "$(dirname "$0")"

code() {    # code <directory> <url> <commit>
    [ -d "$1" ] || git clone "$2" "$1"
    git -C "$1" checkout -q "$3"
}
fetch() {   # fetch <url> <directory>
    local to=$2/${1##*/}
    mkdir -p "$2"
    [ -f "$to" ] || { curl -fL --retry 3 -o "$to.part" "$1" && mv "$to.part" "$to"; }
}

if [ ! -d pengpt ]; then
    code pengpt https://github.com/greydanus/pengpt 1f53c20efb2d652c7bba2e7ed80ccfcbdcb6c72c
    git -C pengpt apply ../pengpt-zh.patch
fi
if [ "$1" = weights ]; then
    release=https://github.com/AllenReder/PenGPT-Chinese/releases/download/v0.1
    for size in 5.2M 1.9M 0.83M; do fetch $release/pengpt-chinese-$size.pt weights; done
    fetch $release/glyph_kai.hand.parquet data
    exit
fi

code third_party/SDT https://github.com/dailenson/SDT ba1da572c5c9947a192672e7de639987b878603f
code third_party/InkFormer https://github.com/awei669/InkFormer a77fa8e1e6141decf9ecb7ca942ed5cb18de411f
casia=https://nlpr.ia.ac.cn/databases/Download
for f in Pot1.{0,1,2}{Train,Test}.zip; do fetch $casia/Online/CharData/$f data/raw; done
fetch $casia/competition/competition_POT.zip data/raw
fetch https://raw.githubusercontent.com/skishore/makemeahanzi/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/graphics.txt data/raw

made() { [ -f "$1" ]; }
made data/casia10_12.hand.parquet || python3 scripts/prep_casia.py data/casia10_12.hand.parquet data/raw/Pot1.{0,1,2}{Train,Test}.zip
made data/icdar13.hand.parquet || python3 scripts/prep_casia.py data/icdar13.hand.parquet data/raw/competition_POT.zip
made data/glyph_kai.hand.parquet || python3 scripts/prep_glyphs.py data/glyph_kai.hand.parquet data/raw/graphics.txt \
    data/icdar13.hand.parquet data/casia10_12.hand.parquet
