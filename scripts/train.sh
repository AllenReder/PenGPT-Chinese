#!/bin/bash
# usage: train.sh <kind> <run-name> [extra `pengpt.py train` flags...]          choose the GPU with CUDA_VISIBLE_DEVICES
#
# kind is what tells the model which character to write:
#   skeleton      the character's standard strokes, and nothing else (the recommended one)
#   id            one learned vector per character
#
# Trains on CASIA-OLHWDB1.0-1.2 without the 500 characters of splits/unseen500.txt, with PenGPT's `mix` recipe
# (8 layers, 192 wide, 60,000 steps, batch 128) on a 0.0075 grid, about 29 cells to a character's height.
# Smaller models: add --n_layer 6 --n_embd 128, or --n_layer 4 --n_embd 96 --n_head 2.
# The checkpoint goes to out/<run-name>/best.pt.
set -e
kind=$1; name=$2; shift 2
case $kind in
  skeleton) told="--text_tokens byte --pen_reset --glyph skeleton --glyph_file ../data/glyph_kai.hand.parquet --glyph_len 144 --glyph_drop 0 --text_drop 1";;
  id)       told="--text_tokens char";;
  *)        echo "kind must be skeleton or id"; exit 1;;
esac
cd "$(dirname "$0")/../pengpt"
exec python3 pengpt.py train --preset mix \
  --dataset ../data/casia10_12.hand.parquet --exclude ../splits/unseen500.txt $told \
  --grid 0.0075 --max_seq_length 512 \
  --showcase '你 好 世 界|天 地 人 和|我 爱 中 文' --showcase_source '' \
  --eval_every 5000 --sample_every 20000 --out_dir "../out/$name" "$@"
