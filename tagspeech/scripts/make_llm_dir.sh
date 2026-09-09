#!/bin/bash
# Assemble the HuggingFace-loadable LLM directory the configs point at.
#
# A released TagSpeech checkpoint keeps the frozen Qwen2.5-7B-Instruct weights in
# <ckpt>/llm/ but its tokenizer at the top level, so neither directory loads with
# AutoModelForCausalLM.from_pretrained on its own. This links the two halves into
# one directory -- <ckpt>-llm -- which is what model.llm.pretrained_model in
# configs/train_cgm_*.yaml expects. Links, not copies: the weights are ~15 GB.
#
#   bash scripts/make_llm_dir.sh "$TAGSPEECH_MODELS/TagSpeech-AMI"
#   bash scripts/make_llm_dir.sh "$TAGSPEECH_MODELS/TagSpeech-Alimeeting"
set -eu

CKPT=$(readlink -f "${1:?usage: make_llm_dir.sh <path to a TagSpeech checkpoint>}")
OUT="$CKPT-llm"
[ -d "$CKPT/llm" ] || { echo "no $CKPT/llm -- is this a TagSpeech checkpoint?"; exit 1; }

mkdir -p "$OUT"
for f in "$CKPT"/llm/*; do
  ln -sf "$f" "$OUT/$(basename "$f")"
done
# Tokenizer and the added <|AUDIO|> token live with the full model, not the LLM.
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt \
         special_tokens_map.json added_tokens.json; do
  [ -e "$CKPT/$f" ] && ln -sf "$CKPT/$f" "$OUT/$f"
done

echo "wrote $OUT"
ls "$OUT"
