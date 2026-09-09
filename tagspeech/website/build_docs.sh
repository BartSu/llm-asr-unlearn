#!/bin/bash
# Regenerate the published site at the repo root's docs/.
#
# GitHub Pages serves a branch's root or its /docs, never a nested path, which
# is why the build lands there rather than next to this script. The published
# build carries the pre-projector CGM only, and no audio: playback needs
# serve.py to slice recordings, and the page hides it when the index says so.
set -eu
cd "$(dirname "$0")/.."                     # tagspeech/
: "${TAGSPEECH_DATA:?set TAGSPEECH_DATA to the directory holding the lhotse manifests (see env.example.sh at the repo root)}"
: "${TAGSPEECH_MODELS:?set TAGSPEECH_MODELS to the directory holding the TagSpeech checkpoints and enrollment banks}"
ROOT=$(git rev-parse --show-toplevel)
OUT="$ROOT/docs"
DRAWS=${DRAWS:-3}

rm -rf "$OUT"; mkdir -p "$OUT"
python3 website/build_data.py \
  --corpus ami --label "AMI SDM test" --decode_prefix AMI \
  --out "$OUT/data" --no_audio --systems cgmpre --max_draws "$DRAWS"
python3 website/build_data.py \
  --corpus alimeeting --label "AliMeeting far ch0 test" --decode_prefix Ali \
  --baseline_dir experiments/decode_AliMeeting_fulltest \
  --manifest $TAGSPEECH_DATA/alimeeting/manifests/alimeeting-ch0_test_multiASR.jsonl.gz \
  --draws experiments/cgm_ali_draws.json \
  --out "$OUT/data" --no_audio --systems cgmpre --max_draws "$DRAWS"
cp website/index.html website/metrics.js "$OUT/"
touch "$OUT/.nojekyll"
du -sh "$OUT"
