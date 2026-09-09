#!/bin/bash
# Re-score the two reference systems on the pinned draws, with the evaluator
# used for the CGM run. No decoding: both sets of hypotheses already exist.
#
#   ungated baseline   experiments/decode_AMI_fulltest   -> cgm_random_baseline/
#   voice-branch gate  experiments/decode_AMI_gate_r*    -> gate_random_json/
#
# The voice-branch gate is the tsu-gate implementation (SpeakerRedactionGate);
# scoring it here removes the evaluator as a confound in the comparison.
set -eu
cd "$(dirname "$(readlink -f "$0")")"
: "${TAGSPEECH_DATA:?set TAGSPEECH_DATA to the directory holding the lhotse manifests (see env.example.sh at the repo root)}"
: "${TAGSPEECH_MODELS:?set TAGSPEECH_MODELS to the directory holding the TagSpeech checkpoints and enrollment banks}"

MANIFEST=$TAGSPEECH_DATA/ami/manifests/ami-sdm_test_multiASR.jsonl.gz
DRAWS=experiments/gate_random_draws.json
BASELINE_XML=experiments/decode_AMI_fulltest/greedy_search/xml-outputs-ami-sdm-test-TagSpeech-AMI.txt

mkdir -p experiments/cgm_random_baseline experiments/gate_random_json

N=$(python3 -c "import json;print(len(json.load(open('$DRAWS'))['draws']))")

for i in $(seq 0 $((N-1))); do
  if [ ! -s "experiments/cgm_random_baseline/draw$i.json" ]; then
    python3 evaluate_unlearning.py --xml_file "$BASELINE_XML" --cuts "$MANIFEST" \
      --draws "$DRAWS" --draw-index "$i" --skip-missing \
      --output "experiments/cgm_random_baseline/draw$i.json" \
      > "experiments/cgm_random_baseline/draw$i.txt"
    echo "[draw $i] baseline scored"
  fi

  G=$(ls "experiments/decode_AMI_gate_r$i"/greedy_search/*.txt 2>/dev/null | head -1 || true)
  if [ -n "${G:-}" ] && [ ! -s "experiments/gate_random_json/draw$i.json" ]; then
    python3 evaluate_unlearning.py --xml_file "$G" --cuts "$MANIFEST" \
      --draws "$DRAWS" --draw-index "$i" --skip-missing \
      --output "experiments/gate_random_json/draw$i.json" \
      > "experiments/gate_random_json/draw$i.txt"
    echo "[draw $i] voice-branch gate scored"
  fi
done
