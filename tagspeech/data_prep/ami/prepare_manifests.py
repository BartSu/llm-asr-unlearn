#!/usr/bin/env python3
"""Prepare AMI SDM manifests for TagSpeech, then cut them into supervision groups.

    python3 prepare_manifests.py /path/to/ami

Produces, per split, a CutSet of "utterance groups": each MonoCut is a few seconds
long and carries MULTIPLE supervisions (overlapping speaker turns), which is what
TagSpeech's construct_multi_speaker_xml() expects. The output lands in
<ami-root>/manifests/ami-sdm_{train,dev,test}_multiASR.jsonl.gz, the file names
tagspeech/configs/AMI/data_configs/*.yaml expect under $TAGSPEECH_DATA/ami/.

The train/dev/test partition is lhotse's "full-corpus-asr" (the official AMI ASR
split); nothing here is random. The numbers in the README were produced with
lhotse 1.33.0. Recording paths inside the manifests are absolute, so rerun this
script after moving the audio.
"""
import logging
import sys
from pathlib import Path

from lhotse import CutSet
from lhotse.recipes.ami import prepare_ami

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

if len(sys.argv) != 2:
    sys.exit("usage: prepare_manifests.py <ami-root-dir>")
ROOT = Path(sys.argv[1]).resolve()
OUT = ROOT / "manifests"
OUT.mkdir(exist_ok=True)

# normalize_text="kaldi" uppercases and strips punctuation, matching the manifest
# example in the TagSpeech README ("UH NO THAT'S OKAY SORRY").
manifests = prepare_ami(
    data_dir=ROOT,
    annotations_dir=ROOT / "annotations",
    output_dir=OUT,
    mic="sdm",
    partition="full-corpus-asr",
    normalize_text="kaldi",
)

for split, m in manifests.items():
    cuts = CutSet.from_manifests(
        recordings=m["recordings"], supervisions=m["supervisions"]
    )
    grouped = cuts.trim_to_supervision_groups(max_pause=0.0).to_eager()

    path = OUT / f"ami-sdm_{split}_multiASR.jsonl.gz"
    grouped.to_file(path)

    n_sup = sum(len(c.supervisions) for c in grouped)
    hours = sum(c.duration for c in grouped) / 3600
    print(
        f"[{split}] cuts={len(grouped)}  supervisions={n_sup}  "
        f"hours={hours:.2f}  -> {path}"
    )

print("DONE")
