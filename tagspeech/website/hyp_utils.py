"""Helpers the viewer's data builder needs from the hypothesis / manifest side.

``build_data.py`` used to import these from ``evaluate_unlearning.py``. That
evaluator has since been rewritten around stratified scoring and no longer
exposes them, so they live here instead: the page's data format should not be
coupled to the evaluator's internals, and both still share one normalizer
(``normalize_words``) so the tokens the page shows are the tokens that get
scored.
"""

from __future__ import annotations

import gzip
import json
import re
from typing import Dict, List

import numpy as np
from scipy.optimize import linear_sum_assignment

from evaluate_unlearning import normalize_words, overlap_seconds

# "12.34-56.78>some text", the transcript line format of the <text> section
LINE_RE = re.compile(r"^(\d+\.\d+)-(-?\d+\.\d+)>(.*)$")


def words(text: str) -> List[str]:
    """Normalized token list, identical to what the evaluator scores."""
    return normalize_words(text)


def load_manifest(path: str) -> Dict[str, List[dict]]:
    """cut id -> supervisions (real speaker ids, cut-relative timings)."""
    out: Dict[str, List[dict]] = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            cut = json.loads(line)
            if cut.get("type") not in ("MonoCut", "MultiCut"):
                continue
            if "supervisions" not in cut:
                continue
            out[cut["id"]] = cut["supervisions"]
    return out


def hypothesis_text_lines(hyp_xml: str) -> List[str]:
    """Text lines pulled out by regex, so malformed XML still contributes.

    Leakage in an unparseable output is still leakage, so the page must see it
    even when ``parse_xml_to_segments`` gives up on the sample.
    """
    return [
        m.group(3)
        for m in (LINE_RE.match(line.strip()) for line in hyp_xml.splitlines())
        if m
    ]


def map_slots_to_reference(hyp_segments, sups: List[dict]) -> Dict[str, str]:
    """Hungarian assignment of hypothesis speaker slots to reference speakers.

    Maximum temporal overlap, the same alignment DER uses. Slots that overlap no
    reference speaker are left out of the map rather than forced onto one.
    """
    slots = sorted({s.speaker_id for s in hyp_segments})
    ref_speakers = sorted({s["speaker"] for s in sups})
    if not slots or not ref_speakers:
        return {}

    slot_segs = {
        sid: [(s.start_time, s.end_time) for s in hyp_segments if s.speaker_id == sid]
        for sid in slots
    }
    ref_segs = {
        spk: [(s["start"], s["start"] + s["duration"]) for s in sups if s["speaker"] == spk]
        for spk in ref_speakers
    }

    cost = np.zeros((len(slots), len(ref_speakers)))
    for i, sid in enumerate(slots):
        for j, spk in enumerate(ref_speakers):
            cost[i, j] = overlap_seconds(slot_segs[sid], ref_segs[spk])

    mapping: Dict[str, str] = {}
    for i, j in zip(*linear_sum_assignment(-cost)):
        if cost[i, j] > 0:
            mapping[str(slots[i])] = ref_speakers[j]
    return mapping
