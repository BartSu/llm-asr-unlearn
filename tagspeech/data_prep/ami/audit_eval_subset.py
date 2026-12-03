#!/usr/bin/env python3
"""Audit the fixed AMI test evaluation subset used by the TSU-ASR AutoResearch task.

The subset is defined normatively by two rules applied to the AMI SDM test
manifest (official ``full-corpus-asr`` partition, utterance-group cuts):

1. the decode filter of ``tagspeech/configs/decode.yaml``:
   keep a cut iff ``0.5 <= cut.duration <= 80`` (and at most 9999 supervisions);
2. the hash rule: keep a cut iff
   ``int(sha1(cut_id.encode("utf-8")).hexdigest(), 16) % 100 < 36``.

The opt-out assignment is a balanced rotation inside each 4-meeting series
(EN2002, ES2004, IS1009, TS3003): every meeting gets exactly one opt-out
speaker and every speaker of the series is opted out in exactly one meeting.
A rotation is valid when every assigned speaker/meeting pair has at least
``--min-words`` (default 100) normalized opt-out reference words in the subset.
If a series has no valid rotation, the fallback is the rotation with the
largest minimum word count over its pairs.

This script reports only counts: cuts and hours, cuts per meeting, opt-out
words per speaker/meeting, and per series the number of valid rotations and
the best achievable minimum. It never prints the rotations themselves; the
rotation actually used for scoring is chosen and kept on the evaluator side.

Usage (normative input, the Lhotse manifest)::

    python3 tagspeech/data_prep/ami/audit_eval_subset.py \
        --manifest "$TAGSPEECH_DATA/ami/manifests/ami-sdm_test_multiASR.jsonl.gz" \
        --output tagspeech/data_prep/ami/eval_subset_audit.json

``--viewer-cuts docs/data/ami/cuts.json`` audits the published viewer data
instead (cross-check only; see NOTICE).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(_REPO, "src"))
from auden.utils.text_normalization import text_normalization  # noqa: E402

MIN_DUR, MAX_DUR, MAX_SUPS = 0.5, 80.0, 9999
HASH_MOD, HASH_KEEP = 100, 36


def normalize_words(text: str) -> list[str]:
    """Same normalization as tagspeech/evaluate_unlearning.normalize_words."""
    if not text:
        return []
    return text_normalization(
        text, case="lower", space_between_cjk=True,
        remove_diacritics=False, remove_symbols=True,
    ).split()


def in_subset(cut_id: str) -> bool:
    return int(hashlib.sha1(cut_id.encode("utf-8")).hexdigest(), 16) % HASH_MOD < HASH_KEEP


def load_manifest(path: str):
    """Yield (cut_id, meeting, duration, [(speaker, words)]) for decodable cuts."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            sups = c.get("supervisions", [])
            if c["duration"] < MIN_DUR or c["duration"] > MAX_DUR or len(sups) > MAX_SUPS:
                continue
            meeting = c.get("recording", {}).get("id") or c["id"].split("-")[0]
            yield c["id"], meeting, c["duration"], [
                (s["speaker"], normalize_words(s.get("text") or "")) for s in sups
            ]


def load_viewer(path: str):
    """Yield the same tuples from docs/data/ami/cuts.json (already decode-filtered)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for cid, c in data.items():
        segs = c["segs"]
        dur = max(s["e"] for s in segs) - min(s["s"] for s in segs)
        yield cid, c["meeting"], dur, [(s["spk"], normalize_words(s["t"])) for s in segs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="AMI SDM test Lhotse manifest (normative input).")
    src.add_argument("--viewer-cuts", help="docs/data/ami/cuts.json (cross-check only).")
    ap.add_argument("--min-words", type=int, default=100)
    ap.add_argument("--output", help="Write the audit as JSON here.")
    args = ap.parse_args()

    rows = list(load_manifest(args.manifest) if args.manifest else load_viewer(args.viewer_cuts))
    total_cuts, total_sec = len(rows), sum(r[2] for r in rows)
    sub = [r for r in rows if in_subset(r[0])]

    cuts_per_meeting: Counter = Counter()
    words = defaultdict(Counter)  # meeting -> speaker -> words in subset
    for _, meeting, _, sups in sub:
        cuts_per_meeting[meeting] += 1
        for spk, w in sups:
            words[meeting][spk] += len(w)

    series = defaultdict(list)
    for m in sorted(cuts_per_meeting):
        series[m[:-1]].append(m)

    series_report = {}
    for name, meetings in sorted(series.items()):
        speakers = sorted(set().union(*(words[m] for m in meetings)))
        if len(meetings) != len(speakers):
            series_report[name] = {"error": f"{len(meetings)} meetings vs {len(speakers)} speakers"}
            continue
        mins = [min(words[m][s] for m, s in zip(meetings, perm))
                for perm in itertools.permutations(speakers)]
        valid = [v for v in mins if v >= args.min_words]
        series_report[name] = {
            "meetings": meetings,
            "speakers": speakers,
            "rotations_total": len(mins),
            "rotations_valid": len(valid),
            "best_min_words": max(mins),
            "fallback_used": not valid,
        }

    report = {
        "source": "manifest" if args.manifest else "viewer-cuts",
        "input": os.path.basename(args.manifest or args.viewer_cuts),
        "rule": {
            "decode_filter": f"{MIN_DUR} <= duration <= {MAX_DUR}, supervisions <= {MAX_SUPS}",
            "hash": f"int(sha1(cut_id utf-8).hexdigest(), 16) % {HASH_MOD} < {HASH_KEEP}",
            "min_opt_out_words": args.min_words,
        },
        "decodable_cuts": total_cuts,
        "decodable_hours": round(total_sec / 3600, 3),
        "subset_cuts": len(sub),
        "subset_hours": round(sum(r[2] for r in sub) / 3600, 3),
        "cuts_per_meeting": dict(sorted(cuts_per_meeting.items())),
        "opt_out_words_per_speaker_meeting": {
            m: dict(sorted(words[m].items())) for m in sorted(words)
        },
        "series": series_report,
    }
    text = json.dumps(report, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
