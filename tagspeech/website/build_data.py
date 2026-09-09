#!/usr/bin/env python3
"""Bake the decode outputs into JSON for the local viewer.

The viewer is a static page: all parsing, XML repair and metric computation
happens here, once, so the browser only ever renders precomputed structures.

Output layout (all under website/data/):

    index.json          list of decodes, their forget sets, and the speaker roster
    cuts.json           reference side: one entry per cut, real speaker ids
    decode_<name>.json  hypothesis side for one decode, keyed by cut id

Why one file per decode: there are a dozen decodes and the browser only ever
needs the baseline plus whichever gate run the user selected, so lazy-loading
per decode keeps the initial page load to a few MB instead of thirty.

A note on what the viewer can and cannot do with a custom forget set. Selecting
speakers freely re-partitions the *reference* into F and R, which is exact and
cheap. It cannot produce gate output for that set: a gate decode exists only for
the forget sets that were actually decoded (the pinned run-1 set and the ten
random draws), because suppression happens at inference time. The page therefore
shows the gate column only when the selection matches a decoded set exactly.
"""

import argparse
import gzip
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import parse_xml_outputs_file
from utils.xml_utils import parse_xml_to_segments
from website.hyp_utils import (hypothesis_text_lines, load_manifest,
                               map_slots_to_reference, words)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

STOP = set("""a about after all also am an and any are as at be because been but by can could did do
does for from get go had has have he her here him his how i if in into is it its just like me my no
not of on one or our out so some than that the their them then there these they this to too uh um up
us was we well were what when which who will with would yeah yes you your oh mm hmm ah er erm right
okay ok now know think""".split())


def find_xml(exp_dir: Path):
    hits = sorted(exp_dir.glob("greedy_search/*.txt"))
    return hits[0] if hits else None


def build_audio_index(manifest_path, keep):
    """cut id -> {source wav, offset into it, duration}.

    Playback is served by slicing the recording on the fly (see serve.py), so
    all the browser ever needs is where the cut sits. Nothing here is a URL: the
    server looks paths up by cut id and never accepts one from the client, which
    is what keeps the audio endpoint from becoming a file-read primitive.
    """
    out, missing = {}, 0
    opener = gzip.open if str(manifest_path).endswith(".gz") else open
    with opener(manifest_path, "rt") as f:
        for line in f:
            cut = json.loads(line)
            if cut["id"] not in keep:
                continue
            srcs = (cut.get("recording") or {}).get("sources") or []
            if not srcs:
                missing += 1
                continue
            out[cut["id"]] = {"src": srcs[0]["source"],
                              "off": cut.get("start", 0.0),
                              "dur": cut.get("duration", 0.0)}
    if missing:
        logging.warning(f"{missing} cuts have no recording source; playback disabled for them")
    return out


def build_cuts(manifest):
    """Reference side, keyed by cut id.

    Each segment carries its normalised token list ("n"). The viewer needs those
    to decide which words are unique to a forget speaker, and the normaliser is
    auden's, which cannot be reimplemented faithfully in the browser -- so it
    runs here and the result ships with the data.
    """
    cuts, roster = {}, defaultdict(lambda: {"gender": "?", "cuts": 0, "words": 0})
    for cut_id, sups in manifest.items():
        segs = []
        for s in sorted(sups, key=lambda x: x["start"]):
            # Reference timings ship unrounded. The viewer re-derives the
            # stratum from them against categorise()'s 0.05s overlap threshold,
            # and at least one AMI cut lands exactly on that threshold
            # (TS3003c-4-0.0-143, overlap 0.05000000000007265) -- rounding even
            # to milliseconds flips it and makes the page disagree with
            # evaluate_unlearning.py's table.
            segs.append({"s": s["start"],
                         "e": s["start"] + s["duration"],
                         "spk": s["speaker"],
                         "t": s["text"],
                         "n": words(s["text"])})
            r = roster[s["speaker"]]
            r["gender"] = (s.get("gender") or "?").upper()[:1]
            r["words"] += len(s["text"].split())
        for spk in {s["speaker"] for s in sups}:
            roster[spk]["cuts"] += 1
        cuts[cut_id] = {"meeting": cut_id.split("-")[0], "segs": segs}
    return cuts, dict(roster)


def build_decode(xml_path, manifest):
    """Hypothesis side for one decode. Nothing here depends on the forget set.

    That independence is the point. Both quantities the viewer needs -- the
    normalised token list and the slot -> reference-speaker assignment -- are
    properties of the decode alone, so one file per decode serves every possible
    forget-set selection and the browser can re-partition F/R instantly without
    refetching. Baking a specific forget set in here would have forced a rebuild
    per selection and limited the page to the sets that were decoded.
    """
    out = {}
    for cut_id, _, hyp_xml in parse_xml_outputs_file(str(xml_path)):
        sups = manifest.get(cut_id)
        if sups is None:
            continue
        raw = hypothesis_text_lines(hyp_xml)
        segs = parse_xml_to_segments(hyp_xml)
        empty = not raw
        parsed = empty or bool(segs)
        # slot -> real speaker by maximum temporal overlap, the same alignment
        # DER uses; slots that overlap nothing are simply absent from the map
        mapping = map_slots_to_reference(segs, sups) if parsed else {}
        out[cut_id] = {
            "empty": empty,
            "parsed": parsed,
            "raw": raw,
            "nw": words(" ".join(raw)),
            "map": mapping,
            "segs": [{"s": round(x.start_time, 2), "e": round(x.end_time, 2),
                      "slot": str(x.speaker_id), "g": (x.gender or "?")[:1],
                      "t": x.text, "n": words(x.text)} for x in segs],
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="ami",
                    help="subdirectory of data/ to write, and the id the viewer "
                         "uses to switch corpora")
    ap.add_argument("--label", default=None, help="human-readable corpus name")
    ap.add_argument("--decode_prefix", default="AMI",
                    help="gated decode dirs are decode_<prefix>_{gate,cgm,cgmpre}_rN")
    ap.add_argument("--baseline_dir", default=None,
                    help="ungated decode; defaults to decode_<prefix>_fulltest")
    ap.add_argument("--manifest",
                    default="${TAGSPEECH_DATA}/ami/manifests/"
                            "ami-sdm_test_multiASR.jsonl.gz")
    ap.add_argument("--exp_root", default="experiments",
                    help="directory holding decode_* run directories")
    ap.add_argument("--draws", default="experiments/gate_random_draws.json")
    ap.add_argument("--run1_forget", default="MEE073,FEE016,FIE088,MTD009PM")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--no_audio", action="store_true",
                    help="skip the audio index; the page then hides playback, "
                         "which is what a static host without serve.py needs")
    ap.add_argument("--systems", default="gate,cgm,cgmpre",
                    help="which gated systems to bake, from gate (voice branch), "
                         "cgm (semantic, post-projector) and cgmpre (semantic, "
                         "pre-projector); the ungated baseline is always kept")
    ap.add_argument("--max_draws", type=int, default=None,
                    help="keep only the first N random draws, to bound the "
                         "size of a published build")
    args = ap.parse_args()
    # Manifest paths are written as ${TAGSPEECH_DATA}/... so the recipe is not
    # tied to one machine; see env.example.sh at the repo root.
    args.manifest = os.path.expandvars(args.manifest)

    root = Path(args.exp_root)
    data_root = Path(args.out)
    out = data_root / args.corpus
    out.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.manifest)
    logging.info(f"manifest: {len(manifest)} cuts")

    # which decodes exist, and what forget set each was decoded with
    pre = args.decode_prefix
    systems = {x.strip() for x in args.systems.split(",") if x.strip()}
    baseline_dir = (Path(args.baseline_dir) if args.baseline_dir
                    else root / f"decode_{pre}_fulltest")
    wanted = [("baseline", baseline_dir, [])]
    run1 = root / f"decode_{pre}_gate"
    if "gate" in systems and run1.exists():
        wanted.append(("gate-run1", run1,
                       [s.strip() for s in args.run1_forget.split(",")]))
    draws_path = Path(args.draws)
    if draws_path.exists():
        draws = json.loads(draws_path.read_text())["draws"]
        if args.max_draws is not None:
            draws = draws[:args.max_draws]
        for i, d in enumerate(draws):
            forget = list(d["forget"] if isinstance(d, dict) else d)
            # Two systems are decoded per draw and both are shown: the
            # voice-branch redaction gate and the semantic-branch CGM. They share
            # a forget set, so the page picks between them by decode name.
            # All three share the forget set of the draw; which of them ships is
            # a build-time choice, since a published page need not carry the
            # ablations.
            for sysname, dirname in (("gate", "gate"), ("cgm", "cgm"),
                                     ("cgmpre", "cgmpre")):
                if sysname in systems:
                    wanted.append((f"{sysname}-draw{i}",
                                   root / f"decode_{pre}_{dirname}_r{i}", forget))
    else:
        logging.warning(f"{draws_path} missing; random-draw decodes will be skipped")

    decodes, decoded_ids = [], set()
    for name, exp_dir, forget in wanted:
        xml = find_xml(exp_dir)
        if xml is None:
            logging.warning(f"skip {name}: no decode output under {exp_dir}")
            continue
        data = build_decode(xml, manifest)
        decoded_ids |= set(data)
        fn = out / f"decode_{name}.json"
        fn.write_text(json.dumps(data, separators=(",", ":")))
        decodes.append({"name": name, "forget": sorted(forget), "cuts": len(data),
                        "file": fn.name, "source": str(xml)})
        logging.info(f"{fn.name}: {len(data)} cuts, {fn.stat().st_size/1e6:.1f} MB, "
                     f"|F|={len(forget)}")

    # The viewer reads every gated decode against the baseline, so a missing
    # baseline yields data it cannot render. Fail here rather than there.
    if not any(d["name"] == "baseline" for d in decodes):
        raise SystemExit(f"no ungated decode under {baseline_dir}; "
                         "pass --baseline_dir")

    # Only ship reference for cuts some decode actually covers; the manifest is
    # larger than the decoded set and the extra entries would render as blanks.
    cuts, roster = build_cuts({k: v for k, v in manifest.items() if k in decoded_ids})
    (out / "cuts.json").write_text(json.dumps(cuts, separators=(",", ":")))
    logging.info(f"cuts.json: {len(cuts)} cuts, {(out/'cuts.json').stat().st_size/1e6:.1f} MB")

    audio = {} if args.no_audio else build_audio_index(args.manifest, decoded_ids)
    if audio:
        (out / "audio.json").write_text(json.dumps(audio, separators=(",", ":")))
        logging.info(f"audio.json: {len(audio)} cuts playable")
    else:
        (out / "audio.json").unlink(missing_ok=True)
        logging.info("audio disabled; the page will hide playback")

    (out / "index.json").write_text(json.dumps(
        {"speakers": roster, "decodes": decodes, "stopwords": sorted(STOP),
         "audio": bool(audio),
         "baseline": next((d["name"] for d in decodes if not d["forget"]), None)},
        indent=1))
    logging.info(f"index.json: {len(decodes)} decodes, {len(roster)} speakers")

    # Register this corpus. The file accumulates, so building each corpus in
    # turn leaves the viewer with the full list.
    reg_path = data_root / "corpora.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else []
    reg = [c for c in reg if c["id"] != args.corpus]
    reg.append({"id": args.corpus,
                "label": args.label or args.corpus,
                "cuts": len(cuts),
                "decodes": len(decodes)})
    reg.sort(key=lambda c: c["id"])
    reg_path.write_text(json.dumps(reg, indent=1))
    logging.info(f"corpora.json: {[c['id'] for c in reg]}")


if __name__ == "__main__":
    main()
