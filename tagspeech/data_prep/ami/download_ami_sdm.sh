#!/bin/bash
# Download AMI SDM (Array1-01) audio + manual annotations, 6-way parallel.
#
#   bash download_ami_sdm.sh /path/to/ami
#
# The AMI Meeting Corpus is distributed under CC BY 4.0
# (https://groups.inf.ed.ac.uk/ami/corpus/). Nothing is redistributed here; the
# files are fetched from the corpus's own mirror listed in urls.txt.
set -u
ROOT=${1:?usage: download_ami_sdm.sh <ami-root-dir>}
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT"
ROOT="$(cd "$ROOT" && pwd)"
cd "$ROOT"

fetch() {
  url="$1"
  m=$(basename "$url" | sed 's/\.Array1-01\.wav$//')
  out="$ROOT/$m/audio/$(basename "$url")"
  mkdir -p "$(dirname "$out")"
  # -C - resumes; skip if already complete
  curl -sSL -C - -o "$out" "$url" && echo "ok  $m" || echo "FAIL $m"
}
export -f fetch
export ROOT

xargs -a "$HERE/urls.txt" -P 6 -I{} bash -c 'fetch "$@"' _ {}

echo "--- annotations ---"
curl -sSL -C - -o "$ROOT/ami_public_manual_1.6.2.zip" \
  https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip \
  && echo "ok annotations"
mkdir -p "$ROOT/annotations"
unzip -q -n "$ROOT/ami_public_manual_1.6.2.zip" -d "$ROOT/annotations"

echo "=== AMI DONE ==="
du -sh "$ROOT"
