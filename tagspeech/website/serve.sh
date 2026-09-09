#!/bin/bash
# Serve the viewer locally. A server is required, not a convenience: the page
# fetches its JSON, and browsers block fetch() from file:// under CORS, so
# double-clicking index.html gives a blank page. serve.py additionally slices
# cut audio on demand for the play buttons.
set -eu
cd "$(dirname "$0")"
# BIND=0.0.0.0 exposes the viewer on the machine's IPs, not just loopback.
exec python3 serve.py --port "${PORT:-8000}" --bind "${BIND:-127.0.0.1}"
