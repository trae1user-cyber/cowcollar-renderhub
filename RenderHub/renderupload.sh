#!/usr/bin/env sh
# renderupload - send the current CowCollar_v3 model to Render and reload it.
cd "$(dirname "$0")" || exit 1
exec python tools/upload_model.py "$@"
