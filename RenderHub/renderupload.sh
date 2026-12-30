#!/usr/bin/env sh
# renderupload - upload the model in RenderHub/models to Render and reload it.
cd "$(dirname "$0")" || exit 1
exec python tools/upload_model.py "$@"
