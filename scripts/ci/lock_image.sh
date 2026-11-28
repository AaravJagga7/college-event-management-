#!/usr/bin/env bash
# Re-resolve the inference image lock file from requirements-inference.txt on Python 3.12.
set -euo pipefail
cd "$(dirname "$0")/../.."
{ echo "# Locked image dependencies (resolved on Python 3.12 from requirements-inference.txt). Regenerate: scripts/ci/lock_image.sh"
  docker run --rm -v "$PWD/requirements-inference.txt:/r.txt:ro" python:3.12-slim \
    sh -c 'pip install -q --root-user-action=ignore -r /r.txt >/dev/null && pip freeze'
} > inference_service/requirements.txt
echo "wrote inference_service/requirements.txt"
