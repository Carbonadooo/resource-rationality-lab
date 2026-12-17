#!/usr/bin/env bash
# Run in the current WSL terminal. Repeat the command to resume.
set -euo pipefail
cd "$(dirname "$0")"
systemctl --user start ollama.service
exec python3 -u -m vat.run_reasoning "$@"
