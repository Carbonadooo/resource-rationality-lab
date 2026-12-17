#!/usr/bin/env bash
# Run independently of the terminal in the current WSL user session.
set -euo pipefail
cd "$(dirname "$0")"
systemctl --user start ollama.service
systemd-run --user --collect --unit=vat-qwen --working-directory="$PWD" \
    /usr/bin/python3 -u -m vat.run_local "$@"
echo 'Follow progress with journalctl --user -fu vat-qwen'
