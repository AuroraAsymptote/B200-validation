#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
detect_local_images
exec python3 -B -m gb300.preflight "$@"
