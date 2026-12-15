#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
exec python3 galactic_census_gui.py
