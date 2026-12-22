#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Regenerate the committed diagrams (requires Graphviz) and charts (requires matplotlib).
set -euo pipefail
cd "$(dirname "$0")/.."
for name in architecture evaluation; do
  dot -Tsvg "docs/diagrams/$name.dot" -o "docs/figures/$name.svg"
  dot -Gdpi=150 -Tpng "docs/diagrams/$name.dot" -o "docs/figures/$name.png"
done
python scripts/make_figures.py
