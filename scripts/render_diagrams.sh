#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Regenerate the committed diagrams (requires Graphviz) and charts (requires matplotlib).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/architecture_diagram.py                       # fixed node positions, rendered with neato -n2
neato -n2 -Tsvg docs/diagrams/architecture.dot -o docs/figures/architecture.svg
neato -n2 -Gdpi=150 -Tpng docs/diagrams/architecture.dot -o docs/figures/architecture.png
dot -Tsvg docs/diagrams/evaluation.dot -o docs/figures/evaluation.svg
dot -Gdpi=150 -Tpng docs/diagrams/evaluation.dot -o docs/figures/evaluation.png
python scripts/make_figures.py
