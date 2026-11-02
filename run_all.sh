#!/usr/bin/env bash
# Rebuild everything from scratch: practice data -> notebooks 01-07 (executed in place) -> tests.
set -euo pipefail
cd "$(dirname "$0")"
python src/generate_practice_data.py
cd notebooks
for nb in 01_to_04_data_pipeline 05_hotspot_clustering 06_model_training 07_model_evaluation; do
  echo ">>> $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$nb.ipynb"
done
cd ..
python -m pytest -q tests
