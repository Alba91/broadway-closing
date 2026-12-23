#!/usr/bin/env bash
# AI-generated code (Requirement 6.6): written by Claude (Anthropic) at my request,
# "write a script that runs every notebook in order, each from a fresh kernel".
# Runs every stage in order, each notebook from a fresh kernel.
set -e
cd "$(dirname "$0")/notebooks"
for nb in 01_get_data 02_clean_and_build 03_classification 04_clustering 05_regression 06_weeks_observed 07_survival 08_decision 09_sequence_lstm 10_text 11_abandonment_rl 12_figures_tables; do
  echo "== $nb"
  jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
