#!/usr/bin/env bash
set -euo pipefail

# 1. Install dependencies on Colab
pip install -q -r requirements.txt

# 2. Verify MSN-Lite syntax before spending GPU time
python schema/validate_msn.py data/exp_msn.jsonl

# 3. Run Control (Natural Language CoT)
python train_sft.py \
  --model_id google/gemma-4-E4B \
  --dataset data/control_nl.jsonl \
  --output_dir outputs/gemma4-e4b-control \
  --epochs 3

# 4. Run Experiment (MSN-Lite)
python train_sft.py \
  --model_id google/gemma-4-E4B \
  --dataset data/exp_msn.jsonl \
  --output_dir outputs/gemma4-e4b-msn \
  --epochs 3