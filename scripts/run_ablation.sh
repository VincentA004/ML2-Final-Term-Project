#!/usr/bin/env bash
# Step-count ablation.
# Usage: ACCELERATOR=gpu bash scripts/run_ablation.sh

set -u

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

ACCELERATOR="${ACCELERATOR:-gpu}"
T_VALUES=(5 10 20 48)
SEEDS=(0 1 2)

INPUT_DIR="data/inputs"
OUT_ROOT="results/ablation"
LOG_ROOT="results/ablation/logs"

mkdir -p "$OUT_ROOT" "$LOG_ROOT"

total=0
skipped=0
failed=0
done_count=0

for yaml in "$INPUT_DIR"/*.yaml; do
  pdb_id="$(basename "$yaml" .yaml)"
  for T in "${T_VALUES[@]}"; do
    for S in "${SEEDS[@]}"; do
      total=$((total + 1))
      run_name="T${T}_seed${S}"
      out_dir="$OUT_ROOT/$pdb_id/$run_name"
      log="$LOG_ROOT/${pdb_id}_${run_name}.log"

      if compgen -G "$out_dir/boltz_results_${pdb_id}/predictions/${pdb_id}/*_model_0.cif" > /dev/null \
         || compgen -G "$out_dir/boltz_results_${pdb_id}/predictions/${pdb_id}/*_model_0.pdb" > /dev/null; then
        skipped=$((skipped + 1))
        continue
      fi

      mkdir -p "$out_dir"
      echo "[$(date +%H:%M:%S)] $pdb_id  T=$T  seed=$S" | tee -a "$log"

      if boltz predict "$yaml" \
            --out_dir "$out_dir" \
            --sampling_steps "$T" \
            --seed "$S" \
            --accelerator "$ACCELERATOR" \
            --output_format pdb \
            --model boltz2 \
            --diffusion_samples 1 \
            >> "$log" 2>&1 ; then
        done_count=$((done_count + 1))
      else
        failed=$((failed + 1))
        echo "    ! FAILED (see $log)"
      fi
    done
  done
done

echo
echo "=== ablation summary ==="
echo "  total:   $total"
echo "  done:    $done_count"
echo "  skipped: $skipped"
echo "  failed:  $failed"
