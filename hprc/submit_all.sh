#!/usr/bin/env bash
# Submit everything for MedSegDiff-V2 and SDSeg in one go, with Slurm dependencies:
#   training (chained resubmissions, each resumes the previous) -> PTQ (both INT8 variants) -> checks
#
#   bash hprc/submit_all.sh                                   # both models, all four datasets
#   bash hprc/submit_all.sh sdseg "busi glas"                 # a subset
#   CALIB_SEEDS="0 1 2" bash hprc/submit_all.sh sdseg bus     # + calibration-seed ablation
#
# A chained training job whose model is already finished exits at once, so extra links cost nothing.
# Progress: bash hprc/status.sh
set -euo pipefail
MODELS="${1:-sdseg medsegdiff_v2}"
DATASETS="${2:-bus busi glas kvasir-instrument}"
CALIB_SEEDS="${CALIB_SEEDS:-0}"
REPO_DIR="${REPO_DIR:-$SCRATCH/GET-PTQ-newmodels}"
cd "$REPO_DIR"
mkdir -p "$SCRATCH/new_models/logs"
LOG="--output=$SCRATCH/new_models/logs/%x-%j.out"
for MODEL in $MODELS; do
  # 10 h per job: SDSeg ~3 h needs 1; MedSegDiff-V2 may need several (one link = 10 h)
  if [[ "$MODEL" == "sdseg" ]]; then LINKS="${LINKS_SDSEG:-2}"; else LINKS="${LINKS_MSD:-4}"; fi
  for DS in $DATASETS; do
    dep=""
    for ((i = 1; i <= LINKS; i++)); do
      jid=$(sbatch --parsable $LOG --job-name="train-$MODEL-$DS" ${dep:+--dependency=afterany:$dep} \
            --export=ALL hprc/train_new_model.slurm "$MODEL" "$DS")
      dep=$jid
    done
    for CS in $CALIB_SEEDS; do
      pj=$(sbatch --parsable $LOG --job-name="ptq-$MODEL-$DS-s$CS" --dependency=afterany:$dep \
           --export=ALL hprc/run_new_model_ptq.slurm "$MODEL" "$DS" "$CS")
      echo "$MODEL $DS: training chain ending in job $dep ($LINKS links), PTQ seed $CS job $pj"
    done
  done
done
echo "Logs: $SCRATCH/new_models/logs   Progress: bash hprc/status.sh"
