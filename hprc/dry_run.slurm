#!/bin/bash
#SBATCH --job-name=newmodels-dryrun
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:t4:1
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
# ~1 h end-to-end check of BOTH models on the real cluster stack, before the long jobs:
# 300 training steps on GlaS (with validation + resume path), then ONNX -> ModelOpt -> TensorRT for
# FP32 / FP16 / INT8 / mixed, both INT8 variants, on 3 test images, then the sanity checks.
# Everything goes to $SCRATCH/new_models/dryrun (separate from the real runs).
#   sbatch hprc/dry_run.slurm
# Expected: "DRY RUN OK". The checks print FAIL for "coverage" (only 3 test images) - that one is expected.
set -uo pipefail
ENV_PREFIX="${ENV_PREFIX:-$SCRATCH/conda-envs/get-ptq-colab}"
REPO_DIR="${REPO_DIR:-$SCRATCH/GET-PTQ-newmodels}"
GET_DIR="${GET_DIR:-$SCRATCH/GET}"
CODE_DIR="${CODE_DIR:-$SCRATCH/new_models}"
DRY="$SCRATCH/new_models/dryrun"
DS="${DS:-glas}"
export PATH="$ENV_PREFIX/bin:$PATH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$REPO_DIR" || exit 1
echo "=== $(hostname) $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import torch, tensorrt, modelopt; print('torch', torch.__version__, '| trt', tensorrt.__version__, '| modelopt', modelopt.__version__)"
DATA="$GET_DIR/Dataset/$DS"
SPLIT=$(ls "$DATA"/*_train_test_names.pkl | head -1)
SDS="$CODE_DIR/Stable-Diffusion-Seg"
ok=1
step () { echo; echo "=== $*"; "$@" || { echo "FAILED: $*"; ok=0; }; }

step python scripts/train_sdseg.py --code_root "$SDS" --config "$SDS/configs/SDSeg/kseg-ldm-kl-8.yaml" \
  --unet_init "$CODE_DIR/weights/lsun_churches256/model.ckpt" --vae_ckpt "$CODE_DIR/weights/kl-f8/model.ckpt" \
  --data_dir "$DATA" --split_file "$SPLIT" --out "$DRY/ck/sdseg" --max_steps 300 --eval_every 150 --warmup 100 --resume
step python scripts/train_medsegdiff.py --code_root "$CODE_DIR/MedSegDiff" --data_dir "$DATA" --split_file "$SPLIT" \
  --work_dir "$DRY/work/msd" --out "$DRY/ck/medsegdiff_v2" --max_steps 300 --save_interval 150 --val_steps 25

for V in none concat_aware; do
  step python scripts/run_model.py --model sdseg --ckpt "$DRY/ck/sdseg/best.ckpt" --code_root "$SDS" \
    --config "$SDS/configs/SDSeg/kseg-ldm-kl-8.yaml" --dataset "$DS" --data_dir "$DATA" --split_file "$SPLIT" \
    --out "$DRY/results/sdseg_$V" --work_dir "$DRY/work/sdseg_ptq" --int8_variant "$V" --max_test 3 --no_figures
  step python scripts/run_model.py --model medsegdiff_v2 --ckpt "$DRY/ck/medsegdiff_v2/best_ema.pt" \
    --code_root "$CODE_DIR/MedSegDiff" --steps 25 --dataset "$DS" --data_dir "$DATA" --split_file "$SPLIT" \
    --out "$DRY/results/medsegdiff_v2_$V" --work_dir "$DRY/work/msd_ptq" --int8_variant "$V" --max_test 3 --no_figures
done
for d in "$DRY"/results/*; do python scripts/check_run.py "$d"; done   # coverage FAIL expected (3 images)
python - "$DRY/results" <<'PY'
import glob, json, os, sys
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*"))):
    st = {c["check"]: c["status"] for c in json.load(open(os.path.join(d, "checks.json")))}
    bad = [k for k, v in st.items() if v == "FAIL" and k != "coverage"]
    print(f"{os.path.basename(d):28s} {'problems: ' + ', '.join(bad) if bad else 'ok'}")
    if bad:
        sys.exit(1)
PY
[[ $? -eq 0 && $ok -eq 1 ]] && echo "DRY RUN OK" || { echo "DRY RUN FAILED - send this log to Roa"; exit 1; }
