#!/usr/bin/env bash
# One-time setup for MedSegDiff-V2 / SDSeg on the cluster. Run on a login node (needs internet).
#   bash hprc/setup_new_models.sh
# Clones the two model repos at the pinned commits the pipeline was tested against, downloads the
# SDSeg initialisation weights, and lists the extra Python packages these two models need.
set -euo pipefail
ENV_PREFIX="${ENV_PREFIX:-$SCRATCH/conda-envs/get-ptq-colab}"
CODE_DIR="${CODE_DIR:-$SCRATCH/new_models}"
mkdir -p "$CODE_DIR" "$CODE_DIR/weights"

clone_pinned () {  # url dir commit
  [[ -d "$2" ]] || git clone -q "$1" "$2"
  git -C "$2" checkout -q "$3"
  echo "$2 @ $(git -C "$2" rev-parse --short HEAD)"
}
clone_pinned https://github.com/SuperMedIntel/MedSegDiff.git      "$CODE_DIR/MedSegDiff"           28b343fddd6bb6dc1bccdaed94ca7ebefe9142f3
clone_pinned https://github.com/lin-tianyu/Stable-Diffusion-Seg.git "$CODE_DIR/Stable-Diffusion-Seg" 0b0aa388a5e2def75abfbef90d7bcfc5c16f2704

W="$CODE_DIR/weights"
if [[ ! -f "$W/kl-f8/model.ckpt" ]]; then
  wget -q -O "$W/kl-f8.zip" https://ommer-lab.com/files/latent-diffusion/kl-f8.zip && unzip -q -o "$W/kl-f8.zip" -d "$W/kl-f8" && rm "$W/kl-f8.zip"
fi
if [[ ! -f "$W/lsun_churches256/model.ckpt" ]]; then
  wget -q -O "$W/lsun.zip" https://ommer-lab.com/files/latent-diffusion/lsun_churches.zip && unzip -q -o "$W/lsun.zip" -d "$W/lsun_churches256" && rm "$W/lsun.zip"
fi
ls -la "$W"/*/model.ckpt

export PATH="$ENV_PREFIX/bin:$PATH"
MISSING=$(python - <<'PY'
import importlib
need = {"einops": "einops", "omegaconf": "omegaconf", "yaml": "pyyaml", "blobfile": "blobfile",
        "batchgenerators": "batchgenerators", "nibabel": "nibabel", "skimage": "scikit-image",
        "medpy": "medpy", "cv2": "opencv-python-headless"}
miss = []
for mod, pkg in need.items():
    try:
        importlib.import_module(mod)
    except Exception:
        miss.append(pkg)
print(" ".join(miss))
PY
)
if [[ -n "$MISSING" ]]; then
  echo "Missing in $ENV_PREFIX: $MISSING"
  echo "Install them (they don't change torch / TensorRT / ModelOpt):  $ENV_PREFIX/bin/pip install $MISSING"
else
  echo "All extra packages present in $ENV_PREFIX"
fi
