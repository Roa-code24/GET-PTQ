"""Collect every model's results into the paper tables (Table 1: main results, Table 2: stage ablation).

Reads each run folder's summary.csv + environment.csv (written by experiments.py, the cluster
version, or multistage.py) and writes CSV, Markdown and LaTeX (booktabs) tables.

Rules, so every model is compared the same way:
* only runs on the whole test set (n_test == n_test_full) are used; subsets are skipped
* copies such as "summary(1).csv" (older downloads) are ignored
* baseline = TensorRT FP32 engine of the same run; Δ, speedup and size ratio are relative to it
* if a model/dataset has more than one INT8 variant (e.g. GMS none vs concat_aware), the one
  named by --variant MODEL=VARIANT is used, otherwise "none"; the alternatives are listed

Example:
  python scripts/combine_results.py --roots results ~/Downloads/drive-download-*/ \
      --variant gms=concat_aware --out tables/
"""
import argparse
import glob
import os
import re

import pandas as pd

MODEL_NAMES = {"get": "GET", "gms": "GMS", "gss": "GSS", "medsegdiff_v2": "MedSegDiff-V2", "sdseg": "SDSeg"}
DATASET_NAMES = {"bus": "BUS", "busi": "BUSI", "glas": "GlaS", "kvasir-instrument": "Kvasir-Inst.", "ham10000": "HAM10000"}
MODEL_ORDER = ["get", "gms", "gss", "medsegdiff_v2", "sdseg"]
DATASET_ORDER = ["bus", "busi", "glas", "kvasir-instrument", "ham10000"]


def read_env(folder):
    p = os.path.join(folder, "environment.csv")
    if not os.path.isfile(p):
        return {}
    s = pd.read_csv(p, header=None, index_col=0).iloc[:, 0]
    return {str(k): str(v) for k, v in s.items()}


def discover(roots):
    runs = []
    for root in roots:
        for path in glob.glob(os.path.join(os.path.expanduser(root), "**", "summary.csv"), recursive=True):
            folder = os.path.dirname(path)
            env = read_env(folder)
            s = pd.read_csv(path)
            model = env.get("model") or (s["model"].iloc[0] if "model" in s else None)
            if not model or "fp32" not in set(s.config):
                print(f"skip (no model id or no FP32 row): {folder}")
                continue
            n_test, n_full = env.get("n_test"), env.get("n_test_full")
            if n_test and n_full and n_test != n_full:
                print(f"skip (test subset {n_test}/{n_full}): {folder}")
                continue
            runs.append({"model": model, "dataset": env.get("dataset"), "variant": env.get("int8_variant", "none"),
                         "eval_policy": env.get("eval_policy", ""), "gpu": env.get("gpu", ""),
                         "tensorrt": env.get("tensorrt", ""), "run_id": env.get("run_id", ""),
                         "folder": folder, "summary": s})
    return runs


def choose(runs, variant_pref):
    chosen = {}
    for r in runs:
        key = (r["model"], r["dataset"])
        want = variant_pref.get(r["model"], "none")
        cur = chosen.get(key)
        if cur is None:
            chosen[key] = r
        elif cur["variant"] != want and r["variant"] == want:
            chosen[key] = r
        elif cur["variant"] == r["variant"] and r["run_id"] > cur["run_id"]:
            chosen[key] = r  # newest run of the same variant
    for (m, d), r in sorted(chosen.items()):
        others = sorted({x["variant"] for x in runs if (x["model"], x["dataset"]) == (m, d)} - {r["variant"]})
        note = f" (also available: {', '.join(others)})" if others else ""
        print(f"{m:14s} {d:18s} variant={r['variant']:12s} {r['folder']}{note}")
    return chosen


def row(s, slug):
    s = s.set_index("config")
    return s.loc[slug] if slug in s.index else None


def table1(chosen):
    rows = []
    for (m, d), r in chosen.items():
        s = r["summary"]
        f32, f16, i8 = row(s, "fp32"), row(s, "fp16"), row(s, "int8_all")
        mix = row(s, "mix_int8_fp16")
        rec = {"model": m, "dataset": d, "variant": r["variant"], "gpu": r["gpu"], "tensorrt": r["tensorrt"],
               "n_images": int(f32.n_images)}
        for tag, x in (("fp32", f32), ("fp16", f16), ("int8", i8), ("int8fp16", mix)):
            if x is None:
                continue
            rec[f"{tag}_dice"] = 100 * x.dice_mean
            rec[f"{tag}_hd95"] = x.hd95_mean
            rec[f"{tag}_ddice"] = 100 * x.delta_dice_vs_fp32
            rec[f"{tag}_agree"] = x.mask_agreement_dice
            rec[f"{tag}_ms"] = x.latency_total_ms
            rec[f"{tag}_speedup"] = x.speedup_vs_fp32
            rec[f"{tag}_mb"] = x.engine_mb_total
            rec[f"{tag}_size_ratio"] = x.size_ratio_vs_fp32
        rows.append(rec)
    t = pd.DataFrame(rows)
    t["_m"] = t.model.map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(99)
    t["_d"] = t.dataset.map({d: i for i, d in enumerate(DATASET_ORDER)}).fillna(99)
    return t.sort_values(["_m", "_d"]).drop(columns=["_m", "_d"]).reset_index(drop=True)


def table2(chosen):
    """Stage ablation: ΔDice (pp) and speedup for every configuration, per model and dataset."""
    rows = []
    for (m, d), r in chosen.items():
        for _, x in r["summary"].iterrows():
            if x.config in ("pytorch_fp32", "fp32"):
                continue
            rows.append({"model": m, "dataset": d, "config": x.config, "label": x.label,
                         "ddice_pp": 100 * x.delta_dice_vs_fp32, "agree": x.mask_agreement_dice,
                         "speedup": x.speedup_vs_fp32, "engine_mb": x.engine_mb_total,
                         "wilcoxon_p": x.get("wilcoxon_p_dice", float("nan"))})
    return pd.DataFrame(rows)


def latex_table1(t):
    L = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{llccc ccc ccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Dice (\%)} & \multicolumn{3}{c}{Latency (ms) / speedup} & \multicolumn{3}{c}{Engine size (MB)} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"Model & Dataset & FP32 & FP16 & INT8 & FP32 & FP16 & INT8 & FP32 & FP16 & INT8 \\", r"\midrule"]
    prev = None
    for _, r in t.iterrows():
        name = MODEL_NAMES.get(r.model, r.model) if r.model != prev else ""
        if prev is not None and r.model != prev:
            L.append(r"\midrule")
        prev = r.model

        def d(tag):
            if pd.isna(r.get(f"{tag}_dice")):
                return "--"
            return f"{r[f'{tag}_dice']:.2f}" + ("" if tag == "fp32" else f" ({r[f'{tag}_ddice']:+.2f})")

        def ms(tag):
            if pd.isna(r.get(f"{tag}_ms")):
                return "--"
            return f"{r[f'{tag}_ms']:.1f}" + ("" if tag == "fp32" else f" / {r[f'{tag}_speedup']:.2f}$\\times$")

        def mb(tag):
            return "--" if pd.isna(r.get(f"{tag}_mb")) else f"{r[f'{tag}_mb']:.1f}"

        L.append(f"{name} & {DATASET_NAMES.get(r.dataset, r.dataset)} & {d('fp32')} & {d('fp16')} & {d('int8')} & "
                 f"{ms('fp32')} & {ms('fp16')} & {ms('int8')} & {mb('fp32')} & {mb('fp16')} & {mb('int8')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{TensorRT FP32, FP16 and INT8 (all stages) on each model and dataset. "
          r"Parentheses: change in Dice vs.\ the FP32 engine (pp). Latency is the median end-to-end time per image "
          r"at batch size 1 on one Tesla T4; speedup and size are relative to the FP32 engine.}",
          r"\label{tab:main}", r"\end{table*}"]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--variant", nargs="*", default=[], help="MODEL=VARIANT, e.g. gms=concat_aware")
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    pref = dict(v.split("=", 1) for v in a.variant)
    runs = [r for r in discover(a.roots) if not re.search(r"\(\d+\)", r["folder"])]
    chosen = choose(runs, pref)
    os.makedirs(a.out, exist_ok=True)
    t1, t2 = table1(chosen), table2(chosen)
    t1.to_csv(os.path.join(a.out, "table1_main.csv"), index=False)
    t2.to_csv(os.path.join(a.out, "table2_stage_ablation.csv"), index=False)
    with open(os.path.join(a.out, "table1_main.tex"), "w") as f:
        f.write(latex_table1(t1))
    cols = ["model", "dataset", "variant", "fp32_dice", "fp16_dice", "int8_dice", "int8_ddice", "int8_agree",
            "fp32_ms", "int8_ms", "int8_speedup", "fp32_mb", "int8_mb", "int8_size_ratio"]
    md = t1[[c for c in cols if c in t1]].round(3).to_markdown(index=False)
    with open(os.path.join(a.out, "table1_main.md"), "w") as f:
        f.write(md + "\n")
    print("\n" + md)
    missing = [(m, d) for m in MODEL_ORDER for d in DATASET_ORDER[:4] if (m, d) not in chosen]
    if missing:
        print("\nstill missing:", ", ".join(f"{m}/{d}" for m, d in missing))
    print(f"\nwrote {a.out}/table1_main.(csv|md|tex), table2_stage_ablation.csv")


if __name__ == "__main__":
    main()
