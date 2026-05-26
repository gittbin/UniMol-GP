#!/usr/bin/env python
"""
Step 3: Encoder fine-tune with frozen GP+ridge readout from Step 2.

Pipeline:
    encoder (TRAINABLE, warm-started from Step 2 Phase A)
        ↓ (B, K, 512)
    DifferentiablePipeline (FROZEN: PCA + GP trees + inner/outer ridge)
        ↓ y_pred (B,)
    MSE(y_pred, y_target) + λ_anchor · MSE(emb_current, emb_anchor)
        ↓
    backward → encoder update

Priority: CLI > config.yaml step3:* > DEFAULTS.

Requirements (from Step 2 output):
    --step2-dir  <path>   e.g. experiments/step2/esol/seed_4/20240101_120000/
                          Must contain:
                            best_individual.pt
                            phase_a/phase1_model.pth
                            results.json  (for Phase B baseline MSEs)

Usage:
    python scripts/run_step3.py --dataset esol --step2-dir experiments/step2/esol/seed_4/20240101_120000
    python scripts/run_step3.py --dataset esol --step2-dir <path> --lambda-anchor 1.0
    python scripts/run_step3.py --dataset esol --step2-dir <path> --epochs 30 --gpu-id 1
"""

# ── Set env vars BEFORE importing torch ─────────────────────────────────
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")

import argparse
import random
import json
import logging
import sys
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import yaml
import numpy as np
import torch
import pandas as pd

from src.data import DATASET_NAMES, get_dataset_info
from src.data.datasets import OUTPUT_DIR, PROCESSED_DIR
from src.data.embeddings_cache import get_cache_path
from src.data.multi_conf_dataset import IndexedMolKConfDataset, MolKConfDataset
from src.trainers.step3_phase3_train import Phase3Config, Phase3Trainer


# ── ALL defaults ─────────────────────────────────────────────────────────

DEFAULTS = {
    # Shared
    "split_seed":            0,
    "random_seed":           42,
    "gpu_id":                0,
    "use_gpu":               True,

    # Cache / conformers
    "cache_dir":             "data/embeddings_cache",
    "remove_hs":             True,
    "conf_seed":             42,

    # Fine-tune (from config.yaml step3:)
    "K":                     10,
    "epochs":                50,
    "batch_size":            4,
    "learning_rate":         1.0e-5,
    "patience":              5,
    "max_norm":              5.0,
    "use_amp":               False,
    "weight_decay":          0.0,
    "lambda_anchor":         0.5,
    "pipeline_mode":         "safe",    # 'safe' | 'vanilla'
    "random_dup_train":      True,
    "gp_input_dim":          128,       # must match Step 2 D

    # Save
    "no_save":               False,
}


# ── Config helpers ───────────────────────────────────────────────────────

def load_config(path="config.yaml"):
    if os.path.exists(path):
        with open(path) as f:
            return yaml.safe_load(f) or {}
    return {}


def _pick(cli_val, cfg_val, default):
    if cli_val is not None:
        return cli_val
    if cfg_val is not None:
        return cfg_val
    return default


def resolve_params(args, cfg):
    """CLI > config.yaml step3:* > DEFAULTS."""
    s3 = cfg.get("step3", {}) or {}
    p  = {}

    # Shared
    p["split_seed"]  = _pick(args.split_seed,  cfg.get("split_seed"),  DEFAULTS["split_seed"])
    p["random_seed"] = _pick(args.random_seed, cfg.get("random_seed"), DEFAULTS["random_seed"])
    p["gpu_id"]      = _pick(args.gpu_id,      cfg.get("gpu_id"),      DEFAULTS["gpu_id"])
    p["use_gpu"]     = False if args.no_gpu else DEFAULTS["use_gpu"]

    # Cache / conformers
    p["cache_dir"]  = _pick(args.cache_dir, s3.get("embeddings_cache_dir") or cfg.get("step2", {}).get("embeddings_cache_dir"), DEFAULTS["cache_dir"])
    p["remove_hs"]  = DEFAULTS["remove_hs"]
    p["conf_seed"]  = _pick(None, s3.get("conf_seed") or cfg.get("step2", {}).get("conf_seed"), DEFAULTS["conf_seed"])

    # K — try step3 first, fall back to step2 (they should match)
    p["K"]           = _pick(args.K, s3.get("n_confomer") or cfg.get("step2", {}).get("n_confomer"), DEFAULTS["K"])
    p["gp_input_dim"] = _pick(args.gp_input_dim, s3.get("gp_input_dim") or cfg.get("step2", {}).get("gp_input_dim"), DEFAULTS["gp_input_dim"])

    # Fine-tune hyperparams
    p["epochs"]          = _pick(args.epochs,         s3.get("epochs"),         DEFAULTS["epochs"])
    p["batch_size"]      = _pick(args.batch_size,     s3.get("batch_size"),     DEFAULTS["batch_size"])
    p["learning_rate"]   = _pick(args.learning_rate,  s3.get("learning_rate"),  DEFAULTS["learning_rate"])
    p["patience"]        = _pick(args.patience,       s3.get("patience"),       DEFAULTS["patience"])
    p["max_norm"]        = _pick(None,                s3.get("max_norm"),       DEFAULTS["max_norm"])
    p["use_amp"]         = _pick(None,                s3.get("use_amp"),        DEFAULTS["use_amp"])
    p["weight_decay"]    = _pick(None,                s3.get("weight_decay"),   DEFAULTS.get("weight_decay", 0.0))
    p["lambda_anchor"]   = _pick(args.lambda_anchor,  s3.get("lambda_anchor"),  DEFAULTS["lambda_anchor"])
    p["pipeline_mode"]   = _pick(args.pipeline_mode,  s3.get("pipeline_mode"),  DEFAULTS["pipeline_mode"])
    p["random_dup_train"] = _pick(None, s3.get("random_dup_train"), DEFAULTS["random_dup_train"])

    # Step 2 dir (required)
    p["step2_dir"] = args.step2_dir
    p["no_save"]   = args.no_save

    return p


# ── Step 2 artifact loader ───────────────────────────────────────────────

def load_step2_artifacts(step2_dir: str):
    """
    Locate and validate the 3 artifacts needed from Step 2:
      1. best_individual.pt  — GP trees + ridge weights
      2. phase_a/phase1_model.pth — encoder weights (warm start)
      3. results.json — Phase B baseline MSEs

    Returns dict with resolved paths and baseline metrics.
    Raises FileNotFoundError with clear message if anything is missing.
    """
    errors = []

    best_individual_path = os.path.join(step2_dir, "best_individual.pt")
    if not os.path.exists(best_individual_path):
        errors.append(f"  Missing: {best_individual_path}")

    phase_a_model_path = os.path.join(step2_dir, "phase_a", "phase1_model.pth")
    if not os.path.exists(phase_a_model_path):
        errors.append(f"  Missing: {phase_a_model_path}")

    results_json_path = os.path.join(step2_dir, "results.json")
    baseline_valid_mse = None
    baseline_test_mse  = None
    if os.path.exists(results_json_path):
        with open(results_json_path) as f:
            step2_results = json.load(f)
        baseline_valid_mse = step2_results.get("valid_mse")
        baseline_test_mse  = step2_results.get("test_mse")
    else:
        print(f"[Warning] results.json not found at {results_json_path}. "
              f"Baseline MSEs will default to 0.0 (diagnostic only).")
        baseline_valid_mse = 0.0
        baseline_test_mse  = 0.0

    if errors:
        raise FileNotFoundError(
            f"Step 2 artifacts not found in --step2-dir={step2_dir}:\n"
            + "\n".join(errors)
            + "\nRun Step 2 first: python scripts/run_step2.py --dataset <name>"
        )

    return {
        "best_individual_path": best_individual_path,
        "phase_a_model_path":   phase_a_model_path,
        "baseline_valid_mse":   baseline_valid_mse,
        "baseline_test_mse":    baseline_test_mse,
    }


# ── Conformer generation + dataset builder ──────────────────────────────

def load_split(dataset, split_seed):
    split_path = os.path.join(PROCESSED_DIR, dataset, f"seed_{split_seed}")
    train_df = pd.read_csv(os.path.join(split_path, "train.csv"))
    valid_df = pd.read_csv(os.path.join(split_path, "valid.csv"))
    test_df  = pd.read_csv(os.path.join(split_path, "test.csv"))
    return train_df, valid_df, test_df


def _generate_conformers_for_split(smiles_list, K, seed, remove_hs, desc=""):
    """Generate up to K conformers per molecule using ConformerGen."""
    from unimol_tools.data.conformer import ConformerGen
    from tqdm import tqdm

    print(f"  Generating K={K} conformers for {desc} ({len(smiles_list)} mols)...")
    cg = ConformerGen(
        data_type="molecule",
        remove_hs=remove_hs,
        n_confomer=K,
        seed=seed,
        multi_process=False,
    )
    rng = random.Random(seed)
    conformers_per_mol = []
    for smi in tqdm(smiles_list, desc=desc, leave=False):
        try:
            feats = cg.single_process(smi)
            if not isinstance(feats, (list, tuple)):
                feats = [feats]
        except Exception as e:
            print(f"  ConformerGen failed ({smi[:30]}...): {e}")
            feats = []
        valid_feats = [f for f in feats if not (f["src_coord"] == 0.0).all()]
        # Pad to exactly K by randomly duplicating within this molecule
        if 0 < len(valid_feats) < K:
            while len(valid_feats) < K:
                valid_feats.append(rng.choice(valid_feats))
        conformers_per_mol.append(valid_feats)
    return conformers_per_mol


def build_datasets(params, dataset_info):
    """Generate fresh conformers for fine-tuning (augmentation)."""
    dataset    = dataset_info["name"]
    split_seed = params["split_seed"]
    K          = params["K"]
    task_type  = dataset_info["task_type"]
    target_col = "target"

    use_gpu = params["use_gpu"] and torch.cuda.is_available()
    device  = torch.device(f"cuda:{params['gpu_id']}") if use_gpu else torch.device("cpu")
    print(f"\nDevice: {device}")

    train_df, valid_df, test_df = load_split(dataset, split_seed)
    print(f"Data — train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}")

    num_tasks = 1 if train_df[target_col].values.ndim == 1 else train_df[target_col].values.shape[1]
    print(f"Task type: {task_type} | num_tasks: {num_tasks}")

    print(f"\n=== Generating conformers ===")
    train_confs = _generate_conformers_for_split(
        train_df["smiles"].tolist(), K=K, seed=params["conf_seed"],
        remove_hs=params["remove_hs"], desc="train"
    )
    valid_confs = _generate_conformers_for_split(
        valid_df["smiles"].tolist(), K=K, seed=params["conf_seed"],
        remove_hs=params["remove_hs"], desc="valid"
    )
    test_confs = _generate_conformers_for_split(
        test_df["smiles"].tolist(), K=K, seed=params["conf_seed"],
        remove_hs=params["remove_hs"], desc="test"
    )

    train_ds = MolKConfDataset(
        train_confs, np.asarray(train_df[target_col].values, dtype=np.float32)
    )
    valid_ds = IndexedMolKConfDataset(
        valid_confs, np.asarray(valid_df[target_col].values, dtype=np.float32)
    )
    test_ds = IndexedMolKConfDataset(
        test_confs, np.asarray(test_df[target_col].values, dtype=np.float32)
    )

    print(f"\nDatasets: train={len(train_ds)}, valid={len(valid_ds)}, test={len(test_ds)}")
    return train_ds, valid_ds, test_ds, task_type, num_tasks, device


def setup_logging():
    fmt = logging.Formatter("%(message)s")
    for name in ["Uni-Mol Tools", "unimol", ""]:
        lg = logging.getLogger(name)
        for h in lg.handlers:
            h.setFormatter(fmt)


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Step 3: Encoder fine-tune with frozen GP+ridge from Step 2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset",   type=str, required=True, choices=DATASET_NAMES)
    parser.add_argument("--step2-dir", type=str, required=True,
                        help="Path to Step 2 output dir containing best_individual.pt, "
                             "phase_a/phase1_model.pth, results.json")

    # Shared
    parser.add_argument("--split-seed",  type=int,   default=None)
    parser.add_argument("--random-seed", type=int,   default=None)
    parser.add_argument("--gpu-id",      type=int,   default=None)
    parser.add_argument("--no-gpu",      action="store_true")

    # K / GP input dim (must match Step 2)
    parser.add_argument("--K",             type=int,   default=None,
                        help="Conformers per molecule — must match Step 2")
    parser.add_argument("--gp-input-dim",  type=int,   default=None,
                        help="PCA dim — must match Step 2 D")

    # Fine-tune hyperparams
    parser.add_argument("--epochs",         type=int,   default=None)
    parser.add_argument("--batch-size",     type=int,   default=None)
    parser.add_argument("--learning-rate",  type=float, default=None)
    parser.add_argument("--patience",       type=int,   default=None)
    parser.add_argument("--lambda-anchor",  type=float, default=None)
    parser.add_argument("--pipeline-mode",  type=str,   default=None,
                        choices=["safe", "vanilla"])

    # Cache / save
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--no-save",   action="store_true")
    parser.add_argument("--config",    type=str, default="config.yaml")

    args = parser.parse_args()
    os.chdir(project_root)
    cfg    = load_config(args.config)
    params = resolve_params(args, cfg)

    dataset_info = get_dataset_info(args.dataset)
    task_type    = dataset_info["task_type"]
    split_seed   = params["split_seed"]
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")

    setup_logging()

    # ── Scope guard ───────────────────────────────────────────────
    if task_type != "regression":
        print(f"\n✗ Step 3 (encoder fine-tune) is regression only, "
              f"got task_type={task_type} for dataset {args.dataset}.")
        sys.exit(1)

    # ── Locate Step 2 artifacts ──────────────────────────────────
    try:
        artifacts = load_step2_artifacts(params["step2_dir"])
    except FileNotFoundError as e:
        print(f"\n✗ {e}")
        sys.exit(1)

    best_individual_path = artifacts["best_individual_path"]
    phase_a_model_path   = artifacts["phase_a_model_path"]
    baseline_valid_mse   = artifacts["baseline_valid_mse"]
    baseline_test_mse    = artifacts["baseline_test_mse"]

    # Cache path (must exist — run Step 2 first)
    cache_path = get_cache_path(params["cache_dir"], args.dataset, split_seed, params["K"])
    if not os.path.exists(cache_path):
        print(f"\n✗ Embeddings cache not found: {cache_path}")
        print("   Run Step 2 first: python scripts/run_step2.py --dataset {args.dataset}")
        sys.exit(1)

    # ── Header ───────────────────────────────────────────────────
    print("=" * 70)
    print("UniMol-GP  ·  Step 3: Encoder fine-tune")
    print("=" * 70)
    print(f"Time             : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Dataset          : {args.dataset} ({task_type})")
    print(f"split_seed       : {split_seed}")
    print(f"random_seed      : {params['random_seed']}")
    print(f"gpu_id           : {params['gpu_id']}")
    print(f"K                : {params['K']}")
    print(f"gp_input_dim     : {params['gp_input_dim']}")
    print(f"--- Fine-tune ---")
    print(f"epochs           : {params['epochs']}")
    print(f"batch_size       : {params['batch_size']}")
    print(f"learning_rate    : {params['learning_rate']}")
    print(f"patience         : {params['patience']}")
    print(f"lambda_anchor    : {params['lambda_anchor']}")
    print(f"pipeline_mode    : {params['pipeline_mode']}")
    print(f"--- Step 2 inputs ---")
    print(f"step2_dir        : {params['step2_dir']}")
    print(f"best_individual  : {best_individual_path}")
    print(f"phase_a_model    : {phase_a_model_path}")
    print(f"cache            : {cache_path}")
    print(f"Phase B baseline : valid_mse={baseline_valid_mse:.4f}, "
          f"test_mse={baseline_test_mse:.4f}")
    if not params["no_save"]:
        print(f"Save to          : {OUTPUT_DIR}/step3/{args.dataset}/seed_{split_seed}/{timestamp}/")
    print("=" * 70)

    # ── Build datasets ───────────────────────────────────────────
    print("\n[Building datasets for fine-tuning]")
    try:
        train_ds, valid_ds, test_ds, task_type, num_tasks, device = build_datasets(
            params, dataset_info,
        )
    except Exception as e:
        print(f"\n✗ Dataset build error: {type(e).__name__}: {e}")
        raise

    # ── Fine-tune ────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 3: Encoder fine-tuning")
    print("=" * 70)

    output_dir = os.path.join(OUTPUT_DIR, "step3", args.dataset,
                              f"seed_{split_seed}", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    cfg_ft = Phase3Config(
        K=params["K"],
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        learning_rate=params["learning_rate"],
        patience=params["patience"],
        max_norm=params["max_norm"],
        use_amp=params["use_amp"],
        weight_decay=params.get("weight_decay", 0.0),
        lambda_anchor=params["lambda_anchor"],
        pipeline_mode=params["pipeline_mode"],
        random_dup_train=params["random_dup_train"],
        training_seed=params["random_seed"],
        fixed_seed_eval=0,
    )

    trainer = Phase3Trainer(
        cfg=cfg_ft,
        task_type=task_type,
        num_tasks=num_tasks,
        device=device,
        phase1_model_path=phase_a_model_path,       # Step 2 Phase A model
        best_individual_path=best_individual_path,  # Step 2 Phase B GP tree
        cache_path=cache_path,
        gp_input_dim=params["gp_input_dim"],
        baseline_phase2_valid_mse=baseline_valid_mse,
        baseline_phase2_test_mse=baseline_test_mse,
    )

    try:
        results = trainer.run(train_ds, valid_ds, test_ds, output_dir=output_dir)
    except KeyboardInterrupt:
        print("\n[Interrupted by user]")
        sys.exit(130)
    except Exception as e:
        print(f"\n✗ Fine-tune error: {type(e).__name__}: {e}")
        raise

    # ── Final summary ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 3 complete")
    print("=" * 70)

    m  = results["phase3_metrics"]
    b2 = results["phase2_baseline"]

    print(f"Step 2 baseline  —  valid MSE: {b2['valid_mse']:.4f}   "
          f"test MSE: {b2['test_mse']:.4f}")
    print(f"Step 3 result    —  "
          f"valid MSE: {m['valid']['mse']:.4f} (RMSE={m['valid']['rmse']:.4f})   "
          f"test  MSE: {m['test']['mse']:.4f} (RMSE={m['test']['rmse']:.4f})")

    d_valid = m['valid']['mse'] - b2['valid_mse']
    d_test  = m['test']['mse']  - b2['test_mse']
    print(f"Δvalid MSE       : {d_valid:+.4f}  "
          f"({'↓ better' if d_valid < 0 else '↑ worse'})")
    print(f"Δtest  MSE       : {d_test:+.4f}  "
          f"({'↓ better' if d_test < 0 else '↑ worse'})")

    print(f"\n→ Canonical test RMSE: {m['test']['rmse']:.4f}")
    print(f"  Model saved    : {results['phase3_model_path']}")
    print(f"End              : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 70)


if __name__ == "__main__":
    main()