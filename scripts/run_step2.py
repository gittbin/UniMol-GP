#!/usr/bin/env python
"""
Step 2: UniMol K-conformer training + GP evolution.

  Phase A: Train UniMol with K conformers → save model + embeddings cache
  Phase B: GP evolution on cached embeddings → best tree + ridge readout

Priority: CLI > config.yaml step2:* > DEFAULTS.

Flow:
    1. Resolve params
    2. Build datasets (only if cache miss or --force-phase-a)
    3. Phase A: run if cache miss or --force-phase-a; else load cache
    4. Phase B: GP training, save best_individual.pt + results.json
    5. Final summary

Usage:
    python scripts/run_step2.py --dataset esol
    python scripts/run_step2.py --dataset esol --force-phase-a
    python scripts/run_step2.py --dataset esol --K 10 --pop-size 500
    python scripts/run_step2.py --dataset esol --gpu-id 1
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
from src.data.embeddings_cache import (
    assemble_cache_dict,
    cache_exists,
    get_cache_path,
    save_cache,
)
from src.data.multi_conf_dataset import IndexedMolKConfDataset, MolKConfDataset
from src.trainers.step3_gp import Step3Trainer          # GP trainer (Phase B)
from src.trainers.step3_phase1_train import Phase1Config, Phase1Trainer  # Phase A


# ── ALL defaults ─────────────────────────────────────────────────────────

DEFAULTS = {
    # Shared
    "split_seed":               0,
    "random_seed":              42,
    "gpu_id":                   0,
    "use_gpu":                  True,

    # Cache
    "cache_dir":                "data/embeddings_cache",
    "remove_hs":                True,
    "conf_seed":                42,

    # Phase A: UniMol multi-conf training
    "K":                        10,
    "phase_a_epochs":           50,
    "phase_a_batch_size":       4,
    "phase_a_learning_rate":    1.0e-4,
    "phase_a_patience":         10,
    "phase_a_warmup_ratio":     0.03,
    "phase_a_max_norm":         5.0,
    "phase_a_use_amp":          True,
    "phase_a_weight_decay":     0.0,
    "phase_a_target_normalize": "auto",

    # Phase B: GP architecture
    "num_trees_per_conformer":  16,
    "D":                        128,
    "pop_size":                 500,
    "max_tree_len":             640,
    "max_layer_cnt":            3,
    "mutation_max_layer_cnt":   4,
    "using_funcs":              ["+", "-", "*", "/", "max", "min", "sin", "cos", "exp", "log"],
    "const_samples":            [-1.0, -0.5, 0.0, 0.5, 1.0],
    "mutation_rate":            0.2,
    "survival_rate":            0.3,
    "elite_rate":               0.01,
    "parsimony_alpha":          0.0,

    # Ridge readout
    "lambda_inner":             1.0,
    "lambda_outer":             0.1,

    # Phase B GP loop
    "num_generations":          200,
    "patience":                 50,

    # Save control
    "no_save":                  False,
    "force_phase_a":            False,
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
    """CLI > config.yaml step2:* > DEFAULTS."""
    s2   = cfg.get("step2", {}) or {}
    ph_a = s2.get("phase_a", {}) or {}
    p    = {}

    # Shared
    p["split_seed"]  = _pick(args.split_seed, cfg.get("split_seed"),  DEFAULTS["split_seed"])
    p["random_seed"] = _pick(args.random_seed, cfg.get("random_seed"), DEFAULTS["random_seed"])
    p["gpu_id"]      = _pick(args.gpu_id, cfg.get("gpu_id"),           DEFAULTS["gpu_id"])
    p["use_gpu"]     = False if args.no_gpu else DEFAULTS["use_gpu"]

    # Cache
    p["cache_dir"] = _pick(args.cache_dir, s2.get("embeddings_cache_dir"), DEFAULTS["cache_dir"])
    p["remove_hs"] = DEFAULTS["remove_hs"]
    p["conf_seed"] = _pick(None, s2.get("conf_seed"), DEFAULTS["conf_seed"])

    # Phase A
    p["K"]                        = _pick(args.K, s2.get("n_confomer"),              DEFAULTS["K"])
    p["phase_a_epochs"]           = _pick(args.phase_a_epochs, ph_a.get("epochs"),          DEFAULTS["phase_a_epochs"])
    p["phase_a_batch_size"]       = _pick(args.phase_a_batch_size, ph_a.get("batch_size"),   DEFAULTS["phase_a_batch_size"])
    p["phase_a_learning_rate"]    = _pick(args.phase_a_learning_rate, ph_a.get("learning_rate"), DEFAULTS["phase_a_learning_rate"])
    p["phase_a_patience"]         = _pick(args.phase_a_patience, ph_a.get("patience"),       DEFAULTS["phase_a_patience"])
    p["phase_a_warmup_ratio"]     = _pick(None, ph_a.get("warmup_ratio"),                    DEFAULTS["phase_a_warmup_ratio"])
    p["phase_a_max_norm"]         = _pick(None, ph_a.get("max_norm"),                        DEFAULTS["phase_a_max_norm"])
    p["phase_a_use_amp"]          = _pick(None, ph_a.get("use_amp"),                         DEFAULTS["phase_a_use_amp"])
    p["phase_a_weight_decay"]     = _pick(None, ph_a.get("weight_decay"),                    DEFAULTS["phase_a_weight_decay"])
    p["phase_a_target_normalize"] = _pick(None, ph_a.get("target_normalize"),                DEFAULTS["phase_a_target_normalize"])

    # Phase B — GP architecture
    p["num_trees_per_conformer"] = _pick(args.num_trees_per_conformer, s2.get("num_trees_per_conformer"), DEFAULTS["num_trees_per_conformer"])
    p["D"]                       = _pick(args.gp_input_dim, s2.get("gp_input_dim"),           DEFAULTS["D"])
    p["pop_size"]                = _pick(args.pop_size, s2.get("pop_size"),                    DEFAULTS["pop_size"])
    p["max_tree_len"]            = _pick(args.max_tree_len, s2.get("max_tree_len"),            DEFAULTS["max_tree_len"])
    p["max_layer_cnt"]           = _pick(args.max_layer_cnt, s2.get("max_layer_cnt"),          DEFAULTS["max_layer_cnt"])
    p["mutation_max_layer_cnt"]  = _pick(None, s2.get("mutation_max_layer_cnt"),               DEFAULTS["mutation_max_layer_cnt"])
    p["using_funcs"]             = _pick(None, s2.get("using_funcs"),                          DEFAULTS["using_funcs"])
    p["const_samples"]           = _pick(None, s2.get("const_samples"),                        DEFAULTS["const_samples"])
    p["mutation_rate"]           = _pick(None, s2.get("mutation_rate"),                        DEFAULTS["mutation_rate"])
    p["survival_rate"]           = _pick(None, s2.get("survival_rate"),                        DEFAULTS["survival_rate"])
    p["elite_rate"]              = _pick(None, s2.get("elite_rate"),                           DEFAULTS["elite_rate"])
    p["parsimony_alpha"]         = _pick(args.parsimony_alpha, s2.get("parsimony_alpha"),      DEFAULTS["parsimony_alpha"])

    # Ridge
    p["lambda_inner"] = _pick(args.lambda_inner, s2.get("lambda_inner"), DEFAULTS["lambda_inner"])
    p["lambda_outer"] = _pick(args.lambda_outer, s2.get("lambda_outer"), DEFAULTS["lambda_outer"])

    # Phase B GP loop
    p["num_generations"] = _pick(args.num_generations, s2.get("num_generations"), DEFAULTS["num_generations"])
    p["patience"]        = _pick(args.patience, s2.get("patience"),                DEFAULTS["patience"])

    # Flags
    p["no_save"]      = args.no_save
    p["force_phase_a"] = args.force_phase_a

    return p


# ── Conformer generation ─────────────────────────────────────────────────

def generate_conformers_for_split(smiles_list, K, seed, remove_hs, desc=""):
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
        # Filter all-zero coords (RDKit 3D fail)
        valid_feats = [f for f in feats if not (f["src_coord"] == 0.0).all()]
        # Pad to exactly K by randomly duplicating within this molecule
        if 0 < len(valid_feats) < K:
            while len(valid_feats) < K:
                valid_feats.append(rng.choice(valid_feats))
        conformers_per_mol.append(valid_feats)
    return conformers_per_mol


def load_split(dataset, split_seed):
    split_path = os.path.join(PROCESSED_DIR, dataset, f"seed_{split_seed}")
    train_df = pd.read_csv(os.path.join(split_path, "train.csv"))
    valid_df = pd.read_csv(os.path.join(split_path, "valid.csv"))
    test_df  = pd.read_csv(os.path.join(split_path, "test.csv"))
    return train_df, valid_df, test_df


# ── Dataset builder ──────────────────────────────────────────────────────

def build_datasets(params, dataset_info):
    """Generate conformers and build MolKConfDataset objects for all splits."""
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

    train_targets = train_df[target_col].values
    num_tasks = 1 if train_targets.ndim == 1 else train_targets.shape[1]
    print(f"Task type: {task_type} | num_tasks: {num_tasks}")

    print("\n=== Generating conformers ===")
    train_confs = generate_conformers_for_split(
        train_df["smiles"].tolist(), K=K, seed=params["conf_seed"],
        remove_hs=params["remove_hs"], desc="train"
    )
    valid_confs = generate_conformers_for_split(
        valid_df["smiles"].tolist(), K=K, seed=params["conf_seed"],
        remove_hs=params["remove_hs"], desc="valid"
    )
    test_confs = generate_conformers_for_split(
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

    print(f"\nDatasets after filtering: "
          f"train={len(train_ds)}, valid={len(valid_ds)}, test={len(test_ds)}")

    return train_ds, valid_ds, test_ds, task_type, num_tasks, device


# ── Phase A orchestration ────────────────────────────────────────────────

def run_phase_a(params, dataset_info, output_dir,
                train_ds, valid_ds, test_ds,
                task_type, num_tasks, device):
    """
    Phase A: train UniMol with K conformers, extract embeddings, save cache.
    Returns: (cache_path, phase_a_results_dict)
    """
    dataset    = dataset_info["name"]
    split_seed = params["split_seed"]
    K          = params["K"]

    ph_a_cfg = Phase1Config(
        K=K,
        epochs=params["phase_a_epochs"],
        batch_size=params["phase_a_batch_size"],
        learning_rate=params["phase_a_learning_rate"],
        patience=params["phase_a_patience"],
        warmup_ratio=params["phase_a_warmup_ratio"],
        max_norm=params["phase_a_max_norm"],
        use_amp=params["phase_a_use_amp"],
        weight_decay=params["phase_a_weight_decay"],
        target_normalize=params["phase_a_target_normalize"],
        training_seed=params["random_seed"],
        fixed_seed_eval=0,
    )

    trainer = Phase1Trainer(
        cfg=ph_a_cfg, task_type=task_type, num_tasks=num_tasks, device=device,
    )

    phase_a_out = os.path.join(output_dir, "phase_a")
    os.makedirs(phase_a_out, exist_ok=True)
    results = trainer.run(train_ds, valid_ds, test_ds, output_dir=phase_a_out)

    # Save phase_a_results.json
    if not params.get("no_save", False):
        history_path = os.path.join(phase_a_out, "phase_a_results.json")
        with open(history_path, "w", encoding="utf-8") as f:
            serializable = {
                "best_epoch":        results["best_epoch"],
                "best_valid_metric": results["best_valid_metric"],
                "history":           results["history"],
                "model_path":        results["model_path"],
                "metrics":           results["metrics"],
                "total_time_s":      results["total_time_s"],
                "target_mean":       results["target_mean"],
                "target_std":        results["target_std"],
            }
            json.dump(serializable, f, indent=2, default=str, ensure_ascii=False)
        print(f"\nPhase A results saved → {history_path}")

    # Assemble and save embeddings cache
    cache_dict = assemble_cache_dict(
        cache_train=results["cache_train"],
        cache_valid=results["cache_valid"],
        cache_test=results["cache_test"],
        dataset=dataset,
        split_seed=split_seed,
        K=K,
        phase1_model_path=results["model_path"],   # key name kept for cache compat
        phase1_timestamp=os.path.basename(output_dir),
        remove_hs=params["remove_hs"],
    )
    cache_path = get_cache_path(params["cache_dir"], dataset, split_seed, K)
    save_cache(cache_path, cache_dict)
    print(f"Embeddings cache saved → {cache_path}")

    return cache_path, results


# ── Logging helper ───────────────────────────────────────────────────────

def setup_logging():
    fmt = logging.Formatter("%(message)s")
    for name in ["Uni-Mol Tools", "unimol", ""]:
        lg = logging.getLogger(name)
        for h in lg.handlers:
            h.setFormatter(fmt)


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Step 2: UniMol K-conf training (Phase A) + GP evolution (Phase B)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset",    type=str, required=True, choices=DATASET_NAMES)

    # Shared
    parser.add_argument("--split-seed",  type=int,   default=None)
    parser.add_argument("--random-seed", type=int,   default=None)
    parser.add_argument("--gpu-id",      type=int,   default=None)
    parser.add_argument("--no-gpu",      action="store_true")

    # Phase A
    parser.add_argument("--K",                    type=int,   default=None)
    parser.add_argument("--phase-a-epochs",       type=int,   default=None, dest="phase_a_epochs")
    parser.add_argument("--phase-a-batch-size",   type=int,   default=None, dest="phase_a_batch_size")
    parser.add_argument("--phase-a-learning-rate",type=float, default=None, dest="phase_a_learning_rate")
    parser.add_argument("--phase-a-patience",     type=int,   default=None, dest="phase_a_patience")

    # Phase B — GP
    parser.add_argument("--num-trees-per-conformer", type=int,   default=None, dest="num_trees_per_conformer")
    parser.add_argument("--gp-input-dim",            type=int,   default=None)
    parser.add_argument("--pop-size",                type=int,   default=None)
    parser.add_argument("--max-tree-len",            type=int,   default=None)
    parser.add_argument("--max-layer-cnt",           type=int,   default=None)
    parser.add_argument("--parsimony-alpha",         type=float, default=None)

    # Ridge
    parser.add_argument("--lambda-inner", type=float, default=None)
    parser.add_argument("--lambda-outer", type=float, default=None)

    # GP loop
    parser.add_argument("--num-generations", type=int, default=None)
    parser.add_argument("--patience",        type=int, default=None)

    # Cache / save
    parser.add_argument("--cache-dir",    type=str,  default=None)
    parser.add_argument("--force-phase-a", action="store_true",
                        help="Re-run Phase A even if cache exists")
    parser.add_argument("--no-save",      action="store_true")
    parser.add_argument("--config",       type=str,  default="config.yaml")

    args = parser.parse_args()
    os.chdir(project_root)
    cfg    = load_config(args.config)
    params = resolve_params(args, cfg)

    dataset_info = get_dataset_info(args.dataset)
    task_type    = dataset_info["task_type"]
    split_seed   = params["split_seed"]
    timestamp    = datetime.now().strftime("%Y%m%d_%H%M%S")

    setup_logging()

    # ── Scope guard: GP is regression only ───────────────────────
    if task_type != "regression":
        print(f"\n✗ Step 2 Phase B (GP) is regression only, "
              f"got task_type={task_type} for dataset {args.dataset}.")
        sys.exit(1)

    # ── Header ───────────────────────────────────────────────────
    print("=" * 70)
    print("UniMol-GP  ·  Step 2: Phase A (UniMol K-conf) + Phase B (GP)")
    print("=" * 70)
    print(f"Time             : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Dataset          : {args.dataset} ({task_type})")
    print(f"split_seed       : {split_seed}")
    print(f"random_seed      : {params['random_seed']}")
    print(f"gpu_id           : {params['gpu_id']}")
    print(f"--- Phase A (UniMol K-conf training) ---")
    print(f"K                : {params['K']}")
    print(f"epochs           : {params['phase_a_epochs']}")
    print(f"batch_size       : {params['phase_a_batch_size']}")
    print(f"learning_rate    : {params['phase_a_learning_rate']}")
    print(f"patience         : {params['phase_a_patience']}")
    print(f"--- Phase B (GP evolution) ---")
    print(f"num_trees/conf   : {params['num_trees_per_conformer']}")
    print(f"D (PCA)          : {params['D']}")
    print(f"pop_size         : {params['pop_size']}")
    print(f"max_tree_len     : {params['max_tree_len']}")
    print(f"max_layer_cnt    : {params['max_layer_cnt']}")
    print(f"ops              : {params['using_funcs']}")
    print(f"--- Ridge ---")
    print(f"lambda_inner     : {params['lambda_inner']}")
    print(f"lambda_outer     : {params['lambda_outer']}")
    print(f"--- GP loop ---")
    print(f"num_generations  : {params['num_generations']}")
    print(f"patience         : {params['patience']}")
    if not params["no_save"]:
        print(f"Save to          : {OUTPUT_DIR}/step2/{args.dataset}/seed_{split_seed}/{timestamp}/")
    print("=" * 70)

    # ── Cache check ──────────────────────────────────────────────
    K          = params["K"]
    cache_dir  = params["cache_dir"]
    have_cache = cache_exists(cache_dir, args.dataset, split_seed, K)

    output_dir = os.path.join(OUTPUT_DIR, "step2", args.dataset,
                              f"seed_{split_seed}", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    # ── Build datasets (only if needed) ─────────────────────────
    need_datasets = (not have_cache) or params["force_phase_a"]

    train_ds = valid_ds = test_ds = None
    num_tasks = 1
    use_gpu = params["use_gpu"] and torch.cuda.is_available()
    device  = torch.device(f"cuda:{params['gpu_id']}") if use_gpu else torch.device("cpu")

    if need_datasets:
        print("\n[Building datasets → Phase A required]")
        try:
            train_ds, valid_ds, test_ds, task_type, num_tasks, device = build_datasets(
                params, dataset_info,
            )
        except Exception as e:
            print(f"\n✗ Dataset build error: {type(e).__name__}: {e}")
            raise
    else:
        print(f"\n[Cache found → skipping Phase A]  {get_cache_path(cache_dir, args.dataset, split_seed, K)}")
        print("   (Use --force-phase-a to re-run Phase A.)")

    # ── Phase A: train UniMol + extract embeddings ───────────────
    phase_a_results = None
    if have_cache and not params["force_phase_a"]:
        cache_path = get_cache_path(cache_dir, args.dataset, split_seed, K)
    else:
        reason = "--force-phase-a" if params["force_phase_a"] else "cache not found"
        print(f"\n[Running Phase A: {reason}]")
        print("\n" + "=" * 70)
        print("Phase A: UniMol multi-conformer training")
        print("=" * 70)
        try:
            cache_path, phase_a_results = run_phase_a(
                params, dataset_info, output_dir,
                train_ds=train_ds, valid_ds=valid_ds, test_ds=test_ds,
                task_type=task_type, num_tasks=num_tasks, device=device,
            )
        except Exception as e:
            print(f"\n✗ Phase A error: {type(e).__name__}: {e}")
            raise

    # ── Phase B: GP evolution ────────────────────────────────────
    print("\n" + "=" * 70)
    print("Phase B: GP evolution on embeddings")
    print("=" * 70)

    experiment_name = f"step2/{args.dataset}/seed_{split_seed}/{timestamp}"
    gp_trainer = Step3Trainer(
        params=params,
        dataset_info=dataset_info,
        experiment_name=experiment_name,
    )

    try:
        phase_b_results = gp_trainer.run(cache_path)
    except KeyboardInterrupt:
        print("\n[Interrupted by user]")
        sys.exit(130)
    except Exception as e:
        print(f"\n✗ Phase B error: {type(e).__name__}: {e}")
        raise

    # ── Final summary ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Step 2 complete")
    print("=" * 70)

    if phase_a_results is not None:
        m_a = phase_a_results["metrics"]
        metric_name = "rmse" if task_type == "regression" else "auc"
        print(f"Phase A  —  train {metric_name}: {m_a['train'].get(metric_name, '?'):.4f}  "
              f"valid: {m_a['valid'].get(metric_name, '?'):.4f}  "
              f"test:  {m_a['test'].get(metric_name, '?'):.4f}")

    print(f"Phase B  —  valid RMSE: {phase_b_results.get('valid_rmse', phase_b_results.get('valid_mse', '?')):.4f}  "
          f"test RMSE: {phase_b_results.get('test_rmse', phase_b_results.get('test_mse', '?')):.4f}")

    print(f"\nCache     : {cache_path}")
    print(f"Best tree : {os.path.join(output_dir, 'best_individual.pt')}")
    print(f"End       : {datetime.now():%Y-%m-%d %H:%M:%S}")


if __name__ == "__main__":
    main()