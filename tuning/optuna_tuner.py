import copy
import json
import os
from typing import Dict, Any, Optional
import optuna
import yaml

from utils.seed import set_seed
from utils.device import get_device, clear_cuda_cache
from datasets.dataset import build_dataloaders, discover_brats_samples, discover_figshare_samples
from models.lgsegnet_vmamba import build_model
from losses.segmentation_losses import build_loss
from training.trainer import Trainer
from tuning.search_space import sample_hyperparameters


def apply_sampled_params(base_cfg: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
    """Apply Optuna-sampled parameters onto a copy of the base configuration."""
    cfg = copy.deepcopy(base_cfg)
    tcfg = cfg.setdefault("training", {})
    mcfg = cfg.setdefault("model", {})
    lcfg = cfg.setdefault("loss", {})

    for key in ("learning_rate", "weight_decay", "batch_size", "gradient_accumulation", "optimizer", "scheduler", "epochs"):
        if key in params:
            tcfg[key] = params[key]
    if "dropout" in params:
        mcfg["dropout"] = params["dropout"]
    if "vmamba_depth" in params:
        mcfg.setdefault("vmamba", {})["depth"] = params["vmamba_depth"]
    if "vmamba_hidden_dim" in params:
        mcfg.setdefault("vmamba", {})["hidden_dim"] = params["vmamba_hidden_dim"]
    if "vmamba_expand" in params:
        mcfg.setdefault("vmamba", {})["expand"] = params["vmamba_expand"]
    if "integration_strategy" in params:
        mcfg.setdefault("integration", {})["strategy"] = params["integration_strategy"]
    if "attention_type" in params:
        mcfg.setdefault("attention", {})["type"] = params["attention_type"]
    if "dice_weight" in params:
        lcfg["dice_weight"] = params["dice_weight"]
        lcfg["focal_weight"] = max(0.0, 1.0 - float(params["dice_weight"]))
    if "focal_gamma" in params:
        lcfg["focal_gamma"] = params["focal_gamma"]
    if "tversky_alpha" in params:
        lcfg["tversky_alpha"] = params["tversky_alpha"]
    if "tversky_beta" in params:
        lcfg["tversky_beta"] = params["tversky_beta"]
    return cfg


def run_optuna_tuning(
    tuning_cfg_path: str,
    n_trials_override: Optional[int] = None,
    force_synthetic: bool = False,
) -> Dict[str, Any]:
    """Run Optuna hyperparameter tuning using validation split only (never test data)."""
    with open(tuning_cfg_path, "r") as f:
        t_yaml = yaml.safe_load(f)
    with open(t_yaml["base_config"], "r") as f:
        base_cfg = yaml.safe_load(f)

    tcfg = t_yaml.get("tuning", {})
    out_dir = os.path.join(base_cfg.get("experiment", {}).get("output_dir", "outputs"), "tuning")
    os.makedirs(out_dir, exist_ok=True)

    storage = tcfg.get("storage", f"sqlite:///{out_dir}/optuna_study.db")
    study_name = tcfg.get("study_name", "lgsegnet_vmamba_hpo")
    direction = tcfg.get("direction", "maximize")
    n_trials = n_trials_override or int(tcfg.get("n_trials", 20))
    timeout = tcfg.get("timeout", None)
    lightweight_epochs = int(tcfg.get("lightweight_epochs", 5)) if tcfg.get("lightweight_mode", True) else int(base_cfg["training"].get("epochs", 20))
    search_space = tcfg.get("search_space", {})

    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1) if tcfg.get("pruning", True) else optuna.pruners.NopPruner()
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction=direction,
        pruner=pruner,
    )

    device = get_device(prefer_gpu=True)

    # Cache dataset discovery once instead of rescanning disk on every trial
    cached_by_patient = None
    if not force_synthetic:
        dcfg = base_cfg.get("data", {})
        mcfg = base_cfg.get("model", {})
        root_dir = dcfg.get("root_dir", "")
        if dcfg.get("dataset_type", "brats").lower() == "figshare":
            cached_by_patient = discover_figshare_samples(
                root_dir,
                in_channels=int(mcfg.get("in_channels", 1)),
                num_classes=int(mcfg.get("num_classes", 1)),
            )
        else:
            cached_by_patient = discover_brats_samples(
                root_dir, tuple(dcfg.get("modalities", ["t1", "t1ce", "t2", "flair"]))
            )

    def objective(trial: optuna.Trial) -> float:
        params = sample_hyperparameters(trial, search_space)
        cfg = apply_sampled_params(base_cfg, params)
        cfg["experiment"]["name"] = f"optuna_trial_{trial.number}"
        cfg["training"]["epochs"] = lightweight_epochs

        set_seed(cfg["experiment"].get("seed", 42) + trial.number)
        loaders = build_dataloaders(cfg, force_synthetic=force_synthetic, cached_by_patient=cached_by_patient)
        model = build_model(cfg)
        criterion = build_loss(cfg)

        def report_cb(epoch: int, val_dice: float) -> None:
            trial.report(val_dice, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trainer = Trainer(model, criterion, cfg, device=device, trial_callback=report_cb)
        res = trainer.fit(loaders["train"], loaders["val"], epochs=lightweight_epochs)
        clear_cuda_cache()
        return float(res["best_val_dice"])

    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    df = study.trials_dataframe()
    df.to_csv(os.path.join(out_dir, "tuning_results.csv"), index=False)

    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        return {"best_value": None, "best_params": {}, "best_trial_number": None, "warning": "No trials completed."}

    best_info = {
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_trial_number": study.best_trial.number,
    }
    with open(os.path.join(out_dir, "best_hyperparameters.json"), "w") as f:
        json.dump(best_info, f, indent=2)

    try:
        fig_hist = optuna.visualization.plot_optimization_history(study)
        fig_hist.write_html(os.path.join(out_dir, "optimization_history.html"))
        if len(study.trials) >= 2:
            fig_imp = optuna.visualization.plot_param_importances(study)
            fig_imp.write_html(os.path.join(out_dir, "param_importances.html"))
    except Exception:
        pass

    return best_info
