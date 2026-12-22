import copy
import os
from typing import Dict, Any, List
import yaml

from utils.seed import set_seed
from utils.device import get_device, clear_cuda_cache
from utils.profiler import count_parameters, compute_flops, benchmark_model
from datasets.dataset import build_dataloaders
from models.lgsegnet_vmamba import build_model
from losses.segmentation_losses import build_loss
from training.trainer import Trainer
from training.checkpoint import load_checkpoint
from evaluation.evaluator import evaluate_model
from experiments.comparison import generate_comparison_table


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def run_ablation_study(ablation_cfg_path: str, force_synthetic: bool = False) -> List[Dict[str, Any]]:
    """Run all enabled ablation experiments (E1-E6) and generate comparison tables."""
    with open(ablation_cfg_path, "r") as f:
        ab_cfg = yaml.safe_load(f)

    with open(ab_cfg["base_config"], "r") as f:
        base_cfg = yaml.safe_load(f)

    output_dir = ab_cfg.get("output_dir", "outputs/ablation")
    os.makedirs(output_dir, exist_ok=True)
    epochs = int(ab_cfg.get("epochs", 20))
    image_size = ab_cfg.get("image_size", [224, 224])
    batch_size = int(ab_cfg.get("batch_size", 2))

    device = get_device(prefer_gpu=True)
    records: List[Dict[str, Any]] = []

    for exp_key, exp_spec in ab_cfg.get("experiments", {}).items():
        if not exp_spec.get("enabled", True):
            continue

        cfg = copy.deepcopy(base_cfg)
        cfg["experiment"]["name"] = exp_key
        cfg["experiment"]["output_dir"] = output_dir
        cfg["data"]["image_size"] = image_size
        cfg["training"]["epochs"] = epochs
        cfg["training"]["batch_size"] = batch_size
        if "model" in exp_spec:
            cfg["model"] = _deep_merge(cfg["model"], exp_spec["model"])
        if "loss" in exp_spec:
            cfg["loss"] = _deep_merge(cfg["loss"], exp_spec["loss"])

        set_seed(cfg["experiment"].get("seed", 42))
        loaders = build_dataloaders(cfg, force_synthetic=force_synthetic)
        model = build_model(cfg)
        criterion = build_loss(cfg)

        trainer = Trainer(model, criterion, cfg, device=device)
        train_res = trainer.fit(loaders["train"], loaders["val"], epochs=epochs)

        if os.path.exists(train_res["best_checkpoint"]):
            load_checkpoint(train_res["best_checkpoint"], model, map_location=device)

        eval_res = evaluate_model(
            model,
            loaders["test"],
            device=device,
            multi_label=cfg["data"].get("multi_label", True),
            compute_surface=True,
        )

        in_ch = cfg["model"].get("in_channels", 4)
        sample_shape = (1, in_ch, image_size[0], image_size[1])
        params = count_parameters(model)
        flops = compute_flops(model, input_size=sample_shape)
        bench = benchmark_model(model, input_size=sample_shape, warmup=2, runs=5)

        mean_m = eval_res["mean"]
        records.append({
            "experiment": exp_key,
            "description": exp_spec.get("description", ""),
            "dice": round(mean_m["dice"], 4),
            "iou": round(mean_m["iou"], 4),
            "precision": round(mean_m["precision"], 4),
            "recall": round(mean_m["recall"], 4),
            "hd95": round(mean_m["hd95"], 4),
            "params_M": round(params["total_params"] / 1e6, 3),
            "gflops": flops.get("gflops"),
            "inference_ms": bench["inference_time_ms"],
            "peak_gpu_mb": bench["peak_gpu_memory_mb"],
        })
        clear_cuda_cache()

    generate_comparison_table(records, output_dir=output_dir)
    return records
