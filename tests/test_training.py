import os
import sys
import tempfile
import yaml
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.dataset import build_dataloaders
from models.lgsegnet_vmamba import build_model
from losses.segmentation_losses import build_loss
from training.trainer import Trainer
from training.checkpoint import load_checkpoint
from evaluation.evaluator import evaluate_model
from utils.device import get_device


def test_mini_training_and_checkpoint_reload():
    with open("configs/lgsegnet_vmamba.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg["experiment"]["output_dir"] = tmpdir
        cfg["experiment"]["name"] = "test_run"
        cfg["data"]["image_size"] = [128, 128]
        cfg["data"]["num_workers"] = 0
        cfg["training"]["batch_size"] = 2
        cfg["training"]["epochs"] = 1
        cfg["training"]["amp"] = False
        cfg["model"]["vmamba"]["depth"] = 1
        cfg["model"]["vmamba"]["hidden_dim"] = 256
        cfg["model"]["vmamba"]["expand"] = 1.5

        device = get_device(prefer_gpu=True)
        loaders = build_dataloaders(cfg, force_synthetic=True)
        model = build_model(cfg)
        criterion = build_loss(cfg)

        trainer = Trainer(model, criterion, cfg, device=device)
        res = trainer.fit(loaders["train"], loaders["val"], epochs=1)
        assert os.path.exists(res["best_checkpoint"])
        assert os.path.exists(res["last_checkpoint"])

        reloaded = build_model(cfg).to(device)
        load_checkpoint(res["best_checkpoint"], reloaded, map_location=device)
        eval_res = evaluate_model(reloaded, loaders["test"], device=device, compute_surface=True)
        assert "mean" in eval_res
        assert 0.0 <= eval_res["mean"]["dice"] <= 1.0
