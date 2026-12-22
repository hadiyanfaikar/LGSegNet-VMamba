import glob
import json
import os
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.device import get_device, get_memory_stats
from utils.profiler import count_parameters
from datasets.dataset import build_dataloaders
from models.lgsegnet_vmamba import build_model
from losses.segmentation_losses import build_loss
from training.trainer import Trainer
from training.checkpoint import load_checkpoint
from evaluation.evaluator import evaluate_model
from explainability.gradcam import SegmentationGradCAM
from explainability.gradcam_plus import SegmentationGradCAMPlusPlus
from experiments.ablation import run_ablation_study
from tuning.optuna_tuner import run_optuna_tuning

st.set_page_config(
    page_title="LGSegNet-VMamba Research Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b111e; color: #e2e8f0; }
    [data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
    .metric-card { background: #161f30; border: 1px solid #263248; border-radius: 10px; padding: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)

SECTIONS = [
    "1. Overview",
    "2. Dataset Explorer",
    "3. Model Configuration",
    "4. Training Monitor",
    "5. Hyperparameter Tuning",
    "6. Model Evaluation",
    "7. Ablation Study",
    "8. Grad-CAM Visualization",
    "9. MRI Prediction",
    "10. Experiment History",
]

st.sidebar.title("LGSegNet-VMamba")
st.sidebar.caption("Explainable Brain Tumor Segmentation")
page = st.sidebar.radio("Navigation", SECTIONS)

mem = get_memory_stats()
st.sidebar.markdown("---")
st.sidebar.subheader("Hardware Monitor")
st.sidebar.write(f"GPU: `{mem.get('gpu_name', 'CPU Only')}`")
st.sidebar.write(f"RAM: `{mem['ram_used_mb']} / {mem['ram_total_mb']} MB ({mem['ram_percent']}%)`")
if mem.get("cuda_available"):
    st.sidebar.write(f"VRAM Allocated: `{mem.get('gpu_allocated_mb', 0)} / {mem.get('gpu_total_mb', 0)} MB`")


def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


if page == "1. Overview":
    st.title("LGSegNet-VMamba: Explainable Brain Tumor Segmentation")
    st.write(
        "Research framework integrating faithful **LGSegNet** (`fakhar770/LGSegNet`), "
        "**Visual Mamba (`SS2D` / `VSSBlock`)**, configurable **CBAM / Attention Gates**, "
        "**Grad-CAM / Grad-CAM++**, **Optuna HPO**, and **Ablation Studies**."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Device", "CUDA" if mem["cuda_available"] else "CPU")
    c2.metric("VRAM Total", f"{mem.get('gpu_total_mb', 0):.0f} MB")
    c3.metric("System RAM", f"{mem['ram_total_mb']:.0f} MB")
    ckpts = glob.glob("outputs/checkpoints/**/*.pth", recursive=True)
    c4.metric("Saved Checkpoints", len(ckpts))

elif page == "2. Dataset Explorer":
    st.title("Dataset Explorer")
    cfg = _load_yaml("configs/default.yaml")
    use_syn = st.checkbox("Use Synthetic MRI Samples (when BraTS NIfTI is not mounted)", value=True)
    loaders = build_dataloaders(cfg, force_synthetic=use_syn)
    st.write(
        f"Train batches: **{len(loaders['train'])}** | "
        f"Val batches: **{len(loaders['val'])}** | "
        f"Test batches: **{len(loaders['test'])}**"
    )
    batch = next(iter(loaders["train"]))
    img = batch["image"][0].numpy()
    msk = batch["mask"][0].numpy()
    col1, col2 = st.columns(2)
    ch = col1.slider("MRI Modality Channel", 0, img.shape[0] - 1, 0) if img.shape[0] > 1 else 0
    reg = col2.slider("Tumor Region (0:WT, 1:TC, 2:ET)", 0, msk.shape[0] - 1, 0) if msk.shape[0] > 1 else 0
    if img.shape[0] == 1:
        col1.caption("Single-channel MRI input (channel 0)")
    if msk.shape[0] == 1:
        col2.caption("Single-region binary tumor mask (WT)")
    c1, c2 = st.columns(2)
    c1.image((img[ch] - img[ch].min()) / (img[ch].max() - img[ch].min() + 1e-8), caption=f"MRI Channel {ch}", use_container_width=True)
    c2.image(msk[reg], caption=f"Mask Region {reg}", use_container_width=True)

elif page == "3. Model Configuration":
    st.title("Model Configuration & Parameter Inspector")
    cfg_file = st.selectbox("Config Preset", ["configs/lgsegnet.yaml", "configs/lgsegnet_vmamba.yaml", "configs/default.yaml"])
    cfg = _load_yaml(cfg_file)
    st.json(cfg)
    if st.button("Build Model & Count Parameters"):
        model = build_model(cfg)
        params = count_parameters(model)
        st.success(f"Total: {params['total_params']:,} | Trainable: {params['trainable_params']:,}")

elif page == "4. Training Monitor":
    st.title("Training Monitor")
    cfg_file = st.selectbox("Training Config", ["configs/lgsegnet_vmamba.yaml", "configs/lgsegnet.yaml"])
    epochs = st.number_input("Epochs", min_value=1, max_value=200, value=2)
    use_syn = st.checkbox("Use Synthetic Data", value=True)
    if st.button("Start Training"):
        cfg = _load_yaml(cfg_file)
        loaders = build_dataloaders(cfg, force_synthetic=use_syn)
        model = build_model(cfg)
        criterion = build_loss(cfg)
        trainer = Trainer(model, criterion, cfg, device=get_device())
        with st.spinner("Training in progress..."):
            res = trainer.fit(loaders["train"], loaders["val"], epochs=int(epochs))
        st.success(f"Done! Best Val Dice: {res['best_val_dice']:.4f}")
        if res["history"]:
            df = pd.DataFrame(res["history"])
            st.plotly_chart(px.line(df, x="epoch", y=["train_loss", "val_loss", "val_dice"], title="Training Curves"), use_container_width=True)

    csv_logs = glob.glob("outputs/logs/**/metrics.csv", recursive=True)
    if csv_logs:
        selected_log = st.selectbox("Inspect Existing Training Log", csv_logs)
        df_log = pd.read_csv(selected_log)
        st.plotly_chart(px.line(df_log, x="epoch", y=["train_loss", "val_loss", "val_dice"], title=selected_log), use_container_width=True)

elif page == "5. Hyperparameter Tuning":
    st.title("Optuna Hyperparameter Tuning")
    n_trials = st.number_input("Trials", min_value=1, max_value=50, value=2)
    use_syn = st.checkbox("Synthetic Mode", value=True)
    if st.button("Run Optuna Study"):
        with st.spinner("Running Optuna trials..."):
            best = run_optuna_tuning("configs/tuning.yaml", n_trials_override=int(n_trials), force_synthetic=use_syn)
        st.success(f"Best Val Dice: {best['best_value']:.4f}")
        st.json(best)
    if os.path.exists("outputs/tuning/tuning_results.csv"):
        st.dataframe(pd.read_csv("outputs/tuning/tuning_results.csv"))

elif page == "6. Model Evaluation":
    st.title("Model Evaluation")
    ckpts = glob.glob("outputs/**/*.pth", recursive=True)
    if not ckpts:
        st.info("No checkpoints found yet. Train a model first.")
    else:
        ckpt_path = st.selectbox("Checkpoint", ckpts)
        use_syn = st.checkbox("Synthetic Test Split", value=False)
        if st.button("Evaluate Checkpoint"):
            device = get_device()
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = ckpt.get("config") or _load_yaml("configs/default.yaml")
            model = build_model(cfg).to(device)
            load_checkpoint(ckpt_path, model, map_location=device)
            loaders = build_dataloaders(cfg, force_synthetic=use_syn)
            res = evaluate_model(model, loaders["test"], device=device, compute_surface=True)
            st.json(res)

elif page == "7. Ablation Study":
    st.title("Ablation Study (E1–E6)")
    use_syn = st.checkbox("Run with Synthetic Data", value=True)
    if st.button("Run Ablation Study"):
        with st.spinner("Running enabled ablation experiments..."):
            records = run_ablation_study("configs/ablation.yaml", force_synthetic=use_syn)
        st.dataframe(pd.DataFrame(records))
    if os.path.exists("outputs/ablation/comparison_table.csv"):
        df_ab = pd.read_csv("outputs/ablation/comparison_table.csv")
        st.dataframe(df_ab)
        if not df_ab.empty:
            st.plotly_chart(px.bar(df_ab, x="experiment", y="dice", title="Ablation Dice Comparison"), use_container_width=True)

elif page == "8. Grad-CAM Visualization":
    st.title("Grad-CAM & Grad-CAM++ Explainability")
    ckpts = glob.glob("outputs/**/*.pth", recursive=True)
    if not ckpts:
        st.info("Train a model first to generate Grad-CAM++ explanations from actual weights.")
    else:
        ckpt_path = st.selectbox("Checkpoint", ckpts)
        region = st.selectbox("Target Tumor Region", ["WT (0)", "TC (1)", "ET (2)"])
        use_syn_xai = st.checkbox("Use Synthetic Data", value=False, key="xai_syn")
        if st.button("Generate Grad-CAM & Grad-CAM++"):
            device = get_device()
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = ckpt.get("config") or _load_yaml("configs/default.yaml")
            target_idx = min(int(region.split("(")[1][0]), cfg.get("model", {}).get("num_classes", 1) - 1)
            model = build_model(cfg).to(device)
            load_checkpoint(ckpt_path, model, map_location=device)
            loaders = build_dataloaders(cfg, force_synthetic=use_syn_xai)
            batch = next(iter(loaders["val"]))
            img = batch["image"][:1].to(device)

            gcam = SegmentationGradCAM(model)
            gcampp = SegmentationGradCAMPlusPlus(model)
            m1, logits = gcam.generate(img, target_class=target_idx)
            m2, _ = gcampp.generate(img, target_class=target_idx)
            gcam.remove_hooks()
            gcampp.remove_hooks()

            bg = img[0, 0].detach().cpu().numpy()
            bg = (bg - bg.min()) / (bg.max() - bg.min() + 1e-8)
            import matplotlib.cm as cm
            heat = cm.jet(m2)[..., :3]
            bg_rgb = np.stack([bg] * 3, axis=-1)
            overlay = np.clip(bg_rgb * 0.55 + heat * 0.45, 0.0, 1.0)
            c1, c2, c3, c4 = st.columns(4)
            c1.image(bg, caption="Original MRI", use_container_width=True)
            c2.image(m1, caption="Grad-CAM", use_container_width=True)
            c3.image(m2, caption="Grad-CAM++", use_container_width=True)
            c4.image(overlay, caption="MRI + Grad-CAM++ Overlay", use_container_width=True)

elif page == "9. MRI Prediction":
    st.title("MRI Prediction")
    ckpts = sorted(glob.glob("outputs/**/*.pth", recursive=True))
    if not ckpts:
        st.info("No checkpoints found yet. Train a model first.")
    else:
        ckpt_path = st.selectbox("Checkpoint", ckpts, key="pred_ckpt")
        uploaded = st.file_uploader("Upload .npy MRI slice (H,W) or (C,H,W)", type=["npy"])
        if uploaded is not None and st.button("Run Prediction"):
            device = get_device()
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = ckpt.get("config") or _load_yaml("configs/default.yaml")
            model = build_model(cfg).to(device)
            load_checkpoint(ckpt_path, model, map_location=device)
            model.eval()

            arr = np.load(uploaded).astype(np.float32)
            in_ch = int(cfg.get("model", {}).get("in_channels", 1))
            if arr.ndim == 2:
                arr = np.stack([arr] * in_ch, axis=0)
            elif arr.ndim == 3 and arr.shape[0] != in_ch:
                arr = np.stack([arr[0]] * in_ch, axis=0)

            img_size = tuple(cfg.get("data", {}).get("image_size", [224, 224]))
            t = torch.from_numpy(arr).unsqueeze(0).to(device)
            if t.shape[2:] != img_size:
                t = torch.nn.functional.interpolate(t, size=img_size, mode="bilinear", align_corners=False)

            with torch.no_grad():
                pred = (torch.sigmoid(model(t))[0, 0].cpu().numpy() >= 0.5).astype(np.float32)
            st.image(pred, caption="Predicted WT Mask", use_container_width=True)

elif page == "10. Experiment History":
    st.title("Experiment History")
    logs = glob.glob("outputs/logs/**/metrics.csv", recursive=True)
    if not logs:
        st.info("No logged experiments yet.")
    else:
        for lp in logs:
            st.subheader(lp)
            st.dataframe(pd.read_csv(lp).tail(10))
