# LGSegNet-VMamba: Explainable Lightweight Hybrid Architecture for Brain Tumor Segmentation

A modular, reproducible PyTorch research framework combining the original **LGSegNet** (`fakhar770/LGSegNet`) with **Visual Mamba (`SS2D` / `VSSBlock`)**, configurable **CBAM / Attention Gates**, **Grad-CAM / Grad-CAM++** explainability, **Optuna** hyperparameter optimization, **Ablation Studies (E1–E6)**, and a **Streamlit** research dashboard.

## 1. Architecture Overview
- **Original LGSegNet (`models/lgsegnet.py`)**: Faithful reproduction of `fakhar770/LGSegNet/Model.py` (`LGSegNetEncoder` with `SSBlock`, `LiteContextBlock` + `MobileViTAttention` bottleneck, `SkipRefine` channel/spatial attention, and bilinear `LGSegNetDecoder`).
- **VMamba (`models/vmamba_block.py`)**: `SS2D` 2D Selective Scan + `VSSBlock` with automatic `mamba_ssm` CUDA kernel acceleration when available and exact PyTorch discrete selective scan fallback.
- **Hybrid Model (`models/lgsegnet_vmamba.py`)**: Supports `bottleneck`, `replace_fusion`, `post_fusion`, and `encoder_stages` integration strategies plus `none`, `cbam`, `attention_gate`, and `cbam_attention_gate` attention modes.

## 2. Installation
```bash
cd brain_tumor_lgsegnet_vmamba
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

## 3. Dataset Preparation
- **BraTS (2018 / 2020 / 2021 / 2023)**: Place patient folders containing `*_t1.nii*`, `*_t1ce.nii*`, `*_t2.nii*`, `*_flair.nii*`, and `*_seg.nii*` under `data.root_dir` in your YAML config.
- Splits are performed strictly at the **patient level** (`datasets/split.py`) to prevent slice-level data leakage.
- BraTS label mapping is version-aware (`ET=4` for BraTS 2018–2021, `ET=3` for BraTS 2023).
- Use `--synthetic` on CLI scripts to test the pipeline end-to-end without a NIfTI dataset mounted.

## 4. GPU Optimization (RTX 5050 8 GB)
- Default configs use `image_size: [224, 224]`, `batch_size: 2`, `gradient_accumulation: 2`, `amp: true` (`float16`/`bfloat16`), `grad_clip: 1.0`, `pin_memory: true`, and optional `gradient_checkpointing`.
- CUDA OOM errors trigger explicit cache clearing and error reporting (`oom_fallback: true`) rather than silently switching to CPU.

## 5. CLI Usage
```bash
# Train original LGSegNet baseline
python scripts/train.py --config configs/lgsegnet.yaml

# Train proposed LGSegNet-VMamba
python scripts/train.py --config configs/lgsegnet_vmamba.yaml

# Evaluate checkpoint on test split
python scripts/evaluate.py --checkpoint outputs/checkpoints/lgsegnet_vmamba_proposed/best_model.pth

# Generate Grad-CAM++ visualizations (WT, TC, ET)
python scripts/explain.py --checkpoint outputs/checkpoints/lgsegnet_vmamba_proposed/best_model.pth --method gradcam++

# Run Optuna hyperparameter tuning (validation split only)
python scripts/tune.py --config configs/tuning.yaml

# Run ablation study (E1-E6)
python scripts/run_ablation.py --config configs/ablation.yaml

# Predict on a single MRI slice/volume
python scripts/predict.py --checkpoint outputs/checkpoints/lgsegnet_vmamba_proposed/best_model.pth --input path/to/mri.nii.gz
```

## 6. Streamlit Research Dashboard
```bash
streamlit run app.py
```

## 7. Running Tests
```bash
pytest tests/ -v
```
