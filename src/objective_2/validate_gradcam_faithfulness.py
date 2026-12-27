"""
Quantitative Grad-CAM Faithfulness Evaluation (Deletion Confidence Drop).

Evaluates whether regions highlighted by Grad-CAM actually drive the model's
tumor prediction by comparing:
  1. Top-k% salient pixels occluded with the patch mean color (expected LARGE drop)
  2. Random k% pixels occluded with the same mask area (baseline expected SMALL drop)

If delta = (top_k_drop - random_drop) > 0, the heatmap is quantitatively faithful
to the classifier's internal decision. Does not require external XML polygons.

Usage:
  venv\\Scripts\\python.exe src\\objective_2\\validate_gradcam_faithfulness.py --max-patches 40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from src.objective_2.calibration import apply_temperature_scaling, load_temperatures
from src.objective_2.gradcam import GradCAM
from src.objective_2.model import (
    DenseNet121TumorClassifier,
    EfficientNetB0TumorClassifier,
    ResNet50TumorClassifier,
    VGG16TumorClassifier,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MODEL_SPECS = {
    "EfficientNet-B0": (EfficientNetB0TumorClassifier, "result/objective_2/checkpoints/best_model.pt"),
    "ResNet-50": (ResNet50TumorClassifier, "result/objective_2/checkpoints/resnet/best_model.pt"),
    "DenseNet-121": (DenseNet121TumorClassifier, "result/objective_2/checkpoints/densenet/best_model.pt"),
    "VGG-16": (VGG16TumorClassifier, "result/objective_2/checkpoints/vgg/best_model.pt"),
}


def _load_model(arch: str, device: torch.device) -> torch.nn.Module:
    cls, rel_ckpt = MODEL_SPECS[arch]
    ckpt_path = PROJECT_ROOT / rel_ckpt
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint missing for {arch}: {ckpt_path}")
    model = cls(pretrained=False)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _sample_tumor_patches(max_patches: int) -> List[Path]:
    test_pred_csv = PROJECT_ROOT / "result" / "objective_2" / "predictions" / "test_predictions.csv"
    if not test_pred_csv.exists():
        raise FileNotFoundError(f"Test predictions CSV not found: {test_pred_csv}")
    df = pd.read_csv(test_pred_csv)
    tumor_df = df[df["true_label"] == 1].copy()
    tumor_df = tumor_df.sample(n=min(max_patches, len(tumor_df)), random_state=42)

    paths: List[Path] = []
    for _, row in tumor_df.iterrows():
        for col in ("patch_path", "filename"):
            if col in row and pd.notna(row[col]):
                p = Path(str(row[col]))
                if not p.is_absolute():
                    p = PROJECT_ROOT / p
                if not p.exists():
                    # Fallback lookup inside data/PATCHES/TEST
                    cand = list((PROJECT_ROOT / "data" / "PATCHES" / "TEST").rglob(p.name))
                    if cand:
                        p = cand[0]
                if p.exists():
                    paths.append(p)
                    break
    return paths


def evaluate_model_faithfulness(
    arch: str,
    patch_paths: List[Path],
    top_frac: float = 0.20,
    device: torch.device = torch.device("cpu"),
) -> Dict:
    model = _load_model(arch, device)
    cam_engine = GradCAM(model)
    temps = load_temperatures()
    temp = float(temps.get(arch, 1.0))

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    rng = np.random.default_rng(42)

    salient_drops: List[float] = []
    random_drops: List[float] = []

    for p in patch_paths:
        img = Image.open(p).convert("RGB").resize((224, 224))
        img_np = np.array(img, dtype=np.float32)
        tensor = tfm(img).unsqueeze(0).to(device)

        heatmap, _ = cam_engine.generate_heatmap(
            tensor, device=device, target_class=1, probability_weighted=False
        )
        with torch.no_grad():
            orig_logit = float(model(tensor).view(-1)[0].item())
        orig_prob = float(apply_temperature_scaling(orig_logit, temperature=temp))

        # Top-k% salient mask
        thresh = float(np.quantile(heatmap, 1.0 - top_frac))
        salient_mask = heatmap >= thresh
        k_pixels = int(np.sum(salient_mask))
        if k_pixels == 0:
            continue

        mean_rgb = img_np.mean(axis=(0, 1), keepdims=True)
        occluded_salient = img_np.copy()
        occluded_salient[salient_mask] = mean_rgb

        # Random mask with identical pixel budget
        flat_idx = rng.choice(224 * 224, size=k_pixels, replace=False)
        random_mask = np.zeros(224 * 224, dtype=bool)
        random_mask[flat_idx] = True
        random_mask = random_mask.reshape(224, 224)
        occluded_random = img_np.copy()
        occluded_random[random_mask] = mean_rgb

        t_sal = tfm(Image.fromarray(np.uint8(np.clip(occluded_salient, 0, 255)))).unsqueeze(0).to(device)
        t_rnd = tfm(Image.fromarray(np.uint8(np.clip(occluded_random, 0, 255)))).unsqueeze(0).to(device)

        with torch.no_grad():
            sal_logit = float(model(t_sal).view(-1)[0].item())
            rnd_logit = float(model(t_rnd).view(-1)[0].item())

        sal_prob = float(apply_temperature_scaling(sal_logit, temperature=temp))
        rnd_prob = float(apply_temperature_scaling(rnd_logit, temperature=temp))

        salient_drops.append(orig_prob - sal_prob)
        random_drops.append(orig_prob - rnd_prob)

    cam_engine.remove_hooks()

    mean_sal = float(np.mean(salient_drops)) if salient_drops else 0.0
    mean_rnd = float(np.mean(random_drops)) if random_drops else 0.0
    win_rate = float(np.mean([s > r for s, r in zip(salient_drops, random_drops)])) if salient_drops else 0.0

    return {
        "model": arch,
        "n_patches": len(salient_drops),
        "top_fraction_occluded": top_frac,
        "temperature_used": round(temp, 6),
        "mean_salient_drop": round(mean_sal, 4),
        "mean_random_drop": round(mean_rnd, 4),
        "faithfulness_delta": round(mean_sal - mean_rnd, 4),
        "salient_beats_random_rate": round(win_rate, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Grad-CAM faithfulness via deletion test.")
    parser.add_argument("--max-patches", type=int, default=40)
    parser.add_argument("--top-frac", type=float, default=0.20)
    args = parser.parse_args()

    device = torch.device("cpu")
    patches = _sample_tumor_patches(args.max_patches)
    if not patches:
        raise RuntimeError("No CAMELYON16 test tumor patches found on disk.")

    results = [
        evaluate_model_faithfulness(arch, patches, top_frac=args.top_frac, device=device)
        for arch in MODEL_SPECS
    ]
    out_path = PROJECT_ROOT / "result" / "objective_2" / "metrics" / "gradcam_faithfulness_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
