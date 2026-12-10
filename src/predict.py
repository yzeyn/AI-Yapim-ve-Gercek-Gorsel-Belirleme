"""Eğitilmiş modellerle tek bir görsel (veya klasör) üzerinde tahmin."""
from pathlib import Path

import joblib
import numpy as np
import torch

from . import config
from .data import load_rgb, resize_center_crop
from .features import extract_features

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def _load_cnns():
    """models/ altındaki tüm CNN modellerini (resnet18, vgg16, ...) yükler."""
    from .train_cnn import build_model, eval_tf
    predictors = []
    for path in sorted(config.MODELS_DIR.glob("cnn_*.pt")):
        ckpt = torch.load(path, map_location="cpu")
        model = build_model(ckpt["arch"], pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        @torch.no_grad()
        def predict(img, model=model):
            x = eval_tf(img).unsqueeze(0)
            p = torch.softmax(model(x), 1)[0, 1] + torch.softmax(model(torch.flip(x, [3])), 1)[0, 1]
            return float(p / 2)
        predictors.append((f"CNN ({ckpt['arch']})", f"cnn_{ckpt['arch']}", predict))
    return predictors


def _load_classic():
    path = config.MODELS_DIR / "classic.joblib"
    if not path.exists():
        return None
    bundle = joblib.load(path)
    model = bundle["model"]
    return (f"Klasik ({bundle['name']})", f"klasik_{bundle['name'].lower().replace(' ', '_')}",
            lambda img: float(model.predict_proba(extract_features(np.asarray(img))[None])[0, 1]))


def load_predictors():
    """(görünen ad, metrik anahtarı, fonksiyon) üçlülerini döndürür.

    Fonksiyon 256x256 RGB PIL görseli alır ve P(yapay zeka) döndürür; metrik anahtarı
    results/<anahtar>_metrics.json dosyasıyla eşleşir.
    """
    return [p for p in (_load_classic(),) if p] + _load_cnns()


def predict(target: str):
    predictors = load_predictors()
    if not predictors:
        raise SystemExit("Eğitilmiş model yok. Önce `python main.py classic` veya `python main.py cnn`.")

    target = Path(target)
    files = ([f for f in sorted(target.iterdir()) if f.suffix.lower() in IMG_EXT]
             if target.is_dir() else [target])
    for f in files:
        img = resize_center_crop(load_rgb(f))
        print(f"\n{f.name}")
        probs = []
        for name, _, fn in predictors:
            p = fn(img)
            probs.append(p)
            print(f"  {name:28s} P(yapay zeka) = {p:.3f}  -> {config.CLASS_NAMES[int(p >= 0.5)]}")
        if len(probs) > 1:
            avg = float(np.mean(probs))
            print(f"  {'Ortalama (ensemble)':28s} P(yapay zeka) = {avg:.3f}  -> "
                  f"{config.CLASS_NAMES[int(avg >= 0.5)]}")
