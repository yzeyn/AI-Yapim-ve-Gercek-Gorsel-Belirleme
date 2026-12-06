"""Ortak değerlendirme ve görselleştirme yardımcıları."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             classification_report, f1_score, roc_auc_score)

from . import config


def report(name: str, y_true, y_pred, y_prob) -> dict:
    """Metrikleri yazdırır, karışıklık matrisi + ROC eğrisini results/ altına kaydeder."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }
    print(f"\n=== {name} — TEST SONUÇLARI ===")
    print(classification_report(y_true, y_pred, target_names=config.CLASS_NAMES, digits=3))
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=config.CLASS_NAMES,
                                            cmap="Blues", ax=axes[0], colorbar=False)
    axes[0].set_title(f"{name} — Karışıklık Matrisi")
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=axes[1], name=name)
    axes[1].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[1].set_title("ROC Eğrisi")
    fig.tight_layout()
    out = config.RESULTS_DIR / f"{name.lower().replace(' ', '_')}_test.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)

    with open(config.RESULTS_DIR / f"{name.lower().replace(' ', '_')}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Grafikler kaydedildi: {out}")
    return metrics


def plot_feature_importance(names, importances, title, top=20):
    order = np.argsort(importances)[::-1][:top]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([names[i] for i in order][::-1], importances[order][::-1], color="#3b6ea8")
    ax.set_title(title)
    ax.set_xlabel("Önem")
    fig.tight_layout()
    out = config.RESULTS_DIR / "feature_importance.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Özellik önemleri kaydedildi: {out}")


def compare_models():
    """results/*_metrics.json dosyalarını okuyup tablo + çubuk grafik olarak karşılaştırır."""
    files = sorted(config.RESULTS_DIR.glob("*_metrics.json"))
    if not files:
        raise SystemExit("Karşılaştırılacak sonuç yok. Önce modelleri eğitin.")
    rows = []
    for f in files:
        with open(f) as fh:
            rows.append((f.stem.replace("_metrics", ""), json.load(fh)))
    rows.sort(key=lambda r: r[1]["accuracy"], reverse=True)

    keys = ["accuracy", "f1", "roc_auc"]
    print(f"\n{'Model':22s} {'Doğruluk':>9s} {'F1':>7s} {'ROC-AUC':>8s}")
    for name, m in rows:
        print(f"{name:22s} {m['accuracy']:9.3f} {m['f1']:7.3f} {m['roc_auc']:8.3f}")

    x = np.arange(len(keys))
    w = 0.8 / len(rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (name, m) in enumerate(rows):
        bars = ax.bar(x + (i - (len(rows) - 1) / 2) * w, [m[k] for k in keys], w, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, ["Doğruluk", "F1", "ROC-AUC"])
    ax.set_ylim(0.5, 1.05)
    ax.set_title("Test kümesinde model karşılaştırması")
    ax.legend(loc="upper center", ncol=len(rows), frameon=False)
    fig.tight_layout()
    out = config.RESULTS_DIR / "model_comparison.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Karşılaştırma grafiği kaydedildi: {out}")
