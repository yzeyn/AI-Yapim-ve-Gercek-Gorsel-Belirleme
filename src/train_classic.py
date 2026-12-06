"""Yöntem 1: El yapımı görüntü işleme özellikleri + klasik makine öğrenmesi."""
import joblib
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config
from .data import load_split
from .evaluate import plot_feature_importance, report
from .features import FEATURE_NAMES, extract_features

FEATURE_CACHE = config.DATA_DIR / "features.npz"


def _feat(path):
    return extract_features(np.asarray(Image.open(path).convert("RGB")))


def compute_features(paths, desc=""):
    print(f"Özellik çıkarılıyor ({desc}, {len(paths)} görsel)...")
    return np.stack(Parallel(n_jobs=-1)(delayed(_feat)(p) for p in paths))


def get_features():
    """Özellikleri hesaplar ve önbelleğe alır (splits.csv değişirse yeniden hesaplar)."""
    tr_p, y_tr = load_split(("train", "val"))   # klasik yöntemde val'i CV ile değiştiriyoruz
    te_p, y_te = load_split("test")
    key = np.array([p.name for p in tr_p + te_p])
    if FEATURE_CACHE.exists():
        c = np.load(FEATURE_CACHE)
        if c["key"].shape == key.shape and (c["key"] == key).all():
            return c["X_tr"], y_tr, c["X_te"], y_te
    X_tr, X_te = compute_features(tr_p, "train+val"), compute_features(te_p, "test")
    np.savez(FEATURE_CACHE, X_tr=X_tr, X_te=X_te, key=key)
    return X_tr, y_tr, X_te, y_te


def train_classic():
    X_tr, y_tr, X_te, y_te = get_features()
    print(f"Özellik matrisi: {X_tr.shape}")
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)

    candidates = {
        "SVM": GridSearchCV(
            Pipeline([("scaler", StandardScaler()),
                      ("clf", SVC(probability=True, class_weight="balanced",
                                  random_state=config.SEED))]),
            {"clf__C": [0.3, 1, 3, 10, 30], "clf__gamma": ["scale", 0.003, 0.01, 0.03]},
            cv=cv, scoring="roc_auc", n_jobs=-1),
        "Random Forest": GridSearchCV(
            RandomForestClassifier(class_weight="balanced", random_state=config.SEED, n_jobs=-1),
            {"n_estimators": [300, 600], "max_depth": [None, 12], "min_samples_leaf": [1, 3]},
            cv=cv, scoring="roc_auc", n_jobs=-1),
    }

    best_name, best_model, best_score = None, None, -1
    for name, search in candidates.items():
        search.fit(X_tr, y_tr)
        print(f"{name:14s} CV ROC-AUC = {search.best_score_:.3f}  parametreler={search.best_params_}")
        if search.best_score_ > best_score:
            best_name, best_model, best_score = name, search.best_estimator_, search.best_score_

    rf = candidates["Random Forest"].best_estimator_
    plot_feature_importance(FEATURE_NAMES, rf.feature_importances_,
                            "Random Forest — En önemli 20 özellik")

    print(f"\nEn iyi model (CV'ye göre): {best_name}")
    prob = best_model.predict_proba(X_te)[:, 1]
    report(f"Klasik {best_name}", y_te, (prob >= 0.5).astype(int), prob)

    out = config.MODELS_DIR / "classic.joblib"
    joblib.dump({"model": best_model, "name": best_name}, out)
    print(f"Model kaydedildi: {out}")
