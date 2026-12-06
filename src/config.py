"""Proje genelinde kullanılan ayarlar."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"          # yeniden boyutlandırılmış görüntüler (PNG)
SPLITS_CSV = DATA_DIR / "splits.csv"    # train/val/test bölünmesi
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

KAGGLE_DATASET = "cashbowman/ai-generated-images-vs-real-images"

# Klasör adı -> etiket (0 = gerçek, 1 = yapay zeka)
CLASS_FOLDERS = {"RealArt": 0, "AiArtData": 1}
CLASS_NAMES = ["Gerçek", "Yapay Zeka"]

IMG_SIZE = 256        # önbellek boyutu (kare)
CNN_INPUT = 224       # CNN giriş boyutu
SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15

for d in (DATA_DIR, CACHE_DIR, MODELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
