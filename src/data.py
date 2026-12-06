"""Veri setini indirme, temizleme, ön işleme ve bölme."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from . import config

Image.MAX_IMAGE_PIXELS = 200_000_000  # büyük görselleri kabul et ama sınırsız bırakma


def download_dataset() -> Path:
    """Kaggle veri setini kagglehub ile indirir (önceden indirildiyse önbellekten döner)."""
    import kagglehub
    return Path(kagglehub.dataset_download(config.KAGGLE_DATASET))


def find_images(raw_dir: Path):
    """Ham veri klasöründeki tüm dosyaları (yol, etiket) olarak listeler."""
    items = []
    for folder, label in config.CLASS_FOLDERS.items():
        matches = [p for p in raw_dir.rglob(folder) if p.is_dir()]
        if not matches:
            raise FileNotFoundError(f"'{folder}' klasörü bulunamadı: {raw_dir}")
        # İç içe klasörlerde (AiArtData/AiArtData) en derindekini al
        folder_path = max(matches, key=lambda p: len(p.parts))
        for f in sorted(folder_path.iterdir()):
            if f.is_file():
                items.append((f, label))
    return items


def load_rgb(path: Path) -> Image.Image:
    """Görüntüyü açar, EXIF yönünü düzeltir, şeffaflığı beyaz zeminle birleştirip RGB yapar."""
    img = Image.open(path)
    img.seek(0)  # GIF/animasyonlu görsellerde ilk kare
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def resize_center_crop(img: Image.Image, size: int = config.IMG_SIZE) -> Image.Image:
    """Kısa kenarı `size` olacak şekilde ölçekler ve ortadan kare kırpar."""
    return ImageOps.fit(img, (size, size), method=Image.Resampling.BICUBIC)


def prepare_dataset(raw_dir: Path | None = None, min_side: int = 64):
    """Görselleri doğrular, önbelleğe PNG olarak yazar, kopyaları atar ve bölmeleri oluşturur.

    Tüm görseller (sınıftan bağımsız) aynı işlemden geçirilir; böylece model dosya
    biçimi (JPEG/PNG) veya çözünürlük farkını değil, görüntü içeriğini öğrenmeye zorlanır.
    """
    raw_dir = raw_dir or download_dataset()
    items = find_images(raw_dir)
    print(f"Ham dosya sayısı: {len(items)}")

    rows, seen_hashes = [], set()
    skipped = {"bozuk/okunamayan": 0, "çok küçük": 0, "kopya": 0}
    for path, label in tqdm(items, desc="Ön işleme"):
        try:
            img = load_rgb(path)
        except Exception:
            skipped["bozuk/okunamayan"] += 1
            continue
        if min(img.size) < min_side:
            skipped["çok küçük"] += 1
            continue
        img = resize_center_crop(img)
        digest = hashlib.md5(img.tobytes()).hexdigest()
        if digest in seen_hashes:
            skipped["kopya"] += 1
            continue
        seen_hashes.add(digest)
        out = config.CACHE_DIR / f"{label}_{digest[:12]}.png"
        if not out.exists():
            img.save(out)
        rows.append({"path": out.name, "label": label, "source": path.name})

    print("Atlanan:", skipped)
    labels = np.array([r["label"] for r in rows])
    idx = np.arange(len(rows))
    trainval, test = train_test_split(idx, test_size=config.TEST_RATIO,
                                      stratify=labels, random_state=config.SEED)
    val_frac = config.VAL_RATIO / (1 - config.TEST_RATIO)
    train, val = train_test_split(trainval, test_size=val_frac,
                                  stratify=labels[trainval], random_state=config.SEED)
    split_of = {**{i: "train" for i in train}, **{i: "val" for i in val},
                **{i: "test" for i in test}}
    for i, r in enumerate(rows):
        r["split"] = split_of[i]

    with open(config.SPLITS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "split", "source"])
        w.writeheader()
        w.writerows(rows)

    for s in ("train", "val", "test"):
        ls = [r["label"] for r in rows if r["split"] == s]
        print(f"{s:5s}: {len(ls):4d} görsel  (gerçek={ls.count(0)}, yapay zeka={ls.count(1)})")
    print(f"Bölmeler kaydedildi: {config.SPLITS_CSV}")


def load_split(split: str | tuple = ("train", "val", "test")):
    """splits.csv dosyasından (yollar, etiketler) döndürür."""
    if not config.SPLITS_CSV.exists():
        raise FileNotFoundError("Önce `python main.py prepare` çalıştırın.")
    splits = (split,) if isinstance(split, str) else split
    paths, labels = [], []
    with open(config.SPLITS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] in splits:
                paths.append(config.CACHE_DIR / r["path"])
                labels.append(int(r["label"]))
    return paths, np.array(labels)
