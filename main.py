"""Yapay Zeka ile Üretilmiş vs Gerçek Görüntü Sınıflandırma

Kullanım:
    python main.py prepare                 # veri setini indir, temizle, böl
    python main.py classic                 # klasik görüntü işleme + SVM / Random Forest
    python main.py cnn [--arch resnet18|efficientnet_b0|vgg16]  # transfer öğrenme ile CNN
    python main.py gui                     # görsel seçip modelleri karşılaştıran arayüz
    python main.py compare                 # kaydedilmiş test metriklerini karşılaştır
    python main.py predict <görsel|klasör> # tahmin
    python main.py all                     # prepare + classic + cnn
"""
import argparse

from src import config


def main():
    parser = argparse.ArgumentParser(description="AI vs Gerçek görüntü sınıflandırıcı")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="Veri setini indir ve hazırla")
    p.add_argument("--data-dir", help="Elle indirilmiş veri seti klasörü (opsiyonel)")

    sub.add_parser("classic", help="Klasik özellik tabanlı modeli eğit")

    c = sub.add_parser("cnn", help="CNN modelini eğit")
    c.add_argument("--arch", default="resnet18", choices=["resnet18", "efficientnet_b0", "vgg16"])
    c.add_argument("--epochs", type=int, default=12)
    c.add_argument("--batch-size", type=int, default=32)
    c.add_argument("--lr", type=float, default=None,
                   help="Öğrenme oranı (varsayılan: resnet18/efficientnet_b0 için 3e-4, vgg16 için 1e-4)")

    pr = sub.add_parser("predict", help="Görsel veya klasör için tahmin yap")
    pr.add_argument("target")

    g = sub.add_parser("gui", help="Görsel seçip tüm modellerle karşılaştırmalı değerlendiren arayüz")
    g.add_argument("image", nargs="?", help="Açılışta değerlendirilecek görsel yolu (opsiyonel)")

    sub.add_parser("compare", help="Eğitilmiş modellerin test metriklerini karşılaştır")
    sub.add_parser("all", help="Tüm adımları sırayla çalıştır")
    args = parser.parse_args()

    if args.cmd in ("prepare", "all"):
        from pathlib import Path
        from src.data import prepare_dataset
        prepare_dataset(Path(args.data_dir) if getattr(args, "data_dir", None) else None)
    if args.cmd in ("classic", "all"):
        from src.train_classic import train_classic
        train_classic()
    if args.cmd in ("cnn", "all"):
        from src.train_cnn import train_cnn
        if args.cmd == "all":
            train_cnn()
        else:
            train_cnn(args.arch, args.epochs, args.batch_size, args.lr)
    if args.cmd == "compare":
        from src.evaluate import compare_models
        compare_models()
    if args.cmd == "predict":
        from src.predict import predict
        predict(args.target)
    if args.cmd == "gui":
        from src.gui import run_gui
        run_gui(args.image)


if __name__ == "__main__":
    main()
