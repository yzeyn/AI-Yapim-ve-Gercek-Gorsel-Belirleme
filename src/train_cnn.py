"""Yöntem 2: Önceden eğitilmiş CNN ile transfer öğrenme (PyTorch)."""
import copy
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from . import config
from .data import load_split
from .evaluate import report

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(config.CNN_INPUT, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.1, 0.1, 0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
eval_tf = transforms.Compose([
    transforms.CenterCrop(config.CNN_INPUT),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class ImageDataset(Dataset):
    def __init__(self, paths, labels, tf):
        # Önbellek görselleri küçük (256x256) olduğu için hepsini belleğe alıyoruz
        self.images = [Image.open(p).convert("RGB") for p in paths]
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.tf = tf

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.tf(self.images[i]), self.labels[i]


def build_model(arch: str = "resnet18", pretrained: bool = True) -> nn.Module:
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 2))
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    else:
        raise ValueError(f"Bilinmeyen mimari: {arch}")
    return m


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), 1)[:, 1]
        p_flip = torch.softmax(model(torch.flip(x, dims=[3]).to(device)), 1)[:, 1]  # TTA
        probs.append(((p + p_flip) / 2).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def train_cnn(arch="resnet18", epochs=12, batch_size=32, lr=3e-4, patience=4):
    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print(f"Cihaz: {device} | Mimari: {arch}")

    loaders = {}
    for split, tf, shuffle in (("train", train_tf, True), ("val", eval_tf, False),
                               ("test", eval_tf, False)):
        paths, labels = load_split(split)
        loaders[split] = DataLoader(ImageDataset(paths, labels, tf), batch_size=batch_size,
                                    shuffle=shuffle, num_workers=0)
    y_train = loaders["train"].dataset.labels.numpy()

    model = build_model(arch).to(device)
    counts = np.bincount(y_train)
    weights = torch.tensor(len(y_train) / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"loss": [], "val_auc": [], "val_acc": []}
    best_auc, best_state, bad_epochs = -1, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        scheduler.step()

        vp, vy = predict_probs(model, loaders["val"], device)
        auc, acc = roc_auc_score(vy, vp), ((vp >= 0.5) == vy).mean()
        loss_avg = total / len(y_train)
        history["loss"].append(loss_avg); history["val_auc"].append(auc); history["val_acc"].append(acc)
        print(f"Epoch {epoch:2d}/{epochs} | loss {loss_avg:.4f} | val acc {acc:.3f} "
              f"| val AUC {auc:.3f} | {time.time() - t0:.0f}s")

        if auc > best_auc:
            best_auc, best_state, bad_epochs = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Erken durdurma.")
                break

    model.load_state_dict(best_state)
    out = config.MODELS_DIR / f"cnn_{arch}.pt"
    torch.save({"arch": arch, "state_dict": best_state}, out)
    print(f"En iyi model (val AUC={best_auc:.3f}) kaydedildi: {out}")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["loss"], marker="o"); ax[0].set_title("Eğitim kaybı"); ax[0].set_xlabel("Epoch")
    ax[1].plot(history["val_auc"], marker="o", label="val AUC")
    ax[1].plot(history["val_acc"], marker="o", label="val acc")
    ax[1].legend(); ax[1].set_title("Doğrulama"); ax[1].set_xlabel("Epoch")
    fig.tight_layout(); fig.savefig(config.RESULTS_DIR / f"cnn_{arch}_history.png", dpi=120)
    plt.close(fig)

    tp, ty = predict_probs(model, loaders["test"], device)
    report(f"CNN {arch}", ty, (tp >= 0.5).astype(int), tp)
