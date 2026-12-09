"""Train and evaluate the three-class leaf classifier.

Photos go in data/healthy, data/yellowed and data/spotted.
Name them <leafID>__<number>.jpg (e.g. T012__1.jpg) so that all photos
of one leaf/plant stay in the same split.
"""
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from common import CLASSES, DATA_DIR, FOLDERS, MEAN, MODEL_PATH, STD, load_image, square

SEED = 42
EPOCHS = 20


def split_data():
    """70/15/15 split by leaf ID, done separately for each class."""
    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    seen = {}
    for label, name in enumerate(CLASSES):
        groups = {}
        folder = Path(DATA_DIR, FOLDERS[name])
        if not folder.is_dir():
            raise SystemExit(f"Folder not found: {folder.resolve()}")
        for p in sorted(folder.glob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".JPG"}:
                continue
            leaf = p.stem.split("__")[0]
            if seen.setdefault(leaf, name) != name:
                raise SystemExit(f"Leaf ID {leaf} is in two classes. Keep it in one.")
            groups.setdefault(leaf, []).append((str(p), label))
        ids = sorted(groups)
        if len(ids) < 7:
            raise SystemExit(f"'{name}' needs at least 7 different leaves; found {len(ids)}.")
        rng.shuffle(ids)
        n = max(1, round(len(ids) * 0.15))
        parts = {"test": ids[:n], "val": ids[n:2 * n], "train": ids[2 * n:]}
        for split, members in parts.items():
            for leaf in members:
                splits[split] += groups[leaf]
        print(name, {k: f"{len(v)} leaves" for k, v in parts.items()})

    with open("splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "class"])
        for split, items in splits.items():
            w.writerows([split, p, CLASSES[y]] for p, y in items)
    return splits


class Leaves(Dataset):
    def __init__(self, items, augment=False):
        self.items = items
        # No hue/saturation changes: color is the thing being recognized.
        aug = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
               transforms.RandomRotation(20)] if augment else []
        self.tf = transforms.Compose(
            aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.tf(square(load_image(path))), label


def build_model(pretrained):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    return model


@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    true, pred, loss = [], [], 0.0
    for x, y in loader:
        out = model(x)
        loss += nn.functional.cross_entropy(out, y, reduction="sum").item()
        true += y.tolist()
        pred += out.argmax(1).tolist()
    return true, pred, loss / len(true)


def main():
    torch.manual_seed(SEED)
    random.seed(SEED)
    splits = split_data()
    train = DataLoader(Leaves(splits["train"], augment=True), batch_size=16, shuffle=True)
    val = DataLoader(Leaves(splits["val"]), batch_size=16)
    test = DataLoader(Leaves(splits["test"]), batch_size=16)

    model = build_model(pretrained=True)
    for p in model.features.parameters():
        p.requires_grad = False  # train only the new classifier head
    opt = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

    best, history = float("inf"), []
    for epoch in range(EPOCHS):
        model.train()
        model.features.eval()  # keep pretrained batch-norm statistics fixed
        total = 0.0
        for x, y in train:
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        _, _, val_loss = predict_all(model, val)
        history.append((total / len(splits["train"]), val_loss))
        print(f"epoch {epoch + 1}: train {history[-1][0]:.3f}  val {val_loss:.3f}")
        if val_loss < best:
            best = val_loss
            torch.save({"state": model.state_dict(), "classes": CLASSES}, MODEL_PATH)

    plt.plot([h[0] for h in history], label="train")
    plt.plot([h[1] for h in history], label="validation")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.savefig("training_curve.png")
    plt.close()

    # Final evaluation on the untouched test set.
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True)["state"])
    true, pred, _ = predict_all(model, test)
    report = classification_report(true, pred, labels=[0, 1, 2],
                                   target_names=CLASSES, zero_division=0)
    print(report)
    Path("test_report.txt").write_text(report)
    ConfusionMatrixDisplay.from_predictions(
        true, pred, labels=[0, 1, 2], display_labels=CLASSES)
    plt.savefig("confusion_matrix.png")
    with open("test_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "actual", "predicted"])
        w.writerows([p, CLASSES[t], CLASSES[q]]
                    for (p, _), t, q in zip(splits["test"], true, pred))


if __name__ == "__main__":
    main()
