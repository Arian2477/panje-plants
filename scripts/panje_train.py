"""Train the Panje / GitHub plant model on every available photo.

Run: python scripts/panje_train.py          (resumes after an interruption)
     python scripts/panje_train.py --quick  (code check only, not a benchmark)
Output: results/panje_model.pt (weights + class names + cat/dog status) and results/panje_metrics.json
"""
import io, json, math, sys, time, zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent.parent
QUICK = "--quick" in sys.argv
EPOCHS, BATCH, LR, SEED = (1 if QUICK else 14), 64, 2e-4, 2027
PREFIX = "panje_quick_" if QUICK else "panje_"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN = T.Compose([T.RandomResizedCrop(224, scale=(0.35, 1)), T.RandomHorizontalFlip(), T.TrivialAugmentWide(), T.ToTensor(), NORM, T.RandomErasing(0.2)])
TEST = T.Compose([T.Resize(288), T.CenterCrop(256), T.ToTensor(), NORM])


class Photos:
    """Batches of (images, class_ids). Threads decode the next batches while the GPU works."""
    def __init__(self, table, transform, batch, weight=None, draws=None):
        self.names, self.labels = table.path.to_numpy(), torch.tensor(table.class_id.to_list())
        self.transform, self.batch, self.weight, self.draws = transform, batch, weight, draws
        self.zip = zipfile.ZipFile(ROOT / "data" / "panje_images.zip")

    def __len__(self): return self.draws // self.batch if self.draws else math.ceil(len(self.names) / self.batch)

    def load(self, ids):
        images = [Image.open(io.BytesIO(self.zip.read(self.names[i]))).convert("RGB") for i in ids]
        return torch.stack([self.transform(im) for im in images]), self.labels[ids]

    def __iter__(self):
        order = torch.arange(len(self.names)) if self.weight is None else torch.multinomial(self.weight, self.draws, replacement=True)
        with ThreadPoolExecutor(12) as pool:
            ready = deque()
            for ids in order.split(self.batch)[:len(self)]:
                ready.append(pool.submit(self.load, ids))
                if len(ready) > 16: yield ready.popleft().result()
            while ready: yield ready.popleft().result()


def predict(model, loader):
    """Average of the photo and its mirror image. Returns (N, classes) probabilities."""
    model.eval(); out = []
    with torch.inference_mode(), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        for x, _ in loader:
            x = x.to(DEVICE, non_blocking=True)
            out.append(((model(x).softmax(1) + model(x.flip(3)).softmax(1)) / 2).float().cpu())
    return torch.cat(out).numpy()


def scores(prob, y, labels):
    top = prob.argmax(1)
    result = dict(photos=len(y), top1=float((top == y).mean()), top3=float((np.argsort(prob, 1)[:, -3:] == y[:, None]).any(1).mean()),
                  macro_f1=float(f1_score(y, top, average="macro", zero_division=0)))
    for pet in ("cat", "dog"):      # the clinically dangerous mistake
        status = labels[pet].to_numpy()
        toxic = status[y] == "toxic"
        result[f"{pet}_toxic_called_non_toxic"] = float((status[top][toxic] == "non_toxic").mean())
    return result


def main():
    torch.manual_seed(SEED); torch.set_num_threads(1)      # the image threads already use the CPU
    table, labels = pd.read_csv(ROOT / "data/panje_dataset.csv", low_memory=False), pd.read_csv(ROOT / "data/panje_labels.csv")
    parts = {s: table[table.split.eq(s)].reset_index(drop=True) for s in ("train", "val", "test")}
    if QUICK: parts = {s: p.sample(min(256, len(p)), random_state=1).reset_index(drop=True) for s, p in parts.items()}

    # Rare classes are drawn more often: weight = 1 / sqrt(class size). One epoch = 100k draws at most.
    size = parts["train"].class_id.value_counts()
    weight = torch.as_tensor(1 / np.sqrt(parts["train"].class_id.map(size).to_numpy()))
    train = Photos(parts["train"], TRAIN, BATCH, weight, min(len(weight), 100_000))
    val, test = Photos(parts["val"], TEST, 128), Photos(parts["test"], TEST, 128)

    model = models.convnext_tiny(weights="IMAGENET1K_V1")
    model.classifier[2] = nn.Linear(768, len(labels))
    model.to(DEVICE)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.9995 if not QUICK else 0.5))
    head = [p for n, p in model.named_parameters() if n.startswith("classifier.2")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier.2")]
    optimizer = torch.optim.AdamW([dict(params=body, lr=LR), dict(params=head, lr=LR * 10)], weight_decay=0.05)
    steps, warm = EPOCHS * len(train), max(1, len(train) // 2)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    loss_fn, scaler = nn.CrossEntropyLoss(label_smoothing=0.1), torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")

    last, history, best = ROOT / f"results/{PREFIX}last.pt", [], -1
    if last.is_file() and not QUICK:
        c = torch.load(last, map_location=DEVICE, weights_only=False)
        assert c["photos"] == len(table) and c["classes"] == labels.label.tolist(), "The dataset changed: delete results/panje_last.pt first."
        for item, key in ((model, "model"), (average, "average"), (optimizer, "optimizer"), (schedule, "schedule"), (scaler, "scaler")): item.load_state_dict(c[key])
        history, best = c["history"], c["best"]
    for epoch in range(len(history), EPOCHS):
        model.train(); start, total = time.time(), 0.0
        for step, (x, y) in enumerate(train, 1):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"): loss = loss_fn(model(x), y)
            optimizer.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(optimizer); scaler.update(); schedule.step(); average.update_parameters(model)
            total += loss.item()
            if step % 200 == 0: print(f"epoch {epoch + 1} step {step}/{len(train)} loss {total / step:.3f} {step * BATCH / (time.time() - start):.0f} photos/s", flush=True)
        row = dict(epoch=epoch + 1, train_loss=total / len(train), **scores(predict(average.module, val), parts["val"].class_id.to_numpy(), labels), seconds=round(time.time() - start))
        history.append(row); print(row, flush=True)
        if row["macro_f1"] > best:
            best = row["macro_f1"]
            torch.save(dict(model=average.module.state_dict(), architecture="convnext_tiny", labels=labels.to_dict("records"), epoch=epoch + 1), ROOT / f"results/{PREFIX}model.pt")
        torch.save(dict(model=model.state_dict(), average=average.state_dict(), optimizer=optimizer.state_dict(), schedule=schedule.state_dict(), scaler=scaler.state_dict(),
                        history=history, best=best, photos=len(table), classes=labels.label.tolist()), last)
        pd.DataFrame(history).to_csv(ROOT / f"results/{PREFIX}history.csv", index=False)

    # Best epoch and answer threshold come from validation; the test photos are used once, here.
    saved = torch.load(ROOT / f"results/{PREFIX}model.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(saved["model"])
    pv, yv = predict(model, val), parts["val"].class_id.to_numpy()
    right, conf = pv.argmax(1) == yv, pv.max(1)
    lowest = lambda goal: next((t for t in np.arange(0.30, 1, 0.01) if (conf >= t).any() and right[conf >= t].mean() >= goal), 0.99)
    threshold, safe = lowest(0.97), lowest(0.99)      # the word "non-toxic" needs the stricter score
    pt, yt = predict(model, test), parts["test"].class_id.to_numpy()
    sure = pt.max(1) >= threshold
    policy = {}
    for pet in ("cat", "dog"):
        status = labels[pet].to_numpy(); top = pt.argmax(1); said = (status[top] == "non_toxic") & (pt.max(1) >= safe)
        policy[pet] = dict(toxic_photos=int((status[yt] == "toxic").sum()), called_non_toxic=int((said & (status[yt] == "toxic")).sum()),
                           non_toxic_photos=int((status[yt] == "non_toxic").sum()), confirmed_non_toxic=int((said & (status[yt] == "non_toxic")).sum()))
    metrics = dict(classes=len(labels), best_epoch=saved["epoch"], **scores(pt, yt, labels), threshold=float(threshold), safe_threshold=float(safe), safe_policy=policy, answered=float(sure.mean()),
                   answered_accuracy=float((pt.argmax(1) == yt)[sure].mean()) if sure.any() else None, quick_check=QUICK)
    saved.update(threshold=float(threshold), safe_threshold=float(safe), metrics=metrics); torch.save(saved, ROOT / f"results/{PREFIX}model.pt")
    parts["test"].assign(prediction=labels.label.to_numpy()[pt.argmax(1)], score=pt.max(1))[["path", "label", "prediction", "score", "source"]].to_csv(ROOT / f"results/{PREFIX}test_predictions.csv", index=False)
    (ROOT / f"results/{PREFIX}metrics.json").write_text(json.dumps(metrics, indent=2)); print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
