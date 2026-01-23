import os
import json
import random
from collections import Counter

import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torchvision import transforms as T
from torchvision.models.video import r3d_18, R3D_18_Weights
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
from tqdm import tqdm
import argparse

try:
    from turbojpeg import TurboJPEG
    _JPEG = TurboJPEG()
    USE_TURBOJPEG = True
    print("[INFO] Using TurboJPEG for JPEG decoding.")
except Exception:
    _JPEG = None
    USE_TURBOJPEG = False
    print("[INFO] TurboJPEG not found; using cv2.imread().")


VIDEO_ROOT = "ForTraining"
CLASSES_JSON = "ClassesTraining.json"
CACHE_DIR = "frame_cache"
OUTPUT_DIR = "checkpoints_metrics"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NUM_EPOCHS = 10
BATCH_SIZE = 16
NUM_WORKERS = 4
MAX_FRAMES = 32
IMAGE_SIZE = 128
LR = 3e-4
WEIGHT_DECAY = 1e-4
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRINT_EVERY = 20
USE_AMP = True
CLIP_GRAD_NORM = 5.0

TOP_K_CLASSES = 80
MIN_SAMPLES_PER_CLASS = 11

NORM_MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1)
NORM_STD  = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

EXCLUDE_DATASETS = {
}


def sample_frame_indices(n_frames: int, target_len: int):
    if n_frames <= 0:
        return [0] * target_len
    if n_frames >= target_len:
        idxs = np.linspace(0, n_frames - 1, target_len)
        return [int(x) for x in idxs]
    else:
        idxs = list(range(n_frames))
        while len(idxs) < target_len:
            idxs.append(idxs[-1])
        return idxs[:target_len]


def save_confusion_matrix(y_true, y_pred, classes, path, normalize=False, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)
        fmt = ".2f"
    else:
        fmt = "d"

    plt.figure(figsize=(max(8, len(classes)*0.2), max(6, len(classes)*0.2)))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=90, fontsize=6)
    plt.yticks(ticks, classes, fontsize=6)

    thresh = cm.max() / 2.0
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, f"{cm[i, j]:{fmt}}",
                 ha="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontsize=6)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def compute_metrics_and_report(labels, preds, classes, out_dir, prefix="val"):
    try:
        report = classification_report(labels, preds, target_names=classes, zero_division=0)
    except Exception:
        report = "Classification report failed."
    with open(os.path.join(out_dir, f"{prefix}_classification_report.txt"), "w") as f:
        f.write(report)


class VideoTransformTrain:
    def __init__(self, image_size=IMAGE_SIZE):
        self.image_size = image_size
        self.color_jitter = T.ColorJitter(0.3, 0.3, 0.3)

    def apply(self, frames):
        if len(frames) == 0:
            return torch.zeros((3, MAX_FRAMES, self.image_size, self.image_size))

        do_flip = random.random() < 0.5
        out = []

        for f in frames:
            img = f
            if img.ndim != 3 or img.shape[2] != 3:
                continue
            if img.shape[0] != self.image_size or img.shape[1] != self.image_size:
                img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)

            if do_flip:
                img = cv2.flip(img, 1)

            pil = T.ToPILImage()(img)
            pil = self.color_jitter(pil)
            t = T.ToTensor()(pil)
            out.append(t)

        if len(out) == 0:
            return torch.zeros((3, MAX_FRAMES, self.image_size, self.image_size))

        st = torch.stack(out, dim=0)
        st = (st - NORM_MEAN) / NORM_STD
        st = st.permute(1, 0, 2, 3)

        T_now = st.shape[1]
        if T_now < MAX_FRAMES:
            pad = st[:, -1:, :, :].repeat(1, MAX_FRAMES - T_now, 1, 1)
            st = torch.cat([st, pad], dim=1)
        elif T_now > MAX_FRAMES:
            st = st[:, :MAX_FRAMES, :, :]

        return st


class VideoTransformEval:
    def __init__(self, image_size=IMAGE_SIZE):
        self.image_size = image_size

    def apply(self, frames):
        if len(frames) == 0:
            return torch.zeros((3, MAX_FRAMES, self.image_size, self.image_size))

        out = []
        for f in frames:
            img = f
            if img.ndim != 3 or img.shape[2] != 3:
                continue
            if img.shape[0] != self.image_size or img.shape[1] != self.image_size:
                img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            t = T.ToTensor()(img)
            out.append(t)

        if len(out) == 0:
            return torch.zeros((3, MAX_FRAMES, self.image_size, self.image_size))

        st = torch.stack(out, dim=0)
        st = (st - NORM_MEAN) / NORM_STD
        st = st.permute(1, 0, 2, 3)

        T_now = st.shape[1]
        if T_now < MAX_FRAMES:
            pad = st[:, -1:, :, :].repeat(1, MAX_FRAMES - T_now, 1, 1)
            st = torch.cat([st, pad], dim=1)
        elif T_now > MAX_FRAMES:
            st = st[:, :MAX_FRAMES, :, :]

        return st


class ASLVideoDataset(Dataset):
    def __init__(self, samples, transform, max_frames=MAX_FRAMES):
        self.samples = samples
        self.transform = transform
        self.max_frames = max_frames
        self.corrupted_log = os.path.join(OUTPUT_DIR, "corrupted_jpeg_cache.txt")

    def __len__(self):
        return len(self.samples)

    def _get_cache_dir(self, video_path: str) -> str:
        vname = os.path.splitext(os.path.basename(video_path))[0]
        return os.path.join(CACHE_DIR, vname)

    def _infer_last_frame_index(self, vdir: str) -> int:
        meta_path = os.path.join(vdir, "meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                for k in ("frames_written", "num_frames"):
                    if k in meta and int(meta[k]) > 0:
                        return int(meta[k])
            except Exception:
                pass

        files = [f for f in os.listdir(vdir) if f.lower().endswith(".jpg")]
        if not files:
            return 0

        max_idx = 0
        for f in files:
            stem = os.path.splitext(f)[0]
            try:
                idx = int(stem)
                if idx > max_idx:
                    max_idx = idx
            except Exception:
                continue
        return max_idx

    def _read_frame(self, fp: str):
        try:
            if USE_TURBOJPEG:
                with open(fp, "rb") as f:
                    img = _JPEG.decode(f.read())
            else:
                img = cv2.imread(fp)
                if img is None:
                    return None
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if img is None or not isinstance(img, np.ndarray):
                return None
            if img.ndim != 3 or img.shape[2] != 3:
                return None
            if img.size == 0 or min(img.shape[0], img.shape[1]) < 10:
                return None

            return img
        except Exception:
            return None

    def _load_selected_frames(self, video_path: str, start_frame: int, end_frame: int):
        vdir = self._get_cache_dir(video_path)
        if not os.path.isdir(vdir):
            return []

        last_idx = self._infer_last_frame_index(vdir)
        if last_idx <= 0:
            return []

        s = int(start_frame) if start_frame is not None else 1
        e = int(end_frame) if end_frame is not None else -1

        s = max(1, s)
        if e < 0:
            e = last_idx
        else:
            e = min(e, last_idx)

        if e < s:
            return []

        segment_len = e - s + 1
        idxs = sample_frame_indices(segment_len, self.max_frames)
        frame_numbers = [s + i for i in idxs]

        frames = []
        for fn in frame_numbers:
            fp = os.path.join(vdir, f"{fn:06d}.jpg")
            img = self._read_frame(fp)
            if img is not None:
                frames.append(img)

        return frames

    def __getitem__(self, idx):
        s = self.samples[idx]
        path = s["path"]
        label = int(s["label"])

        start_frame = s.get("start", s.get("start_frame", 1))
        end_frame = s.get("end", s.get("end_frame", -1))

        try:
            frames = self._load_selected_frames(path, start_frame, end_frame)
            if len(frames) == 0:
                raise ValueError(f"No valid frames in cache range start={start_frame}, end={end_frame}")

            clip = self.transform.apply(frames)
            return clip, label

        except Exception as e:
            with open(self.corrupted_log, "a") as f:
                f.write(f"{path}\tstart={start_frame}\tend={end_frame}\t{e}\n")

            z = torch.zeros((3, self.max_frames, IMAGE_SIZE, IMAGE_SIZE))
            return z, label


class R3DWrapper(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = R3D_18_Weights.DEFAULT if pretrained else None
        self.backbone = r3d_18(weights=weights)
        in_f = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_f, num_classes)

    def forward(self, x):
        return self.backbone(x)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0
    use_amp = USE_AMP and device.type == "cuda"

    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Train {epoch+1}")
    for i, (inputs, labels) in pbar:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        try:
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError("NaN/Inf loss")

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if CLIP_GRAD_NORM:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if CLIP_GRAD_NORM:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                optimizer.step()

        except Exception as e:
            print(f"[WARN] Skipping batch {i}: {e}")
            continue

        bs = labels.size(0)
        running_loss += loss.item() * bs
        running_correct += (outputs.argmax(1) == labels).sum().item()
        total += bs

        if (i + 1) % PRINT_EVERY == 0:
            pbar.set_postfix(loss=running_loss/total, acc=running_correct/total)

    return (running_loss/total if total else 0.0,
            running_correct/total if total else 0.0)


@torch.no_grad()
def evaluate(model, loader, criterion, device, classes, prefix="val"):
    model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0
    preds = []
    labels_all = []
    use_amp = USE_AMP and device.type == "cuda"

    for inputs, labels in tqdm(loader, desc=f"Eval ({prefix})"):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        bs = labels.size(0)
        running_loss += loss.item() * bs
        running_correct += (outputs.argmax(1) == labels).sum().item()
        total += bs

        preds.extend(outputs.argmax(1).cpu().tolist())
        labels_all.extend(labels.cpu().tolist())

    save_confusion_matrix(labels_all, preds, classes,
                          os.path.join(OUTPUT_DIR, f"cm_{prefix}.png"))
    save_confusion_matrix(labels_all, preds, classes,
                          os.path.join(OUTPUT_DIR, f"cm_{prefix}_norm.png"),
                          normalize=True)
    compute_metrics_and_report(labels_all, preds, classes, OUTPUT_DIR, prefix)

    return (running_loss/total if total else 0.0,
            running_correct/total if total else 0.0)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--top_k", type=int, default=None,
                   help="Use only top K classes by sample count. Default: all.")
    p.add_argument("--min_samples", type=int, default=20,
                   help="Minimum samples per class to keep. Default: 20.")
    p.add_argument("--exclude_datasets", nargs="*", default=[],
                   help='Datasets to exclude, e.g. --exclude_datasets MSASL ASL_DYNAMIC')
    p.add_argument("--include_datasets", nargs="*", default=None,
                   help='If provided, ONLY these datasets are used (overrides exclude).')
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_frames", type=int, default=32)
    p.add_argument("--image_size", type=int, default=112)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--run_name", type=str, default="run",
                   help="Prefix for checkpoint/report filenames.")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--demo_n", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()

    ckpt_path = os.path.join(OUTPUT_DIR, "best_model_jpeg_safe_v3.pth")

    if args.demo:
        if not os.path.exists(ckpt_path):
            raise RuntimeError(f"Missing checkpoint: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        classes_ckpt = ckpt.get("classes", None)
        if classes_ckpt is None:
            raise RuntimeError("Checkpoint missing 'classes'.")

        class_to_idx = {c: i for i, c in enumerate(classes_ckpt)}

        with open(CLASSES_JSON, "r") as f:
            data = json.load(f)

        demo_samples = []
        for cls_name, vids in data.items():
            if cls_name not in class_to_idx:
                continue
            for v in vids:
                dataset_name = v.get("dataset", "")
                if dataset_name in EXCLUDE_DATASETS:
                    continue
                path = os.path.join(VIDEO_ROOT, dataset_name, v.get("filename", ""))
                vname = os.path.splitext(os.path.basename(path))[0]
                vdir = os.path.join(CACHE_DIR, vname)
                if not os.path.isdir(vdir):
                    continue
                has_jpg = False
                try:
                    for fn in os.listdir(vdir):
                        if fn.lower().endswith(".jpg"):
                            has_jpg = True
                            break
                except Exception:
                    has_jpg = False
                if not has_jpg:
                    continue
                demo_samples.append({
                    "path": path,
                    "start": v.get("start_frame", 1),
                    "end": v.get("end_frame", -1),
                    "label": class_to_idx[cls_name],
                })

        if len(demo_samples) == 0:
            raise RuntimeError("No samples found with existing frame_cache folders containing .jpg frames.")

        random.shuffle(demo_samples)
        demo_samples = demo_samples[:min(args.demo_n, len(demo_samples))]

        model = R3DWrapper(num_classes=len(classes_ckpt), pretrained=True).to(DEVICE)
        model.load_state_dict(ckpt["model"])
        model.eval()

        demo_ds = ASLVideoDataset(demo_samples, transform=VideoTransformEval())
        demo_loader = DataLoader(
            demo_ds,
            batch_size=min(BATCH_SIZE, len(demo_ds)),
            shuffle=False,
            num_workers=0,
            pin_memory=(DEVICE.type == "cuda")
        )

        with torch.no_grad():
            for inputs, labels in demo_loader:
                inputs = inputs.to(DEVICE)
                outputs = model(inputs)
                pred = outputs.argmax(1).cpu().tolist()
                true = labels.cpu().tolist()
                print("true:", true)
                print("pred:", pred)
                print("true_classes:", [classes_ckpt[i] for i in true])
                print("pred_classes:", [classes_ckpt[i] for i in pred])
                break

        return

    with open(CLASSES_JSON, "r") as f:
        data = json.load(f)

    all_classes = list(data.keys())
    print("===== TOTAL STATISTICS =====")
    print("Total classes:", len(all_classes))
    total_instances = sum(len(v) for v in data.values())
    print("Total instances:", total_instances)

    class_counts = {cls: len(videos) for cls, videos in data.items()}
    filtered = {cls: cnt for cls, cnt in class_counts.items() if cnt >= MIN_SAMPLES_PER_CLASS}
    print(f"Classes with >= {MIN_SAMPLES_PER_CLASS} samples:", len(filtered))

    if TOP_K_CLASSES is not None:
        top_classes = sorted(filtered, key=filtered.get, reverse=True)[:TOP_K_CLASSES]
        print(f"Using TOP {TOP_K_CLASSES} classes:")
        print(top_classes)
        selected_classes = top_classes
    else:
        selected_classes = list(filtered.keys())

    classes = selected_classes
    class_to_idx = {c: i for i, c in enumerate(classes)}
    print("Final #classes:", len(classes))

    samples = []
    for cls_name in classes:
        vids = data[cls_name]
        for v in vids:
            dataset_name = v.get("dataset", "")

            if dataset_name in EXCLUDE_DATASETS:
                continue

            path = os.path.join(VIDEO_ROOT, dataset_name, v["filename"])
            if not os.path.exists(path):
                continue

            samples.append({
                "path": path,
                "start": v.get("start_frame", 1),
                "end": v.get("end_frame", -1),
                "label": class_to_idx[cls_name],
            })

    if len(samples) == 0:
        raise RuntimeError("No valid samples after filtering.")

    print("Total samples after filtering:", len(samples))

    labels = np.array([s["label"] for s in samples])
    idxs = np.arange(len(samples))

    train_idx, temp_idx = train_test_split(
        idxs, test_size=0.3, stratify=labels, random_state=SEED
    )
    temp_labels = labels[temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=temp_labels, random_state=SEED
    )

    train_samples = [samples[i] for i in train_idx]
    val_samples   = [samples[i] for i in val_idx]
    test_samples  = [samples[i] for i in test_idx]

    print(f"Train={len(train_samples)}, Val={len(val_samples)}, Test={len(test_samples)}")

    train_ds = ASLVideoDataset(train_samples, transform=VideoTransformTrain())
    val_ds   = ASLVideoDataset(val_samples,   transform=VideoTransformEval())
    test_ds  = ASLVideoDataset(test_samples,  transform=VideoTransformEval())

    counts = Counter([s["label"] for s in train_samples])
    total_train = len(train_samples)
    num_cls = len(counts)
    class_weights = {c: total_train / (num_cls * n) for c, n in counts.items()}
    sample_weights = torch.tensor(
        [class_weights[s["label"]] for s in train_samples],
        dtype=torch.float32
    )

    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    pin = DEVICE.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=pin,
        persistent_workers=(NUM_WORKERS > 0)
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin,
        persistent_workers=(NUM_WORKERS > 0)
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin,
        persistent_workers=(NUM_WORKERS > 0)
    )

    model = R3DWrapper(num_classes=len(classes), pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(enabled=(USE_AMP and DEVICE.type == "cuda"))

    best_val_acc = 0.0

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optim"])
        if scaler and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        best_val_acc = ckpt.get("best", 0.0)
        saved_classes = ckpt.get("classes", classes)
        print(f"[RESUME] best_val_acc={best_val_acc:.4f}")
        if saved_classes != classes:
            print("[WARN] Classes in checkpoint differ from current JSON.")

    for epoch in range(NUM_EPOCHS):
        try:
            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion,
                                              optimizer, scaler, DEVICE, epoch)
            va_loss, va_acc = evaluate(model, val_loader, criterion,
                                       DEVICE, classes, prefix="val")

            print(f"[Epoch {epoch+1}/{NUM_EPOCHS}] "
                  f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                  f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}")

            if va_acc > best_val_acc:
                best_val_acc = va_acc
                torch.save({
                    "model": model.state_dict(),
                    "optim": optimizer.state_dict(),
                    "scaler": scaler.state_dict() if scaler else None,
                    "best": best_val_acc,
                    "classes": classes
                }, ckpt_path)
                print(f"[CKPT] Saved new best model (val_acc={best_val_acc:.4f})")

        except KeyboardInterrupt:
            print("Training interrupted by user.")
            break
        except Exception as e:
            print(f"[ERROR] Epoch {epoch+1} failed: {e}")
            continue

    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        classes_ckpt = ckpt.get("classes", classes)
    else:
        classes_ckpt = classes

    te_loss, te_acc = evaluate(model, test_loader, criterion,
                               DEVICE, classes_ckpt, prefix="test")
    print(f"[TEST] loss={te_loss:.4f}, acc={te_acc:.4f}")


if __name__ == "__main__":
    main()

