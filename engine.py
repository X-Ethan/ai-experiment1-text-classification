import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.font_manager import FontProperties
from sklearn.metrics import confusion_matrix

from dataset import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES_CN, CLASSES

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
fp = FontProperties(fname=FONT)
fp_b = FontProperties(fname=FONT_BOLD)
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["savefig.pad_inches"] = 0.08


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    return total_loss / n, correct / n


def train_model(
    name,
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    lr,
    weight_decay,
    patience,
    ckpt_dir,
    results_dir,
    label_smoothing=0.1,
    start_epoch=0,
    history=None,
):
    ckpt_dir = Path(ckpt_dir)
    results_dir = Path(results_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"{name}_best.pt"
    last_path = ckpt_dir / f"{name}_last.pt"
    hist_path = results_dir / f"{name}_history.json"

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    if history is None:
        history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": [],
            "epoch_sec": [],
            "best_val_acc": -1.0,
            "best_epoch": 0,
            "stopped_epoch": 0,
            "total_train_sec": 0.0,
        }

    if start_epoch > 0 and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    bad = 0
    t0_all = time.time()
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, None, device, train=False)
        scheduler.step()
        sec = time.time() - t0
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["epoch_sec"].append(sec)
        history["stopped_epoch"] = epoch + 1
        history["total_train_sec"] = history.get("total_train_sec_base", 0.0) + (time.time() - t0_all)
        improved = va_acc > history["best_val_acc"] + 1e-4
        if improved:
            history["best_val_acc"] = va_acc
            history["best_epoch"] = epoch + 1
            bad = 0
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_acc": va_acc}, best_path)
        else:
            bad += 1
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "history": history,
            },
            last_path,
        )
        hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[{name}] epoch {epoch+1}/{epochs}  "
            f"train {tr_loss:.4f}/{tr_acc*100:.2f}%  "
            f"val {va_loss:.4f}/{va_acc*100:.2f}%  "
            f"best {history['best_val_acc']*100:.2f}%@{history['best_epoch']}  "
            f"{sec:.1f}s",
            flush=True,
        )
        if bad >= patience:
            print(f"[{name}] early stop at epoch {epoch+1}", flush=True)
            break

    if best_path.exists():
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
    history["total_train_sec"] = history.get("total_train_sec_base", 0.0) + (time.time() - t0_all)
    hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    return history


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    ys, ps, confs, images = [], [], [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        prob = F.softmax(logits, dim=1)
        pred = prob.argmax(1)
        ys.append(y.numpy())
        ps.append(pred.cpu().numpy())
        confs.append(prob.max(1).values.cpu().numpy())
        images.append(x.cpu())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    y_conf = np.concatenate(confs)
    imgs = torch.cat(images, 0)
    return y_true, y_pred, y_conf, imgs


def denormalize(x):
    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)
    img = (x * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


def evaluate_and_export(name, model, test_loader, device, fig_dir, results_dir, history=None):
    fig_dir = Path(fig_dir)
    results_dir = Path(results_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    y_true, y_pred, y_conf, imgs = predict_all(model, test_loader, device)
    acc = float((y_true == y_pred).mean())
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    per_class = (cm.diagonal() / cm.sum(axis=1).clip(min=1)).astype(float).tolist()
    out = {
        "name": name,
        "test_acc": acc,
        "per_class_acc": {CLASSES[i]: per_class[i] for i in range(10)},
        "per_class_acc_cn": {CLASS_NAMES_CN[i]: per_class[i] for i in range(10)},
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(y_true)),
        "n_correct": int((y_true == y_pred).sum()),
        "n_wrong": int((y_true != y_pred).sum()),
    }
    if history:
        out["best_val_acc"] = history.get("best_val_acc")
        out["best_epoch"] = history.get("best_epoch")
        out["stopped_epoch"] = history.get("stopped_epoch")
        out["total_train_sec"] = history.get("total_train_sec")
        out["history"] = {
            k: history[k]
            for k in [
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "lr",
                "epoch_sec",
            ]
        }
    (results_dir / f"{name}_metrics.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        results_dir / f"{name}_preds.npz",
        y_true=y_true,
        y_pred=y_pred,
        y_conf=y_conf,
    )
    return out, y_true, y_pred, y_conf, imgs, cm, per_class


def plot_curves(histories, path, title="训练曲线"):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))
    colors = ["#1f4e79", "#c45911", "#2e7d32", "#6f42c1"]
    for i, (name, h) in enumerate(histories.items()):
        ep = range(1, len(h["train_loss"]) + 1)
        c = colors[i % len(colors)]
        if len(histories) == 1:
            axes[0].plot(ep, h["train_loss"], color=c, label="训练")
            axes[0].plot(ep, h["val_loss"], color="#c45911", linestyle="--", label="验证")
            axes[1].plot(ep, [a * 100 for a in h["train_acc"]], color=c, label="训练")
            axes[1].plot(ep, [a * 100 for a in h["val_acc"]], color="#c45911", linestyle="--", label="验证")
        else:
            axes[0].plot(ep, h["val_loss"], color=c, label=name)
            axes[1].plot(ep, [a * 100 for a in h["val_acc"]], color=c, label=name)
    axes[0].set_xlabel("Epoch", fontproperties=fp)
    axes[1].set_xlabel("Epoch", fontproperties=fp)
    axes[0].set_ylabel("Loss", fontproperties=fp)
    axes[1].set_ylabel("准确率 (%)", fontproperties=fp)
    axes[0].set_title("损失", fontproperties=fp_b)
    axes[1].set_title("准确率", fontproperties=fp_b)
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(prop=fp, fontsize=8)
    fig.suptitle(title, fontproperties=fp_b, fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm, path, title="测试集混淆矩阵"):
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(10), CLASS_NAMES_CN, fontproperties=fp, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES_CN, fontproperties=fp)
    thresh = cm.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm[i, j] > thresh else "black",
            )
    ax.set_xlabel("预测类别", fontproperties=fp)
    ax.set_ylabel("真实类别", fontproperties=fp)
    ax.set_title(title, fontproperties=fp_b)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_per_class(per_class, overall, path, title="各类准确率"):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    xs = range(10)
    bars = ax.bar(xs, [a * 100 for a in per_class], color="#2c5f8a", width=0.72)
    ax.axhline(overall * 100, color="#c45911", linestyle="--", linewidth=1.2, label=f"总体 {overall*100:.2f}%")
    ax.set_xticks(list(xs), CLASS_NAMES_CN, fontproperties=fp)
    ax.set_ylabel("准确率 (%)", fontproperties=fp)
    ax.set_ylim(0, 105)
    ax.legend(prop=fp)
    ax.set_title(title, fontproperties=fp_b)
    for b, a in zip(bars, per_class):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{a*100:.1f}", ha="center", va="bottom", fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_misclassified(imgs, y_true, y_pred, y_conf, path, n=16, seed=2026):
    wrong = np.where(y_true != y_pred)[0]
    rng = np.random.default_rng(seed)
    if len(wrong) == 0:
        return 0
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
    cols = 8
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.35, rows * 1.7))
    axes = np.atleast_2d(axes)
    for i, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if i >= len(pick):
            continue
        k = pick[i]
        ax.imshow(denormalize(imgs[k]))
        t = CLASS_NAMES_CN[int(y_true[k])]
        p = CLASS_NAMES_CN[int(y_pred[k])]
        ax.set_title(f"真:{t}\n预:{p} {y_conf[k]*100:.0f}%", fontproperties=fp, fontsize=7, color="#9b1c1c", pad=2)
    fig.suptitle("误分类样本示例", fontproperties=fp_b, fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return int(len(pick))


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self.h1 = target_layer.register_forward_hook(self._fwd)
        self.h2 = target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inp, out):
        self.activations = out.detach()

    def _bwd(self, module, gin, gout):
        self.gradients = gout[0].detach()

    def close(self):
        self.h1.remove()
        self.h2.remove()

    def __call__(self, x, class_idx=None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1)[0].item())
        logits[0, class_idx].backward()
        grad = self.gradients
        act = self.activations
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), logits.detach()


def plot_gradcam(model, imgs, y_true, y_pred, path, device, n=8, seed=2026):
    cam_tool = GradCAM(model, model.cam_layer())
    rng = np.random.default_rng(seed)
    correct = np.where(y_true == y_pred)[0]
    wrong = np.where(y_true != y_pred)[0]
    n_c = min(4, len(correct))
    n_w = min(4, len(wrong))
    pick_c = rng.choice(correct, size=n_c, replace=False) if n_c else np.array([], dtype=int)
    pick_w = rng.choice(wrong, size=n_w, replace=False) if n_w else np.array([], dtype=int)
    picks = np.concatenate([pick_c, pick_w]) if len(pick_c) + len(pick_w) else rng.choice(len(y_true), size=min(n, len(y_true)), replace=False)
    cols = len(picks)
    fig, axes = plt.subplots(2, cols, figsize=(cols * 1.35, 3.3))
    if cols == 1:
        axes = np.array(axes).reshape(2, 1)
    for i, k in enumerate(picks):
        x = imgs[k : k + 1].to(device)
        x = x.requires_grad_(True)
        cam, logits = cam_tool(x, class_idx=int(y_pred[k]))
        img = denormalize(imgs[k])
        axes[0, i].imshow(img)
        axes[0, i].axis("off")
        t = CLASS_NAMES_CN[int(y_true[k])]
        p = CLASS_NAMES_CN[int(y_pred[k])]
        color = "#1b5e20" if y_true[k] == y_pred[k] else "#9b1c1c"
        axes[0, i].set_title(f"true:{t}\npred:{p}", fontproperties=fp, fontsize=7, color=color, pad=2)
        axes[1, i].imshow(img)
        axes[1, i].imshow(cam, cmap="jet", alpha=0.45)
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_ylabel("Grad-CAM", fontproperties=fp, fontsize=8)
    fig.suptitle("Grad-CAM 关注区域（上行原图，下行热力图）", fontproperties=fp_b, fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    cam_tool.close()
    return [int(k) for k in picks]
