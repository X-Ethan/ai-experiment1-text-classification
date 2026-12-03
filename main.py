#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from dataset import CLASS_NAMES_CN, CLASSES, get_loaders
from engine import (
    evaluate_and_export,
    plot_confusion,
    plot_curves,
    plot_gradcam,
    plot_misclassified,
    plot_per_class,
    train_model,
)
from models import MobileNetCIFAR, SECNN

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CIFAR_DATA", "/workspace/data/cifar10"))
CKPT = ROOT / "checkpoints"
FIG = ROOT / "figures"
RES = ROOT / "results"
SEED = 2026


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_history(name):
    p = RES / f"{name}_history.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def maybe_train(name, model, train_loader, val_loader, device, args, lr=None):
    best = CKPT / f"{name}_best.pt"
    hist = load_history(name)
    if best.exists() and not args.train and not args.resume:
        state = torch.load(best, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"[{name}] loaded {best} (val_acc={state.get('val_acc', '?')})", flush=True)
        return hist
    start = 0
    if args.resume and (CKPT / f"{name}_last.pt").exists():
        last = torch.load(CKPT / f"{name}_last.pt", map_location=device, weights_only=False)
        start = last.get("epoch", 0)
        hist = last.get("history", hist)
        if hist is not None:
            hist["total_train_sec_base"] = hist.get("total_train_sec", 0.0)
        print(f"[{name}] resume from epoch {start}", flush=True)
    elif args.train and best.exists() and not args.resume:
        print(f"[{name}] retraining from scratch (--train)", flush=True)
        hist = None
    return train_model(
        name=name,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.epochs if name != "mobilenet" else args.mnet_epochs,
        lr=lr if lr is not None else args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience if name != "mobilenet" else args.mnet_patience,
        ckpt_dir=CKPT,
        results_dir=RES,
        label_smoothing=args.label_smoothing,
        start_epoch=start,
        history=hist if start > 0 else None,
    )


def export_one(name, model, test_loader, device, history, title_prefix):
    out, y_true, y_pred, y_conf, imgs, cm, per_class = evaluate_and_export(
        name, model, test_loader, device, FIG, RES, history=history
    )
    print(f"[{name}] test acc = {out['test_acc']*100:.2f}%  ({out['n_correct']}/{out['n_test']})", flush=True)
    for i, a in enumerate(per_class):
        print(f"    {CLASS_NAMES_CN[i]}({CLASSES[i]}): {a*100:.2f}%", flush=True)
    plot_curves({name: history} if history else {}, FIG / f"{name}_curves.png", title=f"{title_prefix}训练曲线")
    if history:
        plot_curves({name: history}, FIG / f"{name}_curves.png", title=f"{title_prefix}训练曲线")
    plot_confusion(cm, FIG / f"{name}_confusion.png", title=f"{title_prefix}测试集混淆矩阵")
    plot_per_class(per_class, out["test_acc"], FIG / f"{name}_perclass.png", title=f"{title_prefix}各类准确率")
    plot_misclassified(imgs, y_true, y_pred, y_conf, FIG / f"{name}_misclassified.png")
    plot_gradcam(model, imgs, y_true, y_pred, FIG / f"{name}_gradcam.png", device)
    return out, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="force retraining")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument(
        "--experiment",
        default="all",
        choices=["all", "secnn_aug", "secnn_noaug", "mobilenet"],
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--mnet-epochs", type=int, default=8)
    parser.add_argument("--mnet-patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    set_seed(args.seed)
    CKPT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(max(1, os.cpu_count() or 8))
    device = torch.device("cpu")
    print(f"device=cpu  threads={torch.get_num_threads()}  seed={args.seed}", flush=True)

    need = {args.experiment} if args.experiment != "all" else {"secnn_aug", "secnn_noaug", "mobilenet"}
    summaries = {}

    def has_ckpt(name):
        return (CKPT / f"{name}_best.pt").exists()

    if args.eval_only:
        missing = [n for n in sorted(need) if not has_ckpt(n)]
        if missing:
            print(f"skip missing checkpoints: {missing}", flush=True)
            need = {n for n in need if has_ckpt(n)}
        if not need:
            raise SystemExit("no checkpoints found for evaluation")

    if "secnn_aug" in need:
        print("== SE-CNN with augmentation ==", flush=True)
        model = SECNN().to(device)
        print(f"SE-CNN params = {count_params(model)/1e6:.3f}M", flush=True)
        train_loader, val_loader, test_loader, n_tr, n_va = get_loaders(
            DATA_DIR, args.batch_size, args.num_workers, 0.1, args.seed, augment=True
        )
        print(f"split: train={n_tr}  val={n_va}  test=10000  batch={args.batch_size}", flush=True)
        hist = None if args.eval_only else maybe_train(
            "secnn_aug", model, train_loader, val_loader, device, args, lr=args.lr
        )
        if args.eval_only:
            best = torch.load(CKPT / "secnn_aug_best.pt", map_location=device, weights_only=False)
            model.load_state_dict(best["model"])
            hist = load_history("secnn_aug")
        summaries["secnn_aug"] = export_one("secnn_aug", model, test_loader, device, hist, "SE-CNN（含增强）")

    if "secnn_noaug" in need:
        print("== SE-CNN without augmentation ==", flush=True)
        model = SECNN().to(device)
        train_loader, val_loader, test_loader, n_tr, n_va = get_loaders(
            DATA_DIR, args.batch_size, args.num_workers, 0.1, args.seed, augment=False
        )
        hist = None if args.eval_only else maybe_train(
            "secnn_noaug", model, train_loader, val_loader, device, args, lr=args.lr
        )
        if args.eval_only:
            best = torch.load(CKPT / "secnn_noaug_best.pt", map_location=device, weights_only=False)
            model.load_state_dict(best["model"])
            hist = load_history("secnn_noaug")
        summaries["secnn_noaug"] = export_one("secnn_noaug", model, test_loader, device, hist, "SE-CNN（无增强）")

    if "mobilenet" in need:
        print("== MobileNetV2 fine-tune ==", flush=True)
        model = MobileNetCIFAR(pretrained=True).to(device)
        print(f"MobileNetV2 params = {count_params(model)/1e6:.3f}M", flush=True)
        train_loader, val_loader, test_loader, n_tr, n_va = get_loaders(
            DATA_DIR, max(32, args.batch_size // 2), args.num_workers, 0.1, args.seed, augment=True
        )
        hist = None if args.eval_only else maybe_train(
            "mobilenet", model, train_loader, val_loader, device, args, lr=3e-4
        )
        if args.eval_only:
            best = torch.load(CKPT / "mobilenet_best.pt", map_location=device, weights_only=False)
            model.load_state_dict(best["model"])
            hist = load_history("mobilenet")
        summaries["mobilenet"] = export_one("mobilenet", model, test_loader, device, hist, "MobileNetV2 微调")

    compare = {}
    for k, (out, hist) in summaries.items():
        if hist:
            compare[k] = hist
    if len(compare) >= 2:
        labels = {
            "secnn_aug": "SE-CNN + 增强",
            "secnn_noaug": "SE-CNN 无增强",
            "mobilenet": "MobileNetV2 微调",
        }
        plot_curves({labels[k]: h for k, h in compare.items()}, FIG / "compare_curves.png", title="验证集曲线对比")

    summary = {
        "seed": args.seed,
        "device": "cpu",
        "models": {},
    }
    for k, (out, hist) in summaries.items():
        summary["models"][k] = {
            "test_acc": out["test_acc"],
            "per_class_acc": out["per_class_acc"],
            "per_class_acc_cn": out["per_class_acc_cn"],
            "best_val_acc": out.get("best_val_acc"),
            "best_epoch": out.get("best_epoch"),
            "stopped_epoch": out.get("stopped_epoch"),
            "total_train_sec": out.get("total_train_sec"),
            "n_correct": out["n_correct"],
            "n_wrong": out["n_wrong"],
        }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
