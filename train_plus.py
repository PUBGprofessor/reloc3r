"""Reloc3r+ 视觉消歧训练与评估入口。

该脚本只更新 ``Reloc3rPlus.classifier``，原始 Reloc3r 主干始终冻结。
默认配置使用已经下载的 DG++ noflip 子集；完整数据集可通过 JSON 或命令行
传入更多 metadata 文件。数据路径不会被复制到 Reloc3r 项目中。
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from reloc3r.datasets.doppelgangers import Doppelgangers
from reloc3r.reloc3r_plus import (
    FocalLoss,
    Reloc3rPlus,
    classification_loss,
)


DEFAULT_CONFIG = {
    "dataset_root": r"D:\project\doppelgangers-plusplus\data",
    "pretrained": "siyan824/reloc3r-512",
    "train_metadata": ["train_pairs_noflip.npy"],
    "test_metadata": ["test_pairs.npy"],
    "train_resolutions": [[512, 384], [512, 336], [512, 288], [512, 256], [512, 160]],
    "test_resolution": [512, 336],
    "aug_crop": 16,
    "batch_size": 4,
    "epochs": 100,
    "warmup_epochs": 20,
    "lr": 1e-4,
    "min_lr": 1e-6,
    "weight_decay": 0.05,
    "accum_iter": 2,
    "num_workers": 0,
    "amp": False,
    "seed": 777,
    "output_dir": "./checkpoints/reloc3rplus",
}


def parse_args():
    p = argparse.ArgumentParser(description="Train/evaluate Reloc3r+ classifier")
    p.add_argument("--config", type=Path, help="JSON 配置文件")
    p.add_argument("--dataset-root", type=Path)
    p.add_argument("--pretrained", help="HF 模型 ID、模型目录或 .pth/.safetensors")
    p.add_argument("--train-metadata", nargs="+")
    p.add_argument("--test-metadata", nargs="+")
    p.add_argument("--train-resolutions", help="例如 512x384,336x288,256x256")
    p.add_argument("--resolution", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                   help="同时将训练和测试改为一个分辨率，适合 smoke test")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--warmup-epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--min-lr", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--accum-iter", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--max-train-samples", type=int)
    p.add_argument("--max-test-samples", type=int)
    p.add_argument("--max-steps", type=int, help="最多执行的 optimizer update 次数")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", type=Path, help="已保存的 Reloc3r+ 分类头 checkpoint")
    p.add_argument("--threshold", type=float, default=0.8)
    args = p.parse_args()
    cfg = dict(DEFAULT_CONFIG)
    if args.config:
        cfg.update(json.loads(args.config.read_text(encoding="utf-8")))
    overrides = {
        "dataset_root": args.dataset_root,
        "pretrained": args.pretrained,
        "train_metadata": args.train_metadata,
        "test_metadata": args.test_metadata,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "accum_iter": args.accum_iter,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "output_dir": args.output_dir,
        "amp": args.amp,
    }
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if args.train_resolutions:
        cfg["train_resolutions"] = [
            [int(x) for x in item.lower().split("x")] for item in args.train_resolutions.split(",")
        ]
    if args.resolution:
        cfg["train_resolutions"] = [args.resolution]
        cfg["test_resolution"] = args.resolution
    cfg["max_train_samples"] = args.max_train_samples
    cfg["max_test_samples"] = args.max_test_samples
    cfg["max_steps"] = args.max_steps
    cfg["eval_only"] = args.eval_only
    cfg["checkpoint"] = args.checkpoint
    cfg["threshold"] = args.threshold
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_view(view, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in view.items()}


def make_loader(dataset, batch_size, workers, shuffle=True):
    if len(dataset._resolutions) > 1 and shuffle:
        sampler = dataset.make_sampler(batch_size, shuffle=True, drop_last=False)
        return DataLoader(dataset, sampler=sampler, batch_size=batch_size, num_workers=workers,
                          pin_memory=torch.cuda.is_available())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, drop_last=False,
                      pin_memory=torch.cuda.is_available())


def cosine_lr(optimizer, update, total_updates, warmup_updates, base_lr, min_lr):
    if warmup_updates and update <= warmup_updates:
        lr = base_lr * update / warmup_updates
    else:
        progress = (update - warmup_updates) / max(1, total_updates - warmup_updates)
        lr = min_lr + (base_lr - min_lr) * (1 + math.cos(math.pi * min(progress, 1))) / 2
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def train_one_epoch(model, loader, optimizer, criterion, device, epoch, cfg, total_updates, update):
    model.train()
    loader.dataset.set_epoch(epoch)
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    optimizer.zero_grad(set_to_none=True)
    running, batches = 0.0, 0
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["amp"] and device.type == "cuda"))
    accum = int(cfg["accum_iter"])
    for batch_idx, views in enumerate(loader):
        if batch_idx % accum == 0:
            cosine_lr(optimizer, update + 1, total_updates,
                      cfg["warmup_epochs"] * max(1, math.ceil(len(loader) / accum)),
                      cfg["lr"], cfg["min_lr"])
        view1, view2 = (move_view(views[0], device), move_view(views[1], device))
        labels = view1["dopp_label"].long()
        with torch.autocast(device_type=device.type, enabled=bool(cfg["amp"] and device.type == "cuda")):
            result = model.classify(view1, view2)
            loss = classification_loss(result["logits"], labels, criterion)
        # 最后一个不完整的 accumulation group 也必须更新一次参数。
        if not torch.isfinite(loss):
            raise FloatingPointError(f"非有限 loss：epoch={epoch}, batch={batch_idx}, loss={loss.item()}")
        divisor = min(accum, len(loader) - batch_idx // accum * accum)
        scaled_loss = loss / divisor
        scaler.scale(scaled_loss).backward()
        running += float(loss.detach())
        batches += 1
        boundary = (batch_idx + 1) % accum == 0 or batch_idx + 1 == len(loader)
        if boundary:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.classifier.parameters(), float("inf"), error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            update += 1
            print(f"epoch={epoch + 1} update={update} loss={loss.item():.6f} "
                  f"lr={optimizer.param_groups[0]['lr']:.3e} grad_norm={grad_norm.item():.4f}", flush=True)
            if cfg["max_steps"] and update >= cfg["max_steps"]:
                break
    return {"loss": running / max(1, batches), "lr": optimizer.param_groups[0]["lr"],
            "updates": update}, update


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.8, amp=False):
    model.eval()
    scores, labels, loss_sum = [], [], 0.0
    for views in loader:
        view1, view2 = move_view(views[0], device), move_view(views[1], device)
        with torch.autocast(device_type=device.type, enabled=bool(amp and device.type == "cuda")):
            result = model.classify(view1, view2)
        loss_sum += classification_loss(result["logits"], view1["dopp_label"]).item() * len(view1["img"])
        scores.extend(result["match_score"].cpu().tolist())
        labels.extend(view1["dopp_label"].long().cpu().tolist())
    scores, labels = np.asarray(scores), np.asarray(labels)
    pred = scores > threshold
    metrics = {"count": int(len(labels)), "accuracy": float((pred == labels).mean()) if len(labels) else 0.0,
               "positive_rate": float(pred.mean()) if len(pred) else 0.0,
               "loss": loss_sum / max(1, len(labels)),
               "precision": float(((labels == 1) & pred).sum() / max(1, pred.sum())),
               "recall": float(((labels == 1) & pred).sum() / max(1, (labels == 1).sum()))}
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        if len(np.unique(labels)) > 1:
            metrics["auc"] = float(roc_auc_score(labels, scores))
            metrics["average_precision"] = float(average_precision_score(labels, scores))
    except ImportError:
        pass
    return metrics


def save_head_checkpoint(path, model, cfg, epoch, optimizer=None):
    payload = {
        "format": "reloc3rplus-head-v1",
        "epoch": epoch,
        "pretrained": str(cfg["pretrained"]),
        "backbone_config": cfg.get("backbone_config", {}),
        "head_config": cfg.get("head_config", {}),
        "classifier": model.classifier.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(payload, path)


def build_model(cfg, device):
    if cfg.get("checkpoint"):
        model = Reloc3rPlus.from_checkpoint(str(cfg["checkpoint"]), cfg.get("pretrained"))
    else:
        model = Reloc3rPlus.from_backbone_pretrained(
            cfg["pretrained"], cfg.get("backbone_config"), cfg.get("head_config"))
    return model.to(device)


def main():
    cfg = parse_args()
    for key in ("batch_size", "epochs", "accum_iter"):
        if cfg[key] <= 0:
            raise ValueError(f"{key} 必须为正数")
    if cfg["max_steps"] is not None and cfg["max_steps"] <= 0:
        raise ValueError("max_steps 必须为正数")
    if not 0 <= cfg["threshold"] <= 1 or cfg["warmup_epochs"] < 0:
        raise ValueError("threshold 需在 [0,1]，warmup_epochs 不能为负数")
    seed_everything(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_root = Path(cfg["dataset_root"])
    test_set = Doppelgangers(
        dataset_root, "test", metadata=cfg["test_metadata"],
        resolution=cfg["test_resolution"], seed=cfg["seed"],
        max_samples=cfg.get("max_test_samples"), color_jitter=False)
    test_loader = make_loader(test_set, cfg["batch_size"], cfg["num_workers"], shuffle=False)
    model = build_model(cfg, device)
    print(f"device={device}; test_pairs={len(test_set)}", flush=True)
    print(f"frozen_backbone={all(not p.requires_grad for p in model.backbone.parameters())}; "
          f"trainable_head={sum(p.numel() for p in model.classifier.parameters() if p.requires_grad):,}")
    if cfg["eval_only"]:
        print(json.dumps(evaluate(model, test_loader, device, cfg["threshold"], cfg["amp"]), ensure_ascii=False))
        return
    train_set = Doppelgangers(
        dataset_root, "train", metadata=cfg["train_metadata"],
        resolution=cfg["train_resolutions"], aug_crop=cfg.get("aug_crop", 0),
        seed=cfg["seed"], max_samples=cfg.get("max_train_samples"))
    train_loader = make_loader(train_set, cfg["batch_size"], cfg["num_workers"])
    print(f"train_pairs={len(train_set)}", flush=True)
    # 与参考训练器一致，bias 和一维归一化参数不做 weight decay。
    decay, no_decay = [], []
    for name, parameter in model.classifier.named_parameters():
        (no_decay if parameter.ndim == 1 or name.endswith(".bias") else decay).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": cfg["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.95))
    criterion = FocalLoss()
    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg["accum_iter"]))
    total_updates = cfg["max_steps"] or steps_per_epoch * cfg["epochs"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    update, start = 0, time.time()
    for epoch in range(cfg["epochs"]):
        train_metrics, update = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, cfg,
            total_updates, update)
        test_metrics = evaluate(model, test_loader, device, cfg["threshold"], cfg["amp"])
        record = {"epoch": epoch + 1, **train_metrics, **{"test_" + k: v for k, v in test_metrics.items()}}
        print(json.dumps(record, ensure_ascii=False), flush=True)
        with (output_dir / "log.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        save_head_checkpoint(output_dir / "checkpoint-last.pth", model, cfg, epoch + 1, optimizer)
        if cfg["max_steps"] and update >= cfg["max_steps"]:
            break
    print(f"training_seconds={time.time() - start:.1f}; checkpoint={output_dir / 'checkpoint-last.pth'}")


if __name__ == "__main__":
    main()
