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
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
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
    "strict_data": False,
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
    p.add_argument("--strict-data", action="store_true",
                   help="缺失任意 pair 图片时立即报错，正式复现建议开启")
    p.add_argument("--max-steps", type=int, help="最多执行的 optimizer update 次数")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", type=Path, help="推理用分类头权重文件")
    p.add_argument("--resume", type=Path, help="训练 checkpoint；恢复分类头、优化器、调度器和进度")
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
    cfg["strict_data"] = bool(args.strict_data or cfg.get("strict_data", False))
    cfg["max_steps"] = args.max_steps
    cfg["eval_only"] = args.eval_only
    cfg["checkpoint"] = args.checkpoint
    cfg["resume"] = args.resume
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


def make_loader(dataset, batch_size, workers, shuffle=True, world_size=1, rank=0):
    if len(dataset._resolutions) > 1 and shuffle:
        sampler = dataset.make_sampler(batch_size, shuffle=True, world_size=world_size,
                                       rank=rank, drop_last=True)
        return DataLoader(dataset, sampler=sampler, batch_size=batch_size, num_workers=workers,
                          pin_memory=torch.cuda.is_available())
    sampler = None
    if world_size > 1:
        sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=shuffle,
            drop_last=shuffle)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(shuffle and sampler is None),
                      sampler=sampler, num_workers=workers, drop_last=False,
                      pin_memory=torch.cuda.is_available())


def distributed_setup():
    """识别 torchrun 环境；普通 python 启动保持单进程行为。"""
    env = __import__("os").environ
    world_size = int(env.get("WORLD_SIZE", "1"))
    launched_by_torchrun = "RANK" in env
    local_rank = int(env.get("LOCAL_RANK", "0"))
    # NCCL 初始化前必须先绑定本进程的 GPU，否则所有 rank 可能默认使用 cuda:0。
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if (world_size > 1 or launched_by_torchrun) and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    rank = dist.get_rank() if dist.is_initialized() else 0
    return rank, (dist.get_world_size() if dist.is_initialized() else 1), local_rank


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def unwrap_model(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def make_scheduler(optimizer, total_updates, warmup_updates, base_lr, min_lr):
    """用 PyTorch scheduler 保存完整调度状态，step 次数就是 optimizer update 次数。"""
    def multiplier(step):
        if warmup_updates:
            if step < warmup_updates:
                return max(1.0 / warmup_updates, step / warmup_updates)
            progress = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        else:
            progress = step / max(1, total_updates)
        return (min_lr + (base_lr - min_lr) *
                (1 + math.cos(math.pi * min(progress, 1.0))) / 2) / base_lr
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, criterion, device,
                    epoch, cfg, update):
    temp_time = time.time()
    model.train()
    loader.dataset.set_epoch(epoch)
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    optimizer.zero_grad(set_to_none=True)
    running, batches = 0.0, 0
    accum = int(cfg["accum_iter"])
    for batch_idx, views in enumerate(loader):
        view1, view2 = (move_view(views[0], device), move_view(views[1], device))
        labels = view1["dopp_label"].long()
        with torch.autocast(device_type=device.type, enabled=bool(cfg["amp"] and device.type == "cuda")):
            result = model(view1, view2, classify=True)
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
                unwrap_model(model).classifier.parameters(), float("inf"), error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            update += 1
            scheduler.step()
            if is_main_process() and (update % 100 == 0 or update == 1 or update == cfg["max_steps"]):
                print(f"epoch={epoch + 1} update={update} loss={loss.item():.6f} "
                      f"lr={optimizer.param_groups[0]['lr']:.3e} grad_norm={grad_norm.item():.4f} time={time.time() - temp_time:.2f}s", flush=True)
                temp_time = time.time()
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
            result = model(view1, view2, classify=True)
        loss_sum += classification_loss(result["logits"], view1["dopp_label"]).item() * len(view1["img"])
        scores.extend(result["match_score"].cpu().tolist())
        labels.extend(view1["dopp_label"].long().cpu().tolist())
    if dist.is_initialized():
        gathered = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, (scores, labels, loss_sum))
        scores = [item[0] for item in gathered]
        labels = [item[1] for item in gathered]
        scores = np.concatenate(scores) if scores else np.empty(0)
        labels = np.concatenate(labels) if labels else np.empty(0, dtype=np.int64)
        loss_values = [item[2] for item in gathered]
        loss_sum = sum(loss_values)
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


def save_classifier_checkpoint(path, model, cfg):
    """保存可部署的分类头文件，不包含优化器和训练进度。"""
    payload = {
        "format": "reloc3rplus-classifier-v1",
        "pretrained": str(cfg["pretrained"]),
        "backbone_config": cfg.get("backbone_config", {}),
        "head_config": cfg.get("head_config", {}),
        "classifier": unwrap_model(model).classifier.state_dict(),
    }
    torch.save(payload, path)


def save_training_checkpoint(path, model, cfg, epoch, update, optimizer, scheduler, scaler):
    """保存断点续训所需的分类头、优化器、调度器、AMP scaler 和进度。"""
    payload = {
        "format": "reloc3rplus-train-v1",
        "epoch": epoch,
        "update": update,
        "pretrained": str(cfg["pretrained"]),
        "backbone_config": cfg.get("backbone_config", {}),
        "head_config": cfg.get("head_config", {}),
        "classifier": unwrap_model(model).classifier.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "total_updates": cfg.get("total_updates"),
    }
    torch.save(payload, path)


def load_training_checkpoint(path, model, optimizer, scheduler, scaler):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("format") != "reloc3rplus-train-v1":
        raise ValueError("--resume 需要 reloc3rplus-train-v1 训练 checkpoint")
    unwrap_model(model).classifier.load_state_dict(ckpt["classifier"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return int(ckpt["epoch"]), int(ckpt["update"]), ckpt.get("total_updates")


def build_model(cfg, device):
    if cfg.get("resume"):
        model = Reloc3rPlus.from_checkpoint(str(cfg["resume"]), cfg.get("pretrained"))
    elif cfg.get("checkpoint"):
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
    rank, world_size, local_rank = distributed_setup()
    seed_everything(int(cfg["seed"]) + rank)
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    dataset_root = Path(cfg["dataset_root"])
    test_set = Doppelgangers(
        dataset_root, "test", metadata=cfg["test_metadata"],
        resolution=cfg["test_resolution"], seed=cfg["seed"],
        max_samples=cfg.get("max_test_samples"), color_jitter=False,
        strict_files=cfg["strict_data"])
    test_loader = make_loader(test_set, cfg["batch_size"], cfg["num_workers"], shuffle=False,
                              world_size=world_size, rank=rank)
    model = build_model(cfg, device)
    if is_main_process():
        print(f"rank={rank}/{world_size}; device={device}; test_pairs={len(test_set)}", flush=True)
        print(f"frozen_backbone={all(not p.requires_grad for p in model.backbone.parameters())}; "
              f"trainable_head={sum(p.numel() for p in model.classifier.parameters() if p.requires_grad):,}")
    if cfg["eval_only"]:
        metrics = evaluate(model, test_loader, device, cfg["threshold"], cfg["amp"])
        if is_main_process():
            print(json.dumps(metrics, ensure_ascii=False))
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        return
    train_set = Doppelgangers(
        dataset_root, "train", metadata=cfg["train_metadata"],
        resolution=cfg["train_resolutions"], aug_crop=cfg.get("aug_crop", 0),
        seed=cfg["seed"], max_samples=cfg.get("max_train_samples"),
        strict_files=cfg["strict_data"])
    train_loader = make_loader(train_set, cfg["batch_size"], cfg["num_workers"],
                               world_size=world_size, rank=rank)
    if is_main_process():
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
    resume_total = None
    if cfg.get("resume") and cfg.get("max_steps") is None:
        resume_meta = torch.load(cfg["resume"], map_location="cpu", weights_only=False)
        resume_total = resume_meta.get("total_updates")
    total_updates = cfg["max_steps"] or resume_total or steps_per_epoch * cfg["epochs"]
    cfg["total_updates"] = total_updates
    scheduler = make_scheduler(
        optimizer, total_updates,
        cfg["warmup_epochs"] * steps_per_epoch,
        cfg["lr"], cfg["min_lr"])
    # scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["amp"] and device.type == "cuda"))
    # 兼容版本：
    amp_enabled = bool(cfg["amp"] and device.type == "cuda")

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=amp_enabled
        )
    else:
        scaler = torch.cuda.amp.GradScaler(
            enabled=amp_enabled
        )

    start_epoch, update = 0, 0
    if cfg.get("resume"):
        start_epoch, update, _saved_total = load_training_checkpoint(
            cfg["resume"], model, optimizer, scheduler, scaler)
        if is_main_process():
            print(f"resumed={cfg['resume']}; start_epoch={start_epoch}; update={update}", flush=True)
    if dist.is_initialized():
        model = DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False)
    output_dir = Path(cfg["output_dir"])
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    if dist.is_initialized():
        dist.barrier()
    start = time.time()
    for epoch in range(start_epoch, cfg["epochs"]):
        train_metrics, update = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, criterion,
            device, epoch, cfg, update)
        test_metrics = evaluate(model, test_loader, device, cfg["threshold"], cfg["amp"])
        record = {"epoch": epoch + 1, **train_metrics, **{"test_" + k: v for k, v in test_metrics.items()}}
        if is_main_process():
            print(json.dumps(record, ensure_ascii=False), flush=True)
            with (output_dir / "log.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            save_classifier_checkpoint(output_dir / "classifier-last.pth", model, cfg)
            save_training_checkpoint(output_dir / "training-last.pth", model, cfg,
                                     epoch + 1, update, optimizer, scheduler, scaler)
        if dist.is_initialized():
            dist.barrier()
        if cfg["max_steps"] and update >= cfg["max_steps"]:
            break
    if is_main_process():
        print(f"training_seconds={time.time() - start:.1f}; "
              f"classifier={output_dir / 'classifier-last.pth'}; "
              f"resume_checkpoint={output_dir / 'training-last.pth'}")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
