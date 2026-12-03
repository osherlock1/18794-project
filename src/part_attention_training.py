"""Training loop for PartAttentionModel, ported from notebooks/final-model.ipynb.

Same recipe as the notebook: GPU augmentation, AdamW + OneCycleLR, label smoothing, fp16 autocast, grad clipping,
EMA of the weights (best checkpoint chosen on EMA val accuracy), torch.compile on CUDA. Added for scripts:
- the run is configured from the YAML config (see configs/popsign_final_cross.yaml),
- a "last" checkpoint every epoch, so a run that was killed (e.g. Colab recycled the runtime) resumes,
- the best EMA checkpoint is evaluated on the test split at the end,
- checkpoints include the feature normalization, which inference (the demo) needs.

Started from scripts/run_training.py when the config has `pipeline: part_attention`.
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from src.part_attention import PartAttentionModel
from src.part_attention_data import Layout, MAX_LEN, PAD_TO, features, gpu_augment, make_loaders, norm_to, prepare


def run(config, run_name, data_dir, weights_dir, device):
    seed = config.get("seed", 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data_dir, weights_dir = Path(data_dir), Path(weights_dir)
    weights_dir.mkdir(exist_ok=True)
    best_path = weights_dir / f"{run_name}_best.pt"
    last_path = weights_dir / f"{run_name}_last.pt"

    # ---------------------------------------------------------------- data
    with open(data_dir / "selected_landmarks.json") as f:
        groups = json.load(f)["groups"]
    lay = Layout(groups)
    data = np.load(data_dir / "landmarks.npy", mmap_mode="r")
    meta = pd.read_csv(data_dir / "meta.csv")

    t0 = time.perf_counter()
    meta, norm = prepare(data, meta, lay, seed=seed)
    print(f"prepare: {time.perf_counter() - t0:.0f}s", flush=True)
    train_loader, val_loader, test_loader = make_loaders(
        data, meta, lay, batch_size=config["batch_size"], workers=config.get("num_workers", 2), seed=seed
    )
    print(f"Train Size: {len(train_loader.dataset)}, Val Size: {len(val_loader.dataset)}, "
          f"Test Size: {len(test_loader.dataset)}", flush=True)

    # ---------------------------------------------------------------- model
    m = config.get("model_args", {})
    model_kwargs = dict(
        n_cls=config.get("num_classes", 250),
        d=m.get("d", 192),
        n_heads=m.get("n_heads", 4),
        n_blocks=m.get("n_blocks", 3),
        dropout=m.get("dropout", 0.2),
        drop_path=m.get("drop_path", 0.1),
        T_max=MAX_LEN,
        hand_dim=lay.hand_dim,
        face_dim=lay.face_dim,
        cross_mode=config.get("cross_mode", "self"),
    )
    raw_model = PartAttentionModel(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    print(f"PartAttentionModel cross_mode={model_kwargs['cross_mode']}: {n_params:,} parameters", flush=True)

    ema_model = AveragedModel(raw_model, multi_avg_fn=get_ema_multi_avg_fn(config.get("ema_decay", 0.999)))
    model, features_fn = raw_model, features
    if config.get("compile", True) and device == "cuda":
        for name in ("cache_size_limit", "recompile_limit"):
            if hasattr(torch._dynamo.config, name):
                setattr(torch._dynamo.config, name, 32)
        model = torch.compile(raw_model, mode="reduce-overhead", dynamic=False)
        features_fn = torch.compile(features, dynamic=False)

    norm_dev = norm_to(norm, device)
    amp = dict(device_type=device, dtype=torch.float16, enabled=(device == "cuda"))
    label_smoothing = config["criterion"].get("label_smoothing", 0.0)

    def forward_batch(batch, train=False, net=None):
        net = model if net is None else net
        raw, lengths, strides, yb = (t.to(device, non_blocking=True) for t in batch)
        with torch.no_grad(), torch.autocast(device_type=device, enabled=False):
            if train:
                raw = gpu_augment(raw, lengths, lay)
            dom, nondom, face, mask = features_fn(raw, strides, norm_dev, lay)
        logits = net(dom, nondom, face, mask)
        return logits[torch.arange(len(yb), device=device), lengths // 2 - 1], yb  # last real step

    def evaluate(net, loader):
        loss = torch.zeros((), device=device)
        top1 = torch.zeros((), device=device, dtype=torch.long)
        top5 = torch.zeros((), device=device, dtype=torch.long)
        n = 0
        with torch.no_grad(), torch.autocast(**amp):
            for batch in loader:
                logits, yb = forward_batch(batch, net=net)
                loss += F.cross_entropy(logits.float(), yb, reduction="sum")
                top1 += (logits.argmax(1) == yb).sum()
                top5 += (logits.topk(5, dim=1).indices == yb[:, None]).any(1).sum()
                n += len(yb)
        return loss.item() / n, top1.item() / n, top5.item() / n

    # ---------------------------------------------------------------- optimization
    opt = config["optimizer"]
    if opt.get("name", "adamw") != "adamw":
        raise ValueError("the part_attention pipeline uses AdamW (optimizer.name: adamw)")
    epochs, lr = config["epochs"], opt["lr"]
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=opt.get("weight_decay", 0.0))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader),
        pct_start=config.get("scheduler", {}).get("pct_start", 0.1),
    )
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))
    grad_clip = config.get("grad_clip", 1.0)

    # ---------------------------------------------------------------- resume
    start_epoch, best_acc, best_epoch, wandb_id = 1, -1.0, 0, None
    if config.get("resume", True) and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck["epochs"] != epochs or ck["steps_per_epoch"] != len(train_loader):
            raise ValueError(
                f"{last_path} is from a run with {ck['epochs']} epochs x {ck['steps_per_epoch']} steps; this config "
                f"has {epochs} x {len(train_loader)}, so the LR schedule cannot continue. Use a new run name "
                f"(or resume: false to start over)."
            )
        raw_model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_acc, best_epoch, wandb_id = ck["epoch"] + 1, ck["best_acc"], ck["best_epoch"], ck["wandb_id"]
        print(f"Resuming from {last_path} at epoch {start_epoch} (best EMA val acc so far {best_acc:.4f})", flush=True)

    wandb.init(project="asl-signs", name=run_name, id=wandb_id, resume="allow",
               config={**config, "n_params": n_params, "pad_to": PAD_TO, "max_len": MAX_LEN},
               tags=["popsign", "partattention", f"cross_mode={model_kwargs['cross_mode']}"])
    print(f"Device being used: {device}", flush=True)

    # ---------------------------------------------------------------- train
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss = torch.zeros((), device=device)
        train_correct = torch.zeros((), device=device, dtype=torch.long)
        train_n = 0
        for batch in train_loader:
            with torch.autocast(**amp):
                logits, yb = forward_batch(batch, train=True)
                loss = F.cross_entropy(logits, yb, label_smoothing=label_smoothing)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema_model.update_parameters(raw_model)

            train_loss += loss.detach().float() * len(yb)
            train_correct += (logits.detach().argmax(1) == yb).sum()
            train_n += len(yb)

        train_loss, train_acc = train_loss.item() / train_n, train_correct.item() / train_n
        if not np.isfinite(train_loss):
            raise RuntimeError(f"Train loss is {train_loss} in epoch {epoch}; training diverged, stopping")

        model.eval()
        ema_model.eval()
        val_loss, val_acc, val_top5 = evaluate(model, val_loader)
        ema_loss, ema_acc, ema_top5 = evaluate(ema_model.module, val_loader)
        lr_now, dt = scheduler.get_last_lr()[0], time.perf_counter() - t0

        wandb.log({
            "epoch": epoch,
            "train/loss": train_loss, "train/acc": train_acc,
            "val/loss": val_loss, "val/acc": val_acc, "val/top5": val_top5,
            "val_ema/loss": ema_loss, "val_ema/acc": ema_acc, "val_ema/top5": ema_top5,
            "lr": lr_now, "epoch_time_s": dt,
        })
        print(f"epoch {epoch:3d} | {dt:5.1f}s | lr {lr_now:.2e} | "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"ema loss {ema_loss:.4f} acc {ema_acc:.4f} top5 {ema_top5:.4f}", flush=True)

        if ema_acc > best_acc:
            best_acc, best_epoch = ema_acc, epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": ema_model.module.state_dict(),
                "val_acc": ema_acc,
                "config": config,
                "model_kwargs": model_kwargs,
                "norm": norm,              # feature normalization: needed to run the model on new data
                "groups": groups,          # landmark layout the features were built with
            }, best_path)
            print(f"Saved new best EMA checkpoint (val acc {ema_acc:.4f})", flush=True)

        # written to a temp file first, so a kill during the save cannot corrupt the resume point
        torch.save({
            "epoch": epoch, "model": raw_model.state_dict(), "ema": ema_model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "best_acc": best_acc, "best_epoch": best_epoch, "wandb_id": wandb.run.id,
            "epochs": epochs, "steps_per_epoch": len(train_loader),
        }, f"{last_path}.tmp")
        os.replace(f"{last_path}.tmp", last_path)

    # ---------------------------------------------------------------- test (best EMA weights)
    ck = torch.load(best_path, map_location=device, weights_only=True)
    test_model = PartAttentionModel(**model_kwargs).to(device)
    test_model.load_state_dict(ck["model_state_dict"])
    test_model.eval()
    test_loss, test_acc, test_top5 = evaluate(test_model, test_loader)
    print(f"Test (best EMA epoch {ck['epoch']}): loss {test_loss:.4f} acc {test_acc:.4f} top5 {test_top5:.4f}",
          flush=True)
    wandb.summary.update({"test_loss": test_loss, "test_acc": test_acc, "test_top5": test_top5,
                          "best_val_acc_ema": ck["val_acc"], "best_epoch": ck["epoch"]})
    wandb.finish()
