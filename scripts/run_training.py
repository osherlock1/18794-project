import argparse
import random
from pathlib import Path

import numpy as np
import torch
import wandb
import yaml
from torch.utils.data import DataLoader, random_split

from src.datasets import ASLDataset, PopSignDataset
from src.models import CNNBase, CNNTransformer
from src.training import evaluate_accuracy, train

BASE_PATH = Path(__file__).parent.parent
DATA_PATH = BASE_PATH / "data"
DATASET_PATH = DATA_PATH / "asl-signs" / "cleaned"
CONFIG_PATH = BASE_PATH / "configs"
WEIGHTS_PATH = BASE_PATH / "weights"

MODELS = {"CNNTransformer": CNNTransformer, "CNNBase": CNNBase}

OPTIMIZERS = {
    "sgd": torch.optim.SGD,
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
}

ABLATIONS = {
    "baseline": {},
    "max_pool": {"pooling": "max"},
    "attention_pool": {"pooling": "attention"},
    "no_motion": {"motion": "zero"},
    "no_alignment": {"alignment": False},
}

CRITERIONS = {"cross_entropy": torch.nn.CrossEntropyLoss}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        required=True,
        help="Name of config file for the training.  Should be a yaml type saved in the configs dir",
    )
    parser.add_argument("--ablation", choices=ABLATIONS)
    parser.add_argument("--data-dir", type=Path, help="Override the PopSign dataset directory")
    parser.add_argument("--evaluate-test", action="store_true", help="Evaluate the best checkpoint on the test split")
    args = parser.parse_args()

    with open(CONFIG_PATH / args.config, "r") as f:
        config = yaml.safe_load(f)

    run_name = args.config.stem
    if args.ablation:
        if config.get("dataset") != "popsign" or config["model"] != "CNNTransformer":
            parser.error("--ablation requires a PopSign CNNTransformer config")
        config.update(pooling="mean", motion="velocity", alignment=True)
        config.update(ABLATIONS[args.ablation])
        config["ablation"] = args.ablation
        run_name += f"_{args.ablation}"
    if args.data_dir is not None:
        if config.get("dataset") != "popsign":
            parser.error("--data-dir requires a PopSign config")
        config["data_dir"] = str(args.data_dir.resolve())
    config["evaluate_test"] = args.evaluate_test or args.ablation is None
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])

    if config["device"] == "mps":
        device = "mps" if torch.mps.is_available() else "cpu"

    elif config["device"] == "cuda":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif config["device"] == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = "cpu"

    print(f"Device being used: {device}")

    if config.get("dataset") == "popsign":
        data_dir = DATA_PATH / config["data_dir"]
        popsign_kwargs = dict(
            n_frames=config["n_frames"], groups=config["groups"],
            motion=config.get("motion", "none"), alignment=config.get("alignment", False),
        )
        train_dataset = PopSignDataset(data_dir, "train", **popsign_kwargs)
        val_dataset = PopSignDataset(data_dir, "val", **popsign_kwargs)
        test_dataset = (
            PopSignDataset(data_dir, "test", **popsign_kwargs) if config["evaluate_test"] else None
        )
        in_dim = train_dataset.n_features
    else:
        dataset = ASLDataset(DATASET_PATH, sequence_file_name=config["data_file_name"])

        data_frames = dataset.sequences.shape[1]
        if data_frames != config["n_frames"]:
            raise ValueError(
                f"Config n_frames is {config['n_frames']} but {config['data_file_name']} has {data_frames} frames"
            )

        train_size = int(0.8 * len(dataset))
        val_size = int(0.1 * len(dataset))
        test_size = len(dataset) - train_size - val_size

        train_dataset, val_dataset, test_dataset = random_split(
            dataset,
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(config["seed"]),
        )
        in_dim = dataset.sequences.shape[2]

    print(
        f"Train Size: {len(train_dataset)}, Val Size: {len(val_dataset)}, Test Size: {len(test_dataset) if test_dataset is not None else 0}"
    )

    num_workers = config.get("num_workers", 0)
    loader_kwargs = dict(
        batch_size=config["batch_size"],
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(
        train_dataset, shuffle=True, generator=torch.Generator().manual_seed(config["seed"]), **loader_kwargs
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    model_kwargs = dict(n_frames=config["n_frames"], in_dim=in_dim)
    if config["model"] == "CNNTransformer":
        model_kwargs["pooling"] = config.get("pooling", "mean")
    model = MODELS[config["model"]](**model_kwargs).to(device)
    torch.manual_seed(config["seed"])
    config["parameters"] = sum(p.numel() for p in model.parameters())
    run = wandb.init(project="asl-signs", name=run_name, config=config,
                     group="popsign-ablations" if args.ablation else None)

    optimizer_config = dict(config["optimizer"])
    optimizer_class = OPTIMIZERS[optimizer_config.pop("name")]
    optimizer = optimizer_class(params=model.parameters(), **optimizer_config)

    criterion_config = dict(config["criterion"])
    criterion_class = CRITERIONS[criterion_config.pop("name")]
    criterion = criterion_class(**criterion_config)

    WEIGHTS_PATH.mkdir(exist_ok=True)
    checkpoint_path = WEIGHTS_PATH / f"{run_name}_{run.id}_best.pt"
    best_val_acc = (
        -1.0
    )  # below any accuracy, so the first epoch always saves a checkpoint

    def on_epoch_end(metrics):
        nonlocal best_val_acc
        wandb.log(metrics)

        if metrics["val_acc"] > best_val_acc:
            best_val_acc = metrics["val_acc"]
            torch.save(
                {
                    "epoch": metrics["epoch"],
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": best_val_acc,
                    "config": config,
                },
                checkpoint_path,
            )
            print(f"Saved new best checkpoint (val acc {best_val_acc:.2f}%)")

    train(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        trainloader=train_loader,
        valloader=val_loader,
        epochs=config["epochs"],
        device=device,
        on_epoch_end=on_epoch_end,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    print(f"Best validation accuracy: {checkpoint['val_acc']:.2f}% (epoch {checkpoint['epoch']})")
    run.summary["best_val_acc"] = checkpoint["val_acc"]
    run.summary["best_epoch"] = checkpoint["epoch"]
    if test_dataset is not None:
        test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_accuracy = evaluate_accuracy(model, test_loader, device)
        print(f"Test Accuracy (best epoch {checkpoint['epoch']}): {test_accuracy:.2f}%")
        run.summary["test_acc"] = test_accuracy
    run.finish()


if __name__ == "__main__":
    main()
