import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
import yaml

try:
    from kaggle_secrets import UserSecretsClient
except ImportError:
    UserSecretsClient = None

# ------------------------------------------------------------------------------------------- settings
REPO_URL = "https://github.com/osherlock1/18794-project.git"
BRANCH = os.environ.get("ASL_REPO_BRANCH", "main")
BASE_CONFIG = "popsign.yaml"  # config in configs/ to start from
RUN_NAME = "popsign"  # becomes the config file name and the wandb run name
ABLATION = os.environ.get("ASL_ABLATION", "baseline")
OVERRIDES = {"device": "cuda"}
REPO = os.path.join(tempfile.mkdtemp(prefix="asl-kaggle-"), "18794-project")
OUT = "/kaggle/working"


def run(*cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


# ------------------------------------------------------------------------------------------- GPU
if not torch.cuda.is_available():
    raise SystemExit(
        'No GPU: set "enable_gpu": true in kernel-metadata.json (or GPU quota is used up)'
    )
print("GPU:", torch.cuda.get_device_name(0), flush=True)

# ------------------------------------------------------------------------------------------- code
run("git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, REPO)
run("git", "-C", REPO, "log", "--oneline", "-1")
run(sys.executable, "-m", "pip", "install", "-q", "-e", REPO, "wandb", "pyyaml")

# ------------------------------------------------------------------------------------------- data
kaggle_input = Path("/kaggle/input")
hits = [
    p for p in kaggle_input.rglob("popsign-asl-landmarks")
    if all((p / filename).is_file() for filename in
           ("landmarks.npy", "meta.csv", "selected_landmarks.json"))
]
if len(hits) != 1:
    raise SystemExit("Attach tait3r/popsign-asl-landmarks (47 Signers) to the Kaggle notebook.")
data_path = str(hits[0])
print("PopSign dataset:", data_path, flush=True)

meta = pd.read_csv(f"{data_path}/meta.csv")
summary = meta.groupby("split").agg(
    clips=("sign", "size"),
    signs=("sign", "nunique"),
    signers=("participant_id", "nunique"),
)
print(summary.to_string(), flush=True)
if (summary.signs < 250).any():
    print(
        "WARNING: some split has fewer than 250 signs; the dataset is incomplete",
        flush=True,
    )

# ------------------------------------------------------------------------------------------- outputs
os.makedirs(f"{OUT}/weights", exist_ok=True)
if not os.path.islink(f"{REPO}/weights"):
    os.symlink(f"{OUT}/weights", f"{REPO}/weights")
os.environ["WANDB_DIR"] = OUT

# ------------------------------------------------------------------------------------------- config
base = f"{REPO}/configs/{BASE_CONFIG}"
if not os.path.exists(base):
    raise SystemExit(
        f"{BASE_CONFIG} not in configs/ on branch {BRANCH}; push it first. Have: {os.listdir(f'{REPO}/configs')}"
    )
with open(base) as f:
    cfg = yaml.safe_load(f)
cfg.update(OVERRIDES)
if cfg.get("device") == "mps":
    raise SystemExit("device 'mps' falls back to CPU on Kaggle; set 'cuda' or 'auto'")
config_name = f"{RUN_NAME}.yaml"
with open(f"{REPO}/configs/{config_name}", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(yaml.safe_dump(cfg, sort_keys=False), flush=True)

# ------------------------------------------------------------------------------------------- wandb
try:
    if UserSecretsClient is None:
        raise RuntimeError("kaggle_secrets not available (not running on Kaggle)")
    os.environ.setdefault("WANDB_ENTITY", "osherlock-carnegie-mellon-university")
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
except Exception as e:
    print(
        f"WARNING: no WANDB_API_KEY secret ({e!r}); logging offline to {OUT}/wandb",
        flush=True,
    )
    os.environ["WANDB_MODE"] = "offline"

# ------------------------------------------------------------------------------------------- train
run(sys.executable, "-u", "scripts/run_training.py", "--config", config_name,
    "--ablation", ABLATION, "--data-dir", data_path, cwd=REPO)
