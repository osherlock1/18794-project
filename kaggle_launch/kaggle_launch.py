import glob
import os
import subprocess
import sys

import pandas as pd
import torch
import yaml

try:
    from kaggle_secrets import UserSecretsClient
except ImportError:
    UserSecretsClient = None

# ------------------------------------------------------------------------------------------- settings
REPO_URL = "https://github.com/osherlock1/18794-project.git"
BRANCH = "omalley/update-baseline"
BASE_CONFIG = "popsign_parts.yaml"  # config in configs/ to start from
RUN_NAME = "cross-part-baseline"  # becomes the config file name and the wandb run name
OVERRIDES = {"device": "cuda"}
DATA_LINK_NAME = "popsign_dataset"

REPO = "/tmp/18794-project"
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
if not os.path.isdir(REPO):
    run("git", "clone", "--depth", "1", "--branch", BRANCH, REPO_URL, REPO)
run("git", "-C", REPO, "log", "--oneline", "-1")
run(sys.executable, "-m", "pip", "install", "-q", "-e", REPO, "wandb", "pyyaml")

# ------------------------------------------------------------------------------------------- data
hits = [
    os.path.dirname(p)
    for p in glob.glob("/kaggle/input/**/meta.csv", recursive=True)
    if os.path.exists(os.path.join(os.path.dirname(p), "landmarks.npy"))
]
if not hits:
    raise SystemExit(
        f"Dataset not attached (no landmarks.npy + meta.csv); /kaggle/input has {os.listdir('/kaggle/input')}"
    )
data_path = hits[0]
os.makedirs(f"{REPO}/data", exist_ok=True)
link = f"{REPO}/data/{DATA_LINK_NAME}"
if not os.path.islink(link):
    os.symlink(data_path, link)
print(link, "->", data_path, flush=True)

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
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
except Exception as e:
    print(
        f"WARNING: no WANDB_API_KEY secret ({e!r}); logging offline to {OUT}/wandb",
        flush=True,
    )
    os.environ["WANDB_MODE"] = "offline"

# ------------------------------------------------------------------------------------------- train
run(sys.executable, "-u", "scripts/run_training.py", "--config", config_name, cwd=REPO)
