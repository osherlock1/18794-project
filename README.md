
## Instructions

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

You might need to run
```
pip install -e .
```


### Legacy Google ISLR baseline

#### Download the competition dataset
make sure to set up your kaggle key

```
python scripts/download_data.py
unzip data/asl-signs.zip
```

#### Prepare fixed-length sequences
```
python scripts/process_data.py --n-frames 128 --output sequences_noface_128.npy
```

This creates two files in `data/asl-signs/cleaned`.
```
sequences_noface_128.npy
labels.npy
```
#### Train the baseline
The runner logs metrics and hyperparameters to W&B.

```
python -m scripts.run_training --config baseline.yaml
```

## PopSign ablations

Use [PopSign ASL Landmarks 47 Signers](https://www.kaggle.com/datasets/tait3r/popsign-asl-landmarks)
with its own `landmarks.npy`, `meta.csv`, and `selected_landmarks.json` in the same directory.
The dataset defines separate train, validation, and test signers. After the runner's
minimum-hand-frame filter, the splits contain 110,415 / 29,592 / 33,429 clips
and 31 / 8 / 8 signers. Each contains all 250 classes.

Run each variant with the same config:

```sh
for variant in baseline max_pool attention_pool no_motion no_alignment; do
    WANDB_MODE=offline python -m scripts.run_training --config popsign.yaml \
        --data-dir /path/to/popsign-asl-landmarks --ablation "$variant"
done
```

| Variant | Temporal readout | Motion input | Coordinates |
| --- | --- | --- | --- |
| `baseline` | Mean | Velocity | Shoulder aligned |
| `max_pool` | Max | Velocity | Shoulder aligned |
| `attention_pool` | Learned frame weights | Velocity | Shoulder aligned |
| `no_motion` | Mean | Zeroed velocity channels | Shoulder aligned |
| `no_alignment` | Mean | Velocity | Raw |

Each variant uses the CNNTransformer on `main`, the same landmark groups and 64
resampled frames. Pooling operates on the 32 time steps after the CNN. Learned
pooling adds 192 parameters. Velocity is calculated per stored frame from the
sampled coordinates. Repeated indices and unavailable differences contribute
zero. Alignment centers each clip on its mean shoulder midpoint and scales by
mean shoulder width. Clips without a usable shoulder pair keep their original
coordinates. `no_motion` keeps the same input width as the other variants.

Compare best validation accuracy in percentage points against `--ablation baseline`.
Ablation runs skip test evaluation by default. Use `--evaluate-test` for the
selected setup once the comparison is complete. Checkpoints go to `weights/`
and include the variant and resolved config. For online logging, use
`WANDB_ENTITY=osherlock-carnegie-mellon-university` and authenticate with W&B.

On Kaggle, the script launcher in `kaggle_launch/` attaches the 47-signer
dataset. Set `ASL_ABLATION` (or change the default in the launcher) to choose
the variant. Set `ASL_REPO_BRANCH` to the GitHub branch containing this code.
Enable GPU and Internet. Attach `WANDB_API_KEY` for online logging or use the
offline fallback. The launcher saves outputs under `/kaggle/working`.

### Which training path is which?

| Path | Intended input and model |
| --- | --- |
| `scripts/run_training.py -c popsign.yaml` | Current packaged PopSign path on `main`. Uses the dataset's splits and the fixed-length CNNTransformer. Without `--ablation`, the historical run uses raw positions and mean pooling. |
| `origin/omalley/update-baseline` | Adds separate part and cross attention models and configs to the packaged runner. |
| `notebooks/final-model.ipynb` | Separate PopSign experiment with causal part attention, RoPE, and EMA. It shares the Kaggle dataset but has its own feature builder and training loop. |
| `notebooks/asl-transformer.ipynb`, `notebooks/asl-cross.ipynb`, `notebooks/asl-cnn-transformer.ipynb` | Older Google ISLR experiments. The files in `islr_preprocessed` are in the older 140-landmark format. |
| `configs/baseline.yaml`, `scripts/process_data.py`, `notebooks/training.ipynb`, `notebooks/new_transformer.ipynb` | Fixed-length Google ISLR baseline or related prototypes. The packaged baseline expects sequences and labels generated from the competition parquet files. |
| `notebooks/colab_launch.ipynb` | Older launcher configured for the retired `omalley/update-training-pipeline` branch. |
| `scripts/data_augmentation.py` and `scripts/data_aug.ipynb` | Separate augmentation experiments. The PopSign YAML runner currently does not call them. |
