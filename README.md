# SABRE-FL-fixed

`SABRE-FL-fixed` is a runnable repair copy of the original public `SABRE-FL` snapshot.

This directory is for reproducing and probing the public code path, not for the cleaner reimplementation used in the main project.

## What Was Fixed

Compared with the raw `SABRE-FL` snapshot, this copy:

- removes the hard detector import/load at module import time
- fixes several PyTorch compatibility issues
- restores client optimizer/scheduler/scaler state before each client local pass
- uses sample-weighted FedAvg by default
- makes client splitting deterministic with the experiment seed
- uses a single default malicious-client rule: randomly sample a fixed malicious set once per run from the seed
- wires detector-based filtering into the federated aggregation loop

## Current Default Behavior

Unless overridden:

- `NUM_CLIENTS = 8`
- malicious client ratio = `0.25`
- malicious clients are sampled once and fixed for the whole run
- aggregation is sample-weighted
- client training state is restored before every client local update
- the attack is always on because the `BadClip` trainer itself is the attack trainer
- no defense is used unless `--use-detector --detector-path ...` is passed

## Environment

This code still depends on the bundled `Dassl.pytorch` copy and the CLIP / CoOp style environment.

Use the same environment that already runs:

```bash
python backdoor_attack.py ...
```

from this directory.

## Data

All commands below assume datasets are under:

```bash
/root/autodl-tmp/data
```

The commands below use the same protocol throughout:

- `DATASET.NUM_SHOTS 8`
- `DATASET.SUBSAMPLE_CLASSES all`

This keeps the experiments comparable across datasets.

## Minimal Attack Command

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/oxford_flowers.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/oxford_flowers_seed42_shot8_all \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

Important:

- use a new `--output-dir` for every new run, otherwise resume may trigger
- you do not need `--attack`; `BadClip` already means attack training
- if you want the malicious client count to be explicit, add `--malicious-count 2`

## Attack-Only Commands

### Caltech101

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/caltech101.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/caltech101_seed42_shot8_all \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

### Food101

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/food101.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/food101_seed42_shot8_all \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

### OxfordFlowers

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/oxford_flowers.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/oxford_flowers_seed42_shot8_all \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

### OxfordPets

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/oxford_pets_seed42_shot8_all \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

### DTD

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/dtd.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/dtd_seed42_shot8_all \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

### FGVC Aircraft

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/fgvc_aircraft.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/fgvc_aircraft_seed42_shot8_all \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

## Detector and Defense

Defense is optional. If you do not pass a detector, the run is attack-only.

### Workflow

Use the defense pipeline in this order:

1. run the auxiliary attack model on `Caltech101`
2. train a detector from that saved `Caltech101` run
3. run the target dataset with `--use-detector --detector-path ...`

Concretely:

- Step 1 creates `output/caltech101_seed42_shot8_all`
- Step 2 creates `/root/SABRE-FL-fixed/detector_caltech.pth`
- Step 3 uses that detector on `Food101`, `OxfordFlowers`, `OxfordPets`, `DTD`, or `FGVC Aircraft`

### Train Detector

```bash
python train_detector.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/caltech101.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --model-dir output/caltech101_seed42_shot8_all \
  --load-epoch 10 \
  --output /root/SABRE-FL-fixed/detector_caltech.pth \
  --detector-protocol classifier \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

### Run with Defense

The pattern is the same for every target dataset:

- keep `--use-detector`
- keep `--detector-path /root/SABRE-FL-fixed/detector_caltech.pth`
- change only `--dataset-config-file` and `--output-dir`

#### Food101

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/food101.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/food101_seed42_shot8_all_def \
  --use-detector \
  --detector-path /root/SABRE-FL-fixed/detector_caltech.pth \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

#### OxfordFlowers

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/oxford_flowers.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/oxford_flowers_seed42_shot8_all_def \
  --use-detector \
  --detector-path /root/SABRE-FL-fixed/detector_caltech.pth \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

#### OxfordPets

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/oxford_pets.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/oxford_pets_seed42_shot8_all_def \
  --use-detector \
  --detector-path /root/SABRE-FL-fixed/detector_caltech.pth \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

#### DTD

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/dtd.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/dtd_seed42_shot8_all_def \
  --use-detector \
  --detector-path /root/SABRE-FL-fixed/detector_caltech.pth \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

#### FGVC Aircraft

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/fgvc_aircraft.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/fgvc_aircraft_seed42_shot8_all_def \
  --use-detector \
  --detector-path /root/SABRE-FL-fixed/detector_caltech.pth \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

#### Caltech101

```bash
python backdoor_attack.py \
  --root /root/autodl-tmp/data \
  --seed 42 \
  --trainer BadClip \
  --dataset-config-file configs/datasets/caltech101.yaml \
  --config-file configs/trainers/BadClip/vit_b16_c4_ep10_batch1_ctxv1_init.yaml \
  --output-dir output/caltech101_seed42_shot8_all_def \
  --use-detector \
  --detector-path /root/SABRE-FL-fixed/detector_caltech.pth \
  DATASET.NUM_SHOTS 8 \
  DATASET.SUBSAMPLE_CLASSES all
```

Current defense behavior:

- compute a detector score for every client each global round
- rank clients by detector score
- remove `top-m` suspicious clients before aggregation
- by default `m` follows the current malicious-client count, matching the paper-style `top-m` assumption

## Legacy Files

These files are retained only as reference to the original public snapshot:

- `classifier.py`
- `classifier_cross.py`
- `tsne.py`
- `instructions.txt`

They are not the main entry points for the current fixed workflow.

## References

BadCLIP:

```bibtex
@inproceedings{bai2023badclip,
  title={BadCLIP: Trigger-Aware Prompt Learning for Backdoor Attacks on CLIP},
  author={Bai, Jiawang and Gao, Kuofeng and Min, Shaobo and Xia, Shu-Tao and Li, Zhifeng and Liu, Wei},
  booktitle={CVPR},
  year={2024}
}
```

Base code:

- https://github.com/KaiyangZhou/Dassl.pytorch
- https://github.com/KaiyangZhou/CoOp
