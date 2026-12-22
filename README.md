# RA-LWLM

[English](README.md) | [中文](README_zh.md)

Code for **RA-LWLM: Retrieval-Augmented In-Context Localization with Wireless Foundation Models**.

## Method

1. A frozen wireless foundation model encodes the CSI into features.
2. The top-K most similar samples are retrieved from the scene's labelled reference database.
3. Five in-context experts (k = 3, 6, 9, 12, 15) each predict a position from the retrieved samples.
4. A selector mixes the five predictions with softmax weights.

A new scene needs a labelled reference database, but no parameter update.

This repository contains the final method only. Baselines and ablation variants are not included.

## Structure

```
paths.py     data, checkpoint and result paths
data_gen/    scene and channel generation (Sionna), pretraining index, LOS/NLOS statistics
fm/          foundation model and self-supervised (DTI) pretraining
ra_lwlm/     RA-LWLM model, training, evaluation, complexity benchmark
pretrain_dti_latest.ckpt    pretrained encoder
```

## Setup

```bash
pip install -r requirements.txt     # install the torch build matching your CUDA first
pip install sionna matplotlib       # only for data generation
```

Training requires a CUDA GPU. Run all commands below from the repository root:

```bash
export RALWLM_DATA_ROOT=$PWD/data
export RALWLM_PRETRAIN_CKPT=$PWD/pretrain_dti_latest.ckpt
```

## Usage

**1. Generate data**

```bash
python data_gen/gen_dataset.py --scene_start 0 --scene_end 20                    # training scenes
python data_gen/gen_dataset.py --scene_start 100 --scene_end 110 --fixed_cfg 1   # test scenes
```

`--fixed_cfg 1` fixes the BS height (18 m) and azimuth (45°); bandwidth and antenna count are still sampled at random.

| UE index | Use |
|---|---|
| 0 – 3999 | reference database (`--n_train 4000`) |
| 8000 – 8999 | validation |
| 9000 – 9999 | test |

**2. Pretrain the encoder (optional)**

Skip this step to use the provided checkpoint, whose metadata records epoch index 119.

```bash
python data_gen/gen_pretrain_index.py
D=$RALWLM_DATA_ROOT/RAG_dataset
python fm/pretrain_dti.py --epochs 200 --patch_t 4 --patch_f 4 \
    --configs "8,128,$D,$D/RAG_index/n8" "16,128,$D,$D/RAG_index/n16" "32,128,$D,$D/RAG_index/n32"
export RALWLM_PRETRAIN_CKPT=$RALWLM_DATA_ROOT/checkpoints/pretrain_rag/pretrain_dti_d256_dp4_h4_pt4_pf4_latest.ckpt
```

Keep only the antenna groups that exist in your data. Pretraining uses no position labels. By default, the last 15% of UEs in each scene, which include the test UEs of scenes 0–19, form its unlabelled validation set.

**3. Train RA-LWLM**

```bash
python ra_lwlm/train_ra_lwlm.py --n_train 4000 --pretrain_epochs 100 --joint_epochs 50 \
    --freeze_icl --lb_lambda 0 --dropout 0.1
```

This trains the five experts, then freezes them and trains the selector.

**4. Evaluate**

```bash
CKPT=$RALWLM_DATA_ROOT/checkpoints/ra_lwlm_kmoe_000_020/kmoe_n4000_K20_lb000_frz_seed42_best.ckpt
python ra_lwlm/eval_ra_lwlm.py --ra_ckpt $CKPT --n_train 4000
python ra_lwlm/bench_complexity.py --ra_ckpt $CKPT      # optional: size and latency
```

Results are written to `results/`: mean, median and 90th-percentile errors, plus CDF files. They are reported for training scenes (SS) and test scenes (US), each split into LOS and NLOS.

For all options, run a script with `--help`.
