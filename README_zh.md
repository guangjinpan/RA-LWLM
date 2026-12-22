# RA-LWLM

[English](README.md) | [中文](README_zh.md)

论文 **RA-LWLM: Retrieval-Augmented In-Context Localization with Wireless Foundation Models** 的代码。

## 方法

1. 冻结的无线基础模型把 CSI 编码成特征。
2. 从该场景带标签的参考库中检索最相似的 top-K 个样本。
3. 五个上下文专家（k = 3、6、9、12、15）分别根据检索到的样本预测位置。
4. selector 用 softmax 权重混合五个预测结果。

新场景需要带标签的参考库，但不需要更新模型参数。

本仓库只包含最终方法，不含对比基线和消融变体。

## 目录结构

```
paths.py     数据、权重和结果的路径
data_gen/    场景与信道生成（Sionna）、预训练索引、LOS/NLOS 统计
fm/          基础模型与自监督（DTI）预训练
ra_lwlm/     RA-LWLM 模型、训练、评测、复杂度测试
pretrain_dti_latest.ckpt    预训练好的编码器
```

## 环境

```bash
pip install -r requirements.txt     # 请先安装与 CUDA 版本匹配的 torch
pip install sionna matplotlib       # 仅生成数据时需要
```

训练需要 CUDA GPU。以下命令都在仓库根目录执行：

```bash
export RALWLM_DATA_ROOT=$PWD/data
export RALWLM_PRETRAIN_CKPT=$PWD/pretrain_dti_latest.ckpt
```

## 使用

**1. 生成数据**

```bash
python data_gen/gen_dataset.py --scene_start 0 --scene_end 20                    # 训练场景
python data_gen/gen_dataset.py --scene_start 100 --scene_end 110 --fixed_cfg 1   # 测试场景
```

`--fixed_cfg 1` 固定基站高度（18 m）和方位角（45°），带宽和天线数仍随机采样。

| UE 编号 | 用途 |
|---|---|
| 0 – 3999 | 参考库（`--n_train 4000`） |
| 8000 – 8999 | 验证 |
| 9000 – 9999 | 测试 |

**2. 预训练编码器（可选）**

使用仓库自带的权重时可跳过这一步，该权重的元数据记录的 epoch 序号为 119。

```bash
python data_gen/gen_pretrain_index.py
D=$RALWLM_DATA_ROOT/RAG_dataset
python fm/pretrain_dti.py --epochs 200 --patch_t 4 --patch_f 4 \
    --configs "8,128,$D,$D/RAG_index/n8" "16,128,$D,$D/RAG_index/n16" "32,128,$D,$D/RAG_index/n32"
export RALWLM_PRETRAIN_CKPT=$RALWLM_DATA_ROOT/checkpoints/pretrain_rag/pretrain_dti_d256_dp4_h4_pt4_pf4_latest.ckpt
```

只保留数据中实际存在的天线分组。预训练不使用位置标签。默认情况下，每个场景最后 15% 的 UE 构成其无标签验证集，其中包含场景 0–19 的测试 UE。

**3. 训练 RA-LWLM**

```bash
python ra_lwlm/train_ra_lwlm.py --n_train 4000 --pretrain_epochs 100 --joint_epochs 50 \
    --freeze_icl --lb_lambda 0 --dropout 0.1
```

先训练五个专家，再冻结专家、训练 selector。

**4. 评测**

```bash
CKPT=$RALWLM_DATA_ROOT/checkpoints/ra_lwlm_kmoe_000_020/kmoe_n4000_K20_lb000_frz_seed42_best.ckpt
python ra_lwlm/eval_ra_lwlm.py --ra_ckpt $CKPT --n_train 4000
python ra_lwlm/bench_complexity.py --ra_ckpt $CKPT      # 可选：模型大小与延迟
```

结果保存在 `results/`，包括均值、中位数和 90% 分位误差，以及 CDF 文件。结果分为训练场景（SS）和测试场景（US），各自再按 LOS 和 NLOS 拆分。

全部参数可用 `--help` 查看。

## 引用

如果本工作对你有帮助，欢迎引用：

```bibtex
@article{Pan2026RALWLM,
  author={Pan, Guangjin and Chen, Hui and Cheng, Hei Victor and Wymeersch, Henk},
  journal={IEEE J. Sel. Topics Signal Process.},
  title={RA-LWLM: Retrieval-Augmented In-Context Localization with Wireless Foundation Models},
  year={2026},
  volume={},
  number={},
  pages={1-16},
}

@article{pan2025large,
  title={Large Wireless Localization Model (LWLM): A Foundation Model for Positioning in 6G Networks},
  author={Pan, Guangjin and Huang, Kaixuan and Chen, Hui and Zhang, Shunqing and H{\"a}ger, Christian and Wymeersch, Henk},
  journal={IEEE Trans. Wireless Commun.},
  year={2026},
  volume={25},
  number={},
  pages={21449-21464},
}
```

其他相关论文：

```bibtex
@article{Ren2026GAPLWLM,
  author={Ren, Zichen and Pan, Guangjin and Huang, Kaixuan and Chen, Xiaojing and Zhang, Shunqing and Xing, Zheng and Wymeersch, Henk},
  journal={IEEE Wireless Commun. Lett.},
  title={GAP-LWLM: Geometry-Aware Prompt Tuning for Cross-Scene Localization with a Wireless Foundation Model},
  year={2026},
  volume={},
  number={},
  pages={1-1},
}

@article{pan2025ai,
  title={AI-driven wireless positioning: Fundamentals, standards, state-of-the-art, and challenges},
  author={Pan, Guangjin and Gao, Yuan and Gao, Yilin and Yu, Wenjun and Zhong, Zhiyong and Yang, Xiaoyu and Guo, Xinyu and Xu, Shugong},
  journal={IEEE Communications Surveys \& Tutorials},
  year={2025},
  publisher={IEEE}
}

@article{huang2026retrieval,
  title={A Retrieval-Assisted Framework for Wireless Localization},
  author={Huang, Haoyu and Pan, Guangjin and Huang, Kaixuan and Zhang, Shunqing and Zhang, Yuhao and Keskin, Musa Furkan and Xing, Zheng and Wymeersch, Henk},
  journal={arXiv preprint arXiv:2603.06158},
  year={2026}
}
```
