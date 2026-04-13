# LP-PDBBind + DDMuffin Repro (Affinity pretrain + ΔΔG)

本项目用于复现 LP-PDBBind affinity 预训练/基线，并在 DDMuffin mutation datasets 上训练 ΔΔG 模型，同时提供 K-seed 结构采样、Boltz-2 teacher ranking 蒸馏、PoseBusters 物理有效性过滤/软约束的可开关实现。

## 目录
- [环境与依赖](#环境与依赖)
- [Environment sanity check](#environment-sanity-check)
- [从零到跑通](#从零到跑通)
- [5 分钟 Smoke Test](#5-分钟-smoke-test)
- [A100 4卡运行](#a100-4卡运行)
- [断点续跑](#断点续跑)
- [创新开关](#创新开关)
- [消融与一键表格](#消融与一键表格)
- [数据诊断](#数据诊断)
- [项目结构](#项目结构)
- [复现与记录](#复现与记录)

## 环境与依赖
建议 Python 3.10 + PyTorch CUDA。为保证“所有内容都在一个文件夹内”，推荐以下两种方式之一：

### 方式 A：Pixi（推荐，环境会落在项目内的 `.pixi/`）
```bash
pixi install
pixi shell
```

### 方式 B：Conda/Mamba（环境落在项目内的 `./.conda/`）
```bash
mamba env create -f environment.yml -p ./.conda
conda activate ./.conda
```

如需避免系统/用户 site-packages 干扰，可在运行脚本前加上：
```bash
export PYTHONNOUSERSITE=1
```

外部资源（必须，建议统一放在 `third_party/`，确保项目内容都在本目录内）：

```bash
# LP-PDBBind (参考数据说明/原始结构)
git clone https://github.com/THGLab/LP-PDBBind third_party/LP-PDBBind

# Protenix (K-seed 结构采样)
# 官方建议 pip 安装，或克隆源码
pip install protenix
# 或：git clone https://github.com/bytedance/Protenix third_party/Protenix

# Boltz (teacher ranking)
pip install "boltz[cuda]" -U
# 或：git clone https://github.com/jwohlwend/boltz third_party/boltz && pip install -e .[cuda]

# PoseBusters
pip install posebusters
```

## Environment sanity check
```bash
python -V
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
nvidia-smi
```
如果 `torch.cuda.device_count()` 不是 4，请先排查驱动/容器配置。

## 从零到跑通
### 1) 下载 DDMuffin CSV
```bash
python scripts/download_ddmuffin.py \
  --url https://biosig.lab.uq.edu.au/ddmuffin/datasets \
  --out_dir data/raw
```

> 说明：当前 DDMuffin 页面上的 TKI-ABL1 链接可能 404。可用 MdrDB 子集近似替代：
```bash
python scripts/make_tki_from_mdrdb.py
```
会生成 `data/raw/TKI-ABL1_from_MdrDB.csv`，之后把它加到 `--datasets` 即可。

### 2) 生成 ΔΔG splits（避免 train=val）
```bash
python scripts/make_ddg_splits.py \
  --csv_dir data/raw \
  --datasets "Platinum,MdrDB,TKI-ABL1_from_MdrDB" \
  --out_dir data/splits
```

### 3) 生成缓存 (graph/features)
```bash
python scripts/prepare_cache.py \
  --csv_dir data/raw \
  --out_dir data/cache \
  --task all \
  --num_workers 8
```

### 4) 训练 affinity (LP-PDBBind train/val/test)
```bash
bash scripts/run_affinity_pretrain.sh
```

### 5) 训练 ΔΔG (Platinum/MdrDB/TKI-ABL1)
```bash
bash scripts/run_ddg_train.sh
```

## 5 分钟 Smoke Test
目标：5 分钟内完成 "下载csv + limit=50 的 cache + 1 epoch ddg baseline"。

```bash
python scripts/download_ddmuffin.py --url https://biosig.lab.uq.edu.au/ddmuffin/datasets --out_dir data/raw
python scripts/make_ddg_splits.py --csv_dir data/raw --datasets "Platinum" --out_dir data/splits
python scripts/prepare_cache.py --csv_dir data/raw --dataset Platinum --limit 50 --out_dir data/cache
accelerate launch --num_processes 1 src/train/train_ddg.py \
  --datasets "Platinum" \
  --splits_dir data/splits \
  --cache_dir data/cache \
  --output_dir results/ddg_smoke \
  --epochs 1 --batch_size 2
```

也可以使用一键自检脚本（会先 `py_compile`，再做少量数据运行）：
```bash
bash scripts/smoke_test.sh
```

## A100 4卡运行
脚本默认使用 `accelerate` 进行 DDP。

```bash
accelerate config  # 首次运行时配置
bash scripts/run_affinity_pretrain.sh
bash scripts/run_ddg_train.sh
```

你可以在脚本里设置 `NUM_GPUS=4`，也可以显式指定：

```bash
accelerate launch --multi_gpu --num_processes 4 src/train/train_affinity.py ...
```

## 断点续跑
- 训练脚本支持 `--resume`，自动加载 `last.pt`。
- 如果 `results/<exp>/metrics.json` 存在，`scripts/run_*.sh` 会自动跳过。
- 数据缓存脚本会跳过已存在的 cache 条目（`--overwrite` 可重建）。

## 创新开关
### K-seed 结构采样（Protenix/Boltz）
1) 先生成 K-seed cache：
```bash
python scripts/build_kseed_cache.py \
  --csv_dir data/raw --dataset Platinum \
  --backend protenix --k 4 --input_json_dir data/inputs
```

2) 训练时启用：
```bash
--use_kseed_cache --kseed 4 --kseed_agg mean --kseed_cache_dir data/cache_kseed
```

### Boltz Teacher Ranking 蒸馏
1) 生成 teacher：
```bash
python scripts/gen_teacher_boltz.py \
  --csv_dir data/raw --dataset Platinum \
  --wt_input_dir data/inputs/wt --mut_input_dir data/inputs/mut
```

2) 训练时启用：
```bash
--use_teacher --teacher_path data/teacher --teacher_loss ranking --teacher_weight 0.2
```

### PoseBusters 过滤/软约束
```bash
--posebusters_mode hard
--posebusters_mode soft --posebusters_weight 0.1
```

## 消融与一键表格
```bash
bash scripts/run_ablation.sh
```

完成后输出：
```
results/ablation.csv
```

## 队列日志与状态
查看队列与单实验日志：
```bash
tail -f results/ablation_queue.log
tail -f results/full_queue.log
tail -f results/<exp_name>/train.log
```
GPU 监控：
```bash
nvidia-smi
```

## Run full ablations
全量消融（按分组，支持断点续跑与汇总表格）：
```bash
bash scripts/run_ablation_full.sh --groups all
```

仅跑主表（8-way）或最终稳定性：
```bash
bash scripts/run_ablation_full.sh --groups core --epochs_short 10 --seeds_short 0
bash scripts/run_ablation_full.sh --groups final --epochs_long 40 --seeds_long 0,1,2,3,4
```

论文主表（`paper_main`，固定输出 Platinum/MdrDB/TKI 三个测试集）：
```bash
bash scripts/run_ablation_full.sh --groups paper_main \
  --epochs_paper_short 20 --seeds_paper_short 0,1,2 \
  --epochs_long 40 --seeds_long 0,1,2,3,4
```
流程：
- 短跑 6 组（mix 训练，不启用 zscore/kseed）
- 按 `macro_pm_spearman = 0.5*Platinum + 0.5*MdrDB` 选 Top2
- 长跑 `Top2 + base_mix`
- 生成 `results/paper_main_top2.json` 与 `results/paper_main_summary.csv`

其他分组：
- `mdr_fix`：dataset token / per-dataset z-score / reweight（Platinum:MdrDB=1:2）
- `pb_diag`：短跑 5 epoch（`--epochs_pb`）并输出 PB 启用/通过率
- `true_sampling`：test-time Protenix 真实采样复跑（不重训）

队列版一键生成（含缓存、teacher、消融）：
```bash
bash scripts/run_full_queue.sh
```
可选切换真实采样/teacher（更慢）：
```bash
KSEED_BACKEND=protenix TEACHER_BACKEND=boltz bash scripts/run_full_queue.sh
```
完成后会生成：
- `results/ablation_full.csv`
- `results/ablation_summary.csv`
- `results/top_configs.json`

### TopK 真采样复跑（test-only）
使用 Top1 + Base 的 checkpoint 做真实 K-seed（Protenix/Boltz）评测：
```bash
TRUE_KSEED_BACKEND=protenix TRUE_KSEED_CACHE_DIR=data/cache_kseed_true \
  bash scripts/rerun_topk_true_sampling.sh
```
输出：
```
results/ablation_true_sampling.csv
```

也可使用单 checkpoint 版本（默认 base）：
```bash
bash scripts/rerun_true_sampling.sh
```

## 数据诊断
输出数据集规模、标签分布与 PoseBusters 通过率：
```bash
python scripts/diagnose_data.py
```
可选重算 PB（仅 test 集，可能较慢）：
```bash
python scripts/diagnose_data.py --recompute_pb --pb_limit 200
```

## 项目结构
```
.
├── README.md
├── environment.yml
├── scripts/
│   ├── download_ddmuffin.py
│   ├── prepare_cache.py
│   ├── make_ddg_splits.py
│   ├── build_kseed_cache.py
│   ├── gen_teacher_boltz.py
│   ├── ablation_summary.py
│   ├── run_affinity_pretrain.sh
│   ├── run_ddg_train.sh
│   ├── run_ablation.sh
│   ├── run_ablation_full.sh
│   ├── diagnose_data.py
│   ├── rerun_true_sampling.sh
│   └── smoke_test.sh
├── src/
│   ├── data/
│   │   ├── ddmuffin_csv.py
│   │   └── graph_builder.py
│   ├── models/
│   │   ├── encoder_interface_gnn.py
│   │   ├── ddg_head.py
│   │   └── distillation.py
│   ├── tools/
│   │   ├── protenix_runner.py
│   │   ├── boltz_runner.py
│   │   └── posebusters_filter.py
│   ├── train/
│   │   ├── train_affinity.py
│   │   └── train_ddg.py
│   └── eval/
│       ├── metrics.py
│       └── report.py
├── data/
│   ├── raw/
│   ├── cache/
│   ├── cache_kseed/
│   ├── teacher/
│   └── splits/
└── results/
```

## 复现与记录
- 每次训练会保存 `config.yaml`、`metrics.json`、`last.pt`、`best.pt`。
- 记录 `git commit`、命令行参数、依赖版本、全局 seed。

## 数据说明
DDMuffin 数据页面提供 LP-PDBBind train/val/test 以及 Platinum/MdrDB/TKI-ABL1 等 CSV 下载链接。

```
LP-PDBBind - Train
LP-PDBBind - Validation
LP-PDBBind - Test
Platinum
MdrDB (including Platinum)
TKI-ABL1
```

> CSV 的列名可能会变化，本项目在 `ddmuffin_csv.py` 中自动推断字段并给出明确报错。
