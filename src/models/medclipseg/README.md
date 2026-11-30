# MedCLIPSeg 独立对比实验

所有命令在 LINKAN 根目录执行。适配包含全部必要网络源码，不需要原始 MedCLIPSeg
仓库、原项目的 Excel 文本表或其训练框架。仍共用 LINKAN 的数据、训练及评估基础设施。
源码来源和对比协议差异见 [SOURCE.md](SOURCE.md)。

## 依赖与预训练资产

在 LINKAN 环境中安装 `transformers`。该方法需要支持 mmap 的 PyTorch 2.1 或更新版本。
按官方资产说明下载 `unimed_clip_vit_b16.pt`，校验 SHA-256，并放入 `pretrained/medclipseg/`。
BiomedBERT 分词器与配置放在同一目录下的 `biomedbert/`，包括 `config.json` 和 `vocab.txt`。
资产来源和 SHA-256 见 [SOURCE.md 的官方资产](SOURCE.md#官方资产)。

也可在数据集 YAML 中覆盖 `model.medclipseg.assets_dir`，相对路径以 LINKAN 根目录为准。
缺少权重时会报错，不会换用随机或其他编码器。

## 检查与独立训练

```bash
# 共享运行检查（也可使用 --synthetic-only 明确跳过数据检查）
python -m src.models.medclipseg check --configs cvc --device cuda:0 --batch-size 2 --sample-only

# 独立训练并在训练结束后执行项目的 best/last 测试
python -m src.models.medclipseg train --config cvc --device cuda:0 --seed 42 --epochs 100 --batch-size 4 --run-name medclipseg_100e_seed42

# 显式测试自己训练的权重
python -m src.models.medclipseg test --config cvc --device cuda:0 --model outputs/medclipseg/cvc/medclipseg_100e_seed42/medclipseg_best.pth
```

等价入口为 `python main.py --mode train --config cvc --model-name medclipseg ...` 和
`python main.py --mode test --config cvc --model-name medclipseg ...`。
可选数据集为 `busi glas cvc brisc isic`；替换 `--config` 即可。
正式验证/测试默认 30 次采样，耗时高于单次前向。
显存不足时减小 batch；建议训练 batch≥2 以启用批内对比目标。
结果沿用 `outputs/medclipseg/<数据集>/<run-name>/`，含权重、运行配置、训练日志、
曲线、指标报告、逐图像 CSV 及预测掩码。

## 批量对比

```bash
# 先检查即将执行的十次训练
python scripts/run_experiments.py train --configs busi glas cvc brisc isic --models medclipseg --seeds 42 43 --epochs 100 --batch-size 4 --devices cuda:0 cuda:1 --experiment-name medclipseg_100e_2seeds_v1 --dry-run
```

核对后去掉 `--dry-run` 执行。恢复同批次时添加 `--resume` 并保留其余参数。
MedCLIPSeg 已加入 `--models all`，原有 `--models paper` 的 20 个方法清单保持原样；
运行该方法请显式使用 `--models medclipseg`。
