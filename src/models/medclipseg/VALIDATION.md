# MedCLIPSeg 本地验证记录

日期：2026-11-14。环境：Windows、RTX 4060 Laptop 8 GB、PyTorch 2.4.1+cu124。
可选依赖使用隔离目录验证：transformers 4.56.0、huggingface-hub 0.35.3、tokenizers 0.22.1，
没有修改原有全局 PyTorch。用户运行时按 `README.md` 安装可选依赖。
模型检查开启 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，只使用本地预训练资产。

已通过：

- 官方 2.35 GB 检查点完整 SHA-256 校验，全部学习参数严格加载。
- 源文件哈希核对；`CustomCLIP` 类 AST 与原始类相同，仅替换文本模型路径。
- 4 项接口单测：对比损失参与梯度、MC 概率平均、缺失资产报错、五任务提示与目录解耦。
- 五数据集配对文件名及各划分首张真实样本读取/预处理检查。不是逐图像完整数据审计。
- 完整模型、两张真实 CVC 训练图像：前向、联合损失、反向、优化器更新、冻结编码器无梯度、
  可训练参数梯度有限且存在非零梯度、两次 MC 推理及 256×256 输出检查。
- 回归检查：原有 nnUNet 合成输入单步优化通过。
- 独立 train/test CLI 帮助，以及五数据集×两个种子的 10 项批量训练 dry-run。
- 共享训练/测试完整链路：2 张训练图像单步更新、2 张验证图像，生成 best/last 权重、
  训练日志和曲线；`test.py` 严格重载 best 权重，在另外 2 张图像上生成报告、逐图像 CSV 和 2 张预测图。
  日志中的 `loss_model_aux` 与 `active_weight_model_aux=0.1` 已核验。

该链路的检查报告为
`outputs/medclipseg_validation/20261114_153052/validation_report.json`，
全部图像选自本地 CVC 训练数据，仅用于临时工程检查，原有数据及划分未修改。
单步模型没有训练收敛，其 Dice/IoU 不代表方法性能。

完整模型共 214,580,757 个参数，可训练参数 18,677,268。
检查命令：

```bash
python -m unittest discover -s tests -p test_medclipseg_contract.py -v
python scripts/check_medclipseg.py --config cvc --device cuda:0
```

以上是工程可运行性验证，不是正式训练性能，不用于论文结果表。
真实图像单步检查为节省本地时间显式使用 2 次 MC；生产配置默认仍为 30 次。
其他四个数据集尚未完成完整模型训练或正式测试。
