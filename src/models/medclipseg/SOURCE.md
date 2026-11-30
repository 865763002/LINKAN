# MedCLIPSeg 源码与适配说明

来源为用户提供的 `D:/pycharm-codes/GitHub/MedCLIPSeg`，上游仓库：
[HealthX-Lab/MedCLIPSeg](https://github.com/HealthX-Lab/MedCLIPSeg)。
采用其中 `trainers/medclipseg_unimedclip.py` 的 **UniMedCLIP** 版本。
Apache-2.0 许可证随目录保留；`scale_block.py` 中的 MIT 声明也保留。
逐文件原始 SHA-256 记录在 `source_manifest.json`，运行时不依赖原始源码目录。

## 保留的原方法

- UniMedCLIP ViT-B/16 和 BiomedBERT：各 12 层、隐藏宽度 768、投影维度 512。
- 在原始层索引 1–10 放置 PVL 概率跨模态适配器，宽度 256，beta=2.35，gate_init=0。
- 原始文本条件掩码头和两个上采样块；冻结双编码器，仅更新适配器、掩码头、上采样块。
- 训练保留原始 soft contrastive loss，温度 0.2，默认权重 0.1。
- 推理保留概率采样；默认 30 次采样，先 sigmoid 再平均。

`layers.py`、`scale_block.py` 与上游逐字节一致；`network.py` 保留完整
`CustomCLIP` 类，仅将写死的文本编码器路径改为配置路径。
`vendor/model.py` 将 HF 文本模型的独立预训练下载关闭：先从本地配置构造，
随后从完整的官方 UniMedCLIP 检查点 **strict=True** 加载全部编码器参数。
构造前还校验官方权重 SHA-256；缺失或错误时直接报错。
旧版 transformers 保存的 `embeddings.position_ids` 在新版是非持久化缓冲区；
仅在其值与新版自动构造的缓冲区完全相同时移除此项，所有学习参数仍严格加载。
`tokenizer.py` 仅保留原 HFTokenizer 实际使用的 whitespace 清理和 HF 分词路径，
不引入未使用的 CLIP BPE/ftfy 依赖。

## 与原论文训练协议的差异

这是 LINKAN 统一协议下的对比适配，不能直接称为原论文结果复现。
数据划分、数据增强、优化器、学习率、轮数、分割 BCE/Dice 权重、指标和输出目录
均沿用本项目。总训练损失为项目分割损失加 `0.1 × soft contrastive loss`；
对比项单独记录为 `loss_model_aux` 和 `active_weight_model_aux`。

上游使用逐图像文本表，本项目没有这些标注，因此使用固定的任务级文本，
同一数据集内所有图像相同，不读取掩码类别或测试信息生成提示：

| 配置 | 固定文本 |
| --- | --- |
| busi | An ultrasound image of a breast tumor. |
| glas | A histopathology image of colorectal glands. |
| cvc | A colonoscopy image of a colorectal polyp. |
| brisc | A brain MRI image of a brain tumor. |
| isic | A dermoscopy image of a skin lesion. |

自定义任务通过 YAML 的 `model.medclipseg.prompt` 指定文本。
固定提示改变了逐图像文本监督，尤其影响对比目标；论文中应明确披露。
batch=1 时批内对比项无效，正式训练建议 batch≥2。

数据加载保持本项目尺寸，适配器内部双线性缩放到 224×224，沿用上游实际
DataLoader 的 ImageNet RGB 标准化（不是未使用的 open_clip transform）。
训练输出 logits 缩放回项目尺寸；测试先平均采样概率，再缩放回项目尺寸并转回 logits，
因此仍使用共享的 sigmoid、阈值和指标代码。上游验证使用一次采样；此处验证和测试
统一使用配置中的 `eval_samples=30`。检查脚本可显式降低采样数，不能将该设置冒充正式协议。

`run_config.json` 的模型结构记录包含提示文本、预训练哈希、内部尺寸、融合层、
对比损失权重和 MC 次数。独立测试在耗时分析后按保存的训练种子重置 torch RNG；
相同设备、依赖、批大小和样本顺序下复测可重复，改变批大小会改变 MC 随机序列。
预训练方法与从头训练的方法需要在对比表中注明预训练设置。

## 官方资产

- [UniMedCLIP 官方权重](https://huggingface.co/TahaKoleilat/MedCLIPSeg/blob/main/checkpoints/unimed_clip_vit_b16.pt)：2,351,297,307 字节。
- SHA-256：`bfdce18ca2473c56717d114f838d9fbd1601f3a4ca398d0e40d92f662a2f2842`。
- [BiomedBERT 分词器与配置](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract)。

准备脚本只下载该权重和小型分词资产，无须再次下载独立 BERT 权重。
首次准备需要网络；准备完成后的训练、测试仅使用本地资产。
实际验证范围见 `VALIDATION.md`，完整命令见 `README.md`。
