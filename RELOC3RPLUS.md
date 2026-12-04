# Reloc3r+

Reloc3r+ 在 Reloc3r 的相对位姿回归模型上增加视觉消歧分类头。原始 Encoder、
两个 Decoder 分支和 pose head 全部冻结，只训练一个在两个 Decoder 分支之间共享
的分类头。分类头和预处理参考 Doppelgangers++，实现位于
`reloc3r/reloc3r_plus.py`、`reloc3r/datasets/doppelgangers.py` 和
`train_plus.py`。

## 模型结构

Reloc3r-512 的实际配置是 patch size 16、Encoder 24 层/1024 维、Decoder 12
层/768 维。Reloc3r `_decoder` 返回 13 组特征：第 0 组是 Encoder 的 1024 维
输出，第 1 到第 12 组是 Decoder 各阶段的 768 维输出。Reloc3r 的两个 Decoder
分支调用同一组 `dec_blocks`，因此 Reloc3r+ 对两条分支只实例化一个
`SharedDoppelgangerHead`：

1. 取特征索引 `(0, 6, 9, 12)`，与 DG++ 的四个 hook 对齐。
2. 将 Encoder 特征用 `Linear(1024, 768)` 投影；其余三组已经是 768 维。
3. 沿 token 维拼接四级特征，输入 3 层 `TransformerEncoder`，每层 8 个头、
   feed-forward 2048、post-norm、ReLU、dropout 0.1。
4. 对 token 做 max pooling，`Linear(768, 2)` 输出二分类 logits。

分类时只对 AB 执行一次冻结主干前向。已经验证交换输入后的对应关系为
`AB.branch1 == BA.branch2`、`AB.branch2 == BA.branch1`，因此 BA 不再重复计算；
直接使用 AB 的两个真正独立 Decoder 分支投票。多数类别取该类别的最大正类概率，
平票取两票均值；推理默认阈值为 0.8。
`Reloc3rPlus.forward(view1, view2)` 保留原始的 `(pose1, pose2)` 接口，分类
使用 `classify` 或 `predict_matches`。

## 数据集

训练脚本直接读取 `D:\project\doppelgangers-plusplus\data`（也可通过参数更改），
不会复制或改写 DG++ 数据。数据目录需要包含：

```text
data/
  doppelgangers/images/train_set_noflip/
  doppelgangers/images/train_set_flip/
  doppelgangers/images/train_megadepth/
  doppelgangers/images/test_set/
  pairs_metadata/train_pairs_noflip.npy
  pairs_metadata/train_pairs_flip.npy
  pairs_metadata/train_pairs_megadepth.npy
  pairs_metadata/test_pairs.npy
  visymscenes/                         # 使用 visym 时需要
  pairs_metadata/train_pairs_visym.npy
  pairs_metadata/test_pairs_visym.npy
```

下载链接和 VisymScenes 分片恢复脚本以 DG++ 原项目 README 为准：

- [Doppelgangers 数据集说明](https://github.com/PUBGprofessor/doppelgangers-plusplus#doppelgangers-dataset)
- [train_set_noflip.tar.gz](https://doppelgangers.cs.cornell.edu/dataset/train_set_noflip.tar.gz)
- [train_set_flip.tar.gz](https://doppelgangers.cs.cornell.edu/dataset/train_set_flip.tar.gz)
- [train_megadepth.tar.gz](https://doppelgangers.cs.cornell.edu/dataset/train_megadepth.tar.gz)
- [test_set.tar.gz](https://doppelgangers.cs.cornell.edu/dataset/test_set.tar.gz)
- [pairs_metadata.tar.gz](https://doppelgangers.cs.cornell.edu/dataset/pairs_metadata.tar.gz)
- [VisymScenes 数据集](https://huggingface.co/datasets/doppelgangers25/VisymScenes)

`Doppelgangers` 会检查 pair 的两张图片是否存在，并显式打印跳过数量。这样可以
在只下载了 noflip/test 子集时做 smoke test；正式训练前应确认跳过数量为 0。
正式复现建议在训练命令中加入 `--strict-data`，任何缺失图片都会立即停止，避免
因为数据不完整而改变 DG++ 的 pair 数量。当前实现只返回 Reloc3rPlus 实际需要的
`img`、`true_shape`、`instance` 和 `dopp_label`；DG++ 原始 loader 还生成 dummy
depth、camera intrinsics、camera pose 和几何辅助字段，这些字段不参与 Reloc3rPlus
的分类 loss，因此省略不会改变分类图像张量或标签。
metadata 标签约定为 `0=doppelganger`、`1=true match`。GIF pair 与参考实现一样
跳过。

## 预训练权重

脚本接受 Hugging Face 模型 ID、Hugging Face snapshot 目录、`.pth` 或
`.safetensors`：

```powershell
conda activate dl
python train_plus.py --config configs/reloc3rplus.json `
  --pretrained "C:\path\to\reloc3r-512-snapshot"
```

默认模型 ID 是 `siyan824/reloc3r-512`。离线环境请先将 snapshot 下载到本地，再
用本地目录路径；加载会严格匹配 Reloc3r 的完整基础模型 state dict。

## 训练

参考 DG++ 的默认设置是 AdamW（`lr=1e-4`、`betas=(0.9,0.95)`、weight decay
0.05）、20 epoch warmup、cosine decay、Focal loss（`gamma=1`）、batch 4 和
accumulation 2。两个对称 Decoder 分支的分类 loss 按 DG++ 的 `loss1 + loss2`
相加，默认不使用 alpha 类别权重。可用配置文件和命令行覆盖路径、分辨率、采样数以及 AMP：

```powershell
conda activate dl
python train_plus.py --config configs/reloc3rplus.json `
  --pretrained "C:\path\to\reloc3r-512-snapshot" `
  --output-dir checkpoints/reloc3rplus
```

只使用当前已经下载的 noflip/test 子集：

```powershell
python train_plus.py --config configs/reloc3rplus.json `
  --pretrained "C:\path\to\reloc3r-512-snapshot" `
  --train-metadata train_pairs_noflip.npy --test-metadata test_pairs.npy
```

小规模验证命令（不代表性能）：

```powershell
python train_plus.py --config configs/reloc3rplus.json `
  --pretrained "C:\path\to\reloc3r-512-snapshot" `
  --resolution 224 224 --batch-size 1 --num-workers 0 `
  --max-train-samples 2 --max-test-samples 2 --max-steps 1 --epochs 1 --no-amp
```

输出目录保存 `config.json`、`log.jsonl`、只含分类头参数的
`classifier-last.pth`，以及包含分类头、优化器、学习率 scheduler、AMP scaler 和
训练进度的 `training-last.pth`。加载任一文件时都要能访问 checkpoint 中记录的
冻结 Reloc3r 预训练权重；可用 `--pretrained` 覆盖该路径。`--checkpoint` 用于推理，
`--resume` 用于断点续训。

断点续训示例：

```powershell
python train_plus.py --config configs/reloc3rplus.json `
  --resume checkpoints/reloc3rplus/training-last.pth `
  --pretrained "C:\path\to\reloc3r-512-snapshot" `
  --output-dir checkpoints/reloc3rplus
```

## 评估与推理

只评估一个分类头 checkpoint：

```powershell
python train_plus.py --config configs/reloc3rplus.json `
  --checkpoint checkpoints/reloc3rplus/classifier-last.pth `
  --pretrained "C:\path\to\reloc3r-512-snapshot" --eval-only
```

对单个图片对输出两个 Decoder 票的概率和阈值结果，并可选输出原始 pose：

```powershell
python infer_plus.py --checkpoint checkpoints/reloc3rplus/classifier-5epoch.pth `
  --image1 "C:\images\a.jpg" --image2 "C:\images\b.jpg" `
  --img_reso 512 --output_folder output\pair
```

`infer_plus.py` 输出 `confidence`、两个分类分支的正类概率、`is_match` 和
`pose2to1`。其中 `pose2to1` 是第二张图片到第一张图片的 4x4 相对位姿，平移
方向已归一化；指定 `--output_folder` 时还会保存 `pose2to1.txt` 和 `result.json`。
也可以使用 `--v1_path`、`--v2_path` 和 `--img_reso` 这组与 `wild_relpose.py`
兼容的参数名。
图片读取直接复用 `wild_relpose.py` 的 `load_images`：按长边缩放并中心裁剪到
patch 尺寸的整数倍。对于竖图，只转置输入张量的高宽轴以满足网络的 landscape
存储约定，同时保留竖屏 `true_shape`；不会通过 padding 或拉伸改变图像内容。

整套 map/query 数据集定位使用 `reloc_plus.py`：

```powershell
python reloc_plus.py `
  --map_dir "D:\Datasets\Aachen-Day-Night\colmap_out\database" `
  --query_dir "D:\Datasets\Aachen-Day-Night\colmap_out\query" `
  --checkpoint checkpoints\reloc3rplus\classifier-5epoch.pth `
  --img_reso 512 --topk 5 --threshold 0.7 --pose_details
```

该流程先用全局描述子得到 top-K 候选，再用分类头的 `confidence` 做唯一的候选
筛选，保留分数高于 `--threshold` 的 pair。随后默认继续执行与 `reloc.py` 相同的
旋转 medoid 一致性筛选和平移射线一致性筛选，最后对两级筛选保留的候选调用运动
平均。可用以下开关关闭对应阶段：

```powershell
python reloc_plus.py ... `
  --rotation_threshold_deg 15 `
  --translation_parallel_threshold_deg 5 `
  --no_rotation_consensus `
  --no_translation_consensus
```

`--rotation_consensus` 和 `--translation_consensus` 默认开启；关闭开关后仍会
保留前面的分类头置信度筛选。每一级至少需要保留两个候选才能继续运动平均。

## 已完成的 smoke 验证

在 `conda dl` 的 CUDA 环境中使用本地 `siyan824/reloc3r-512` snapshot、224x224
输入、noflip/test 各 2 个可用 pair 验证了：权重严格加载、13 组多层特征、共享头
输出 `[B,2,2]`、Focal loss 反向传播、头部一次 AdamW 更新、冻结主干以及分类头和训练
checkpoint 重新加载。当前环境的 noflip metadata 有部分图片尚未下载，脚本报告并跳过了缺失
pair；正式复现应补齐数据后确认该计数为 0。无 CUDA 编译版 RoPE2D 时会使用
Reloc3r 自带的 PyTorch fallback，结果接口不变但速度较慢。

对称性和 pose 回归验证可重复运行：

```powershell
python scripts/verify_reloc3rplus.py `
  --pretrained "C:\path\to\reloc3r-512-snapshot" --resolution 224 224
```

本次实际输出为 `feature_max_error=0.0`、`classifier_max_error=0.0`、
`pose_max_error=0.0`、`classify_feature_calls=1`。

## DDP 启动

Linux/CUDA 多卡环境使用标准 `torchrun`：

```bash
torchrun --nproc_per_node=4 train_plus.py \
  --config configs/reloc3rplus.json \
  --pretrained /path/to/reloc3r-512 \
  --output-dir checkpoints/reloc3rplus-ddp
```

每个进程使用独立 rank 的数据 sampler，只有 rank 0 写入日志和 checkpoint。Windows
上的 PyTorch 发行版通常不编译 NCCL；此时脚本自动选择 Gloo。当前环境的
`torch.distributed.run` launcher 在 rendezvous 阶段因 PyTorch TCPStore 的 libuv
构建选项失败，因此实际验证采用等价的 rank/world-size 环境启动，DDP 单进程包装、
数据分配和保存流程均正常；Linux 多 GPU 应使用上面的标准命令。
