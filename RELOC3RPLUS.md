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

输入 AB 和 BA 都会经过冻结主干。BA 的两个分支换回 AB 顺序后与 AB 结果平均，
随后只对两个真正独立的 Decoder 分支投票；不会把数学上重复的 AB/BA 结果重复计
权。多数类别取该类别的最大正类概率，平票取两票均值；推理默认阈值为 0.8。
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
accumulation 2。可用配置文件和命令行覆盖路径、分辨率、采样数以及 AMP：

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

输出目录保存 `config.json`、`log.jsonl` 和只含分类头参数的
`checkpoint-last.pth`。加载 checkpoint 时仍需能访问 checkpoint 中记录的冻结
Reloc3r 预训练权重；可用 `--pretrained` 覆盖该路径。

## 评估与推理

只评估一个分类头 checkpoint：

```powershell
python train_plus.py --config configs/reloc3rplus.json `
  --checkpoint checkpoints/reloc3rplus/checkpoint-last.pth `
  --pretrained "C:\path\to\reloc3r-512-snapshot" --eval-only
```

对单个图片对输出两个 Decoder 票的概率和阈值结果，并可选输出原始 pose：

```powershell
python infer_plus.py --checkpoint checkpoints/reloc3rplus/checkpoint-last.pth `
  --image1 "C:\images\a.jpg" --image2 "C:\images\b.jpg" `
  --return-pose
```

## 已完成的 smoke 验证

在 `conda dl` 的 CUDA 环境中使用本地 `siyan824/reloc3r-512` snapshot、224x224
输入、noflip/test 各 2 个可用 pair 验证了：权重严格加载、13 组多层特征、共享头
输出 `[B,2,2]`、Focal loss 反向传播、头部一次 AdamW 更新、冻结主干以及 checkpoint
重新加载。当前环境的 noflip metadata 有部分图片尚未下载，脚本报告并跳过了缺失
pair；正式复现应补齐数据后确认该计数为 0。无 CUDA 编译版 RoPE2D 时会使用
Reloc3r 自带的 PyTorch fallback，结果接口不变但速度较慢。
