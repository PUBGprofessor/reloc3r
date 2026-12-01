"""Reloc3r+：冻结相对位姿模型，使用共享 Transformer 头进行图像对消歧。

分类头、多层特征选择和投票方式改编自 Doppelgangers++ 的
mast3r/catmlp_dpt_head.py、mast3r/inference.py 和 mast3r/training.py。
原始参考代码采用 CC BY-NC-SA 4.0，见项目 THIRD_PARTY_RELOC3RPLUS.md。
"""
from contextlib import nullcontext
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F

from reloc3r.reloc3r_relpose import Reloc3rRelpose


class SharedDoppelgangerHead(nn.Module):
    """两条对称 Decoder 分支调用同一个分类头，不引入第二套参数。"""

    def __init__(self, enc_dim, dec_dim, dec_depth, num_layers=3,
                 num_heads=8, feedforward_dim=2048, dropout=0.1):
        super().__init__()
        # 与公开 Doppelgangers++ 实现一致：Encoder、Decoder 第 6/9/12 层。
        self.hooks = (0, dec_depth * 2 // 4, dec_depth * 3 // 4, dec_depth)
        if len(set(self.hooks)) != 4 or dec_dim % num_heads:
            raise ValueError('Decoder 深度必须支持四级特征，维度须能被分类头注意力头数整除')
        self.feat_proj = nn.Linear(enc_dim, dec_dim)
        # 保留参考代码的 post-norm、ReLU、dropout 默认设置。
        layer = nn.TransformerEncoderLayer(
            d_model=dec_dim, nhead=num_heads, dim_feedforward=feedforward_dim,
            dropout=dropout, batch_first=True, norm_first=False)
        self.transformer_encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False)
        self.proj = nn.Linear(dec_dim, 2)

    def forward(self, features):
        layers = [features[i].float() for i in self.hooks]
        tokens = torch.cat([self.feat_proj(layers[0]), *layers[1:]], dim=1)
        tokens = self.transformer_encoder(tokens)
        return self.proj(tokens.max(dim=1).values)


class FocalLoss(nn.Module):
    """参考 DG++ 的 gamma=1、无类别权重配置；返回标量 loss。"""

    def __init__(self, gamma=1.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, labels):
        logpt = F.log_softmax(logits.float(), dim=-1).gather(
            -1, labels.long().reshape(-1, 1)).squeeze(-1)
        # 参考实现将调制项 detach，保持其梯度逻辑，不改用另一种 focal 变体。
        return (-((1 - logpt.detach().exp()) ** self.gamma) * logpt).mean()


def aggregate_match_scores(logits):
    """[B, 2, 2] -> [B]，1=真实匹配，0=视觉相似但不是同一表面。"""
    if logits.ndim != 3 or logits.shape[1:] != (2, 2):
        raise ValueError('投票输入必须为 [batch, 2, 2]')
    probs = logits.float().softmax(dim=-1)
    positive = (probs[..., 1] > probs[..., 0]).sum(dim=1)
    negative = (probs[..., 0] > probs[..., 1]).sum(dim=1)
    scores = probs[..., 1]
    return torch.where(positive > negative, scores.max(dim=1).values,
                       torch.where(positive < negative, scores.min(dim=1).values,
                                   scores.mean(dim=1)))


def classification_loss(logits, labels, criterion=None):
    """监督两个对称 Decoder 分支；交换顺序已在 classify 中对齐平均。"""
    criterion = criterion if criterion is not None else FocalLoss()
    if logits.ndim != 3 or logits.shape[1:] != (2, 2):
        raise ValueError('分类输入必须为 [batch, 2, 2]')
    labels = labels.long().reshape(-1)
    return sum(criterion(logits[:, i], labels) for i in range(2)) / 2


def load_backbone(pretrained, backbone_config=None):
    """支持 HF 模型目录/ID，以及官方训练产出的 model/state_dict 字典文件。"""
    path = Path(pretrained)
    if path.is_file():
        config = dict(backbone_config or {})
        config_path = path.with_name('config.json')
        if not config and config_path.is_file():
            config = json.loads(config_path.read_text(encoding='utf-8'))
        model = Reloc3rRelpose(**config)
        if path.suffix == '.safetensors':
            from safetensors.torch import load_file
            state = load_file(str(path), device='cpu')
        else:
            # 只加载用户指定的可信预训练文件；官方 .pth 中可能含 argparse.Namespace。
            state = torch.load(path, map_location='cpu', weights_only=False)
            state = state.get('model', state.get('state_dict', state))
        if all(k.startswith('module.') for k in state):
            state = {k.removeprefix('module.'): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        return model
    return Reloc3rRelpose.from_pretrained(str(pretrained))


class Reloc3rPlus(nn.Module):
    """forward 保留 (pose1, pose2)；分类通过 classify/predict_matches 显式调用。"""

    def __init__(self, backbone, head_config=None):
        super().__init__()
        self.backbone = backbone
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.head_config = dict(head_config or {})
        self.classifier = SharedDoppelgangerHead(
            backbone.enc_embed_dim, backbone.dec_embed_dim, backbone.dec_depth,
            **self.head_config)

    @classmethod
    def from_backbone_pretrained(cls, pretrained, backbone_config=None, head_config=None):
        return cls(load_backbone(pretrained, backbone_config), head_config)

    @classmethod
    def from_checkpoint(cls, checkpoint, pretrained=None):
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if ckpt.get('format') != 'reloc3rplus-head-v1':
            raise ValueError('不是 Reloc3rPlus 分类头 checkpoint')
        model = cls.from_backbone_pretrained(
            pretrained or ckpt['pretrained'], ckpt.get('backbone_config'), ckpt['head_config'])
        model.classifier.load_state_dict(ckpt['classifier'], strict=True)
        return model

    def train(self, mode=True):
        super().train(mode)
        # 即使外部调用 model.train()，冻结主干也始终保持 eval 模式。
        self.backbone.eval()
        return self

    def forward(self, view1, view2):
        with torch.no_grad():
            return self.backbone(view1, view2)

    @torch.no_grad()
    def extract_features(self, view1, view2):
        """复用原始 Encoder/Decoder，保留第 0 层和全部解码阶段的真实输出。"""
        self.backbone.eval()
        shapes, features, positions = self.backbone._encoder(view1, view2)
        dec1, dec2 = self.backbone._decoder(
            features[0], positions[0], features[1], positions[1])
        return (list(dec1), list(dec2)), shapes

    def _classify_order(self, view1, view2, return_pose=False):
        features, shapes = self.extract_features(view1, view2)
        # 分类头使用 fp32，允许调用方只对冻结主干启用 AMP。
        device_type = features[0][0].device.type
        context = torch.autocast(device_type, enabled=False) if device_type in ('cpu', 'cuda') else nullcontext()
        with context:
            logits = torch.stack([self.classifier(branch) for branch in features], dim=1)
            poses = None
            if return_pose:
                with torch.no_grad():
                    poses = tuple(self.backbone._downstream_head(
                        [tok.float() for tok in branch], shape)
                        for branch, shape in zip(features, shapes))
        return logits, poses

    def classify(self, view1, view2, return_pose=False):
        """计算 AB、BA 后对齐分支，只保留两个独立 Decoder 票。

        Reloc3r 的 Decoder 与分类头都共享参数，BA 的分支顺序与 AB 相反，
        因而四个表面上的预测只有两个独立值。这里先将 BA 分支换回 AB
        顺序并平均，再按两个 Decoder 分支执行 DG++ 的多数/平票聚合。
        """
        logits_ab, poses = self._classify_order(view1, view2, return_pose)
        logits_ba, _ = self._classify_order(view2, view1)
        logits = (logits_ab + logits_ba.flip(1)) / 2
        result = {'logits': logits, 'match_score': aggregate_match_scores(logits)}
        if return_pose:
            result['pose1'], result['pose2'] = poses
        return result

    @torch.no_grad()
    def predict_matches(self, view1, view2, threshold=0.8, return_pose=False):
        if not 0 <= threshold <= 1:
            raise ValueError('threshold 必须在 [0, 1] 内')
        self.eval()
        result = self.classify(view1, view2, return_pose)
        result['is_match'] = result['match_score'] > threshold
        return result
