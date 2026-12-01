"""最小真实 smoke：冻结检查、头部反向更新、pose 接口和 checkpoint 读回。"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import default_collate

from reloc3r.datasets.doppelgangers import Doppelgangers
from reloc3r.reloc3r_plus import FocalLoss, Reloc3rPlus, classification_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-root', default=r'D:\project\doppelgangers-plusplus\data')
    p.add_argument('--pretrained', required=True)
    p.add_argument('--resolution', nargs=2, type=int, default=[224, 224])
    p.add_argument('--checkpoint', default='checkpoints/reloc3rplus/smoke-head.pth')
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = Doppelgangers(args.dataset_root, split='train', metadata=['train_pairs_noflip.npy'],
                            resolution=tuple(args.resolution), max_samples=1)
    views = dataset[0]
    v1 = default_collate([views[0]])
    v2 = default_collate([views[1]])
    v1 = {k: value.to(device) if torch.is_tensor(value) else value for k, value in v1.items()}
    v2 = {k: value.to(device) if torch.is_tensor(value) else value for k, value in v2.items()}
    model = Reloc3rPlus.from_backbone_pretrained(args.pretrained).to(device)
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    base_before = next(model.backbone.parameters()).detach().clone()
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=1e-4)
    result = model.classify(v1, v2)
    loss = classification_loss(result['logits'], v1['dopp_label'], FocalLoss())
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.classifier.parameters())
    optimizer.step()
    base_after = next(model.backbone.parameters()).detach()
    assert torch.equal(base_before, base_after)
    pose1, pose2 = model(v1, v2)
    assert pose1['pose'].shape == pose2['pose'].shape == (1, 4, 4)
    path = Path(args.checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'format': 'reloc3rplus-classifier-v1', 'pretrained': args.pretrained,
                'backbone_config': {}, 'head_config': {},
                'classifier': model.classifier.state_dict()}, path)
    restored = Reloc3rPlus.from_classifier_checkpoint(str(path)).to(device)
    assert all(not parameter.requires_grad for parameter in restored.backbone.parameters())
    print(f'smoke_ok device={device} logits={tuple(result["logits"].shape)} '
          f'loss={loss.item():.6f} pose={tuple(pose1["pose"].shape)} checkpoint={path}')


if __name__ == '__main__':
    main()
