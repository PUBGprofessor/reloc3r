"""验证 Reloc3rPlus 的 Decoder 对称性、单次分类前向和 pose 一致性。"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import default_collate

from reloc3r.datasets.doppelgangers import Doppelgangers
from reloc3r.reloc3r_plus import Reloc3rPlus


def move(view, device):
    return {key: value.to(device) if torch.is_tensor(value) else value
            for key, value in view.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', default=r'D:\project\doppelgangers-plusplus\data')
    parser.add_argument('--pretrained', required=True)
    parser.add_argument('--resolution', nargs=2, type=int, default=[224, 224])
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = Doppelgangers(args.dataset_root, split='train',
                            metadata=['train_pairs_noflip.npy'],
                            resolution=tuple(args.resolution), max_samples=1)
    pair = dataset[0]
    view1 = move(default_collate([pair[0]]), device)
    view2 = move(default_collate([pair[1]]), device)
    model = Reloc3rPlus.from_backbone_pretrained(args.pretrained).to(device).eval()

    ab, shapes_ab = model.extract_features(view1, view2)
    ba, shapes_ba = model.extract_features(view2, view1)
    feature_errors = [float((left - right).abs().max())
                      for left, right in zip(ab[0], ba[1])]
    feature_errors += [float((left - right).abs().max())
                       for left, right in zip(ab[1], ba[0])]
    ab_logits = torch.stack([model.classifier(branch) for branch in ab], dim=1)
    ba_logits = torch.stack([model.classifier(branch) for branch in ba], dim=1)
    logit_error = float((ab_logits - ba_logits.flip(1)).abs().max())

    direct = model.backbone(view1, view2)
    manual = tuple(model.backbone._downstream_head(
        [token.float() for token in branch], shape)
        for branch, shape in zip(ab, shapes_ab))
    pose_errors = [float((left['pose'] - right['pose']).abs().max())
                   for left, right in zip(direct, manual)]

    calls = []
    original = model._classify_features
    def counted(*inputs, **kwargs):
        calls.append(1)
        return original(*inputs, **kwargs)
    model._classify_features = counted
    result = model.classify(view1, view2)
    if len(calls) != 1:
        raise AssertionError(f'classify() 执行了 {len(calls)} 次特征提取，预期 1 次')
    if max(feature_errors + [logit_error] + pose_errors) > 1e-5:
        raise AssertionError('对称性或 pose 一致性误差超过 1e-5')
    print({
        'feature_max_error': max(feature_errors),
        'classifier_max_error': logit_error,
        'pose_max_error': max(pose_errors),
        'classify_feature_calls': len(calls),
        'logits_shape': tuple(result['logits'].shape),
        'match_score': result['match_score'].detach().cpu().tolist(),
    })


if __name__ == '__main__':
    main()
