"""直接读取 DG++ 的图片及 npy 配对文件，不复制、移动或生成数据。

路径映射和 pad/resize 预处理改编自 Doppelgangers++ 的数据集实现。
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import cv2
from torch.utils.data import Dataset

from reloc3r.datasets.base.easy_dataset import EasyDataset
from reloc3r.datasets.utils.transforms import ColorJitter, ImgNorm


def prepare_image(path, resolution, rng=None, aug_crop=0, transform=ImgNorm):
    """训练和推理共用的 DG++ 补边预处理，返回 Reloc3r view 字典。"""
    rng = np.random.default_rng(777) if rng is None else rng
    # imdecode + fromfile 支持 Windows Unicode 路径，颜色约定仍为 OpenCV RGB。
    try:
        with Image.open(path) as img:
            image = img.convert("RGB")
    except Exception as e:
        raise OSError(
            f"无法读取图片: {path}, error: {repr(e)}"
        ) from e
    width, height = image.size
    cx, cy = width // 2, height // 2
    image = image.crop((0, 0, 2 * cx, 2 * cy))
    target = tuple(resolution)
    if height > 1.1 * width or (0.9 < height / width < 1.1 and rng.integers(2)):
        target = target[::-1]
    # 与 DG++ 一致先放大，再保持全图缩放并补黑边。
    extra = rng.integers(0, aug_crop) if aug_crop > 1 else 0
    scale = max((np.array(target) + extra) / np.array(image.size)) + 1e-8
    size = np.floor(np.array(image.size) * scale).astype(int)
    # DG++ 的 rescale_image_depthmap：缩小时用 Lanczos，放大时用 Bicubic。
    first_resample = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
    image = image.resize(tuple(size), first_resample)
    tw, th = target
    width, height = image.size
    if tw / width < th / height:
        nw, nh = tw, max(1, int(height * tw / width))
    else:
        nw, nh = max(1, int(width * th / height)), th
    image = image.resize((nw, nh), Image.Resampling.LANCZOS)
    dx, dy = tw - nw, th - nh
    image = ImageOps.expand(image, (dx // 2, dy // 2, dx - dx // 2, dy - dy // 2), fill=0)
    shape = np.int32(image.size[::-1])
    tensor = transform(image)
    # ManyAR_PatchEmbed 要求横图存储，true_shape 保留转置前方向。
    if shape[0] > shape[1]:
        tensor = tensor.swapaxes(-1, -2)
    return {'img': tensor, 'true_shape': shape, 'instance': str(path)}


class Doppelgangers(Dataset, EasyDataset):
    """npy 每行使用 [图片1相对路径, 图片2相对路径, 0/1标签, ...]。"""

    TRAIN_FILES = {
        'dg': ('train_pairs_noflip.npy',),
        'visym': ('train_pairs_visym.npy',),
    }
    TEST_FILES = {'dg': ('test_pairs.npy',), 'visym': ('test_pairs_visym.npy',)}
    IMAGE_FOLDERS = {
        'train_pairs_megadepth.npy': 'train_megadepth',
        'train_pairs_flip.npy': 'train_set_flip',
        'train_pairs_noflip.npy': 'train_set_noflip',
        'test_pairs.npy': 'test_set',
        # Cleaned metadata
        "train_pairs_noflip_clean.npy": "train_set_noflip",
        "train_pairs_flip_clean.npy": "train_set_flip",
        "train_pairs_megadepth_clean.npy": "train_megadepth",
    }

    def __init__(self, ROOT, split='train', trainon=('dg',), teston=('dg',),
                 resolution=(512, 336), metadata=None, aug_crop=0, seed=0,
                 max_samples=None, color_jitter=None, strict_files=False):
        self.root = Path(ROOT)
        self.split, self.seed, self.epoch = split, int(seed), 0
        self.aug_crop = int(aug_crop)
        self.strict_files = bool(strict_files)
        self.transform = ColorJitter if (split == 'train' if color_jitter is None else color_jitter) else ImgNorm
        if len(resolution) == 2 and all(isinstance(x, int) for x in resolution):
            resolution = [resolution]
        self._resolutions = [tuple(r) for r in resolution]
        if any(w < h or h <= 0 or w % 16 or h % 16 for w, h in self._resolutions):
            raise ValueError('resolution 需要 (宽,高)，宽>=高且两者均为16的倍数')
        if split not in ('train', 'val', 'test'):
            raise ValueError('split 必须为 train/val/test')
        groups = self.TRAIN_FILES if split == 'train' else self.TEST_FILES
        sources = trainon if split == 'train' else teston
        files = ([metadata] if isinstance(metadata, (str, Path)) else list(metadata)) if metadata is not None else [f for s in sources for f in groups[s]]
        if not files:
            raise ValueError('没有指定配对元数据')
        self.all_pairs = []
        missing_pairs = 0
        missing_files = []
        for filename in files:
            meta_path = Path(filename)
            if not meta_path.is_absolute():
                meta_path = self.root / 'pairs_metadata' / meta_path
            if not meta_path.is_file():
                raise FileNotFoundError(f'缺少配对文件：{meta_path}。可用 metadata 显式选择已下载的子集。')
            name = meta_path.name
            if 'visym' in name:
                image_root = self.root / 'visymscenes'
            elif name in self.IMAGE_FOLDERS:
                image_root = self.root / 'doppelgangers' / 'images' / self.IMAGE_FOLDERS[name]
            else:
                raise ValueError(f'未定义该元数据的图片路径映射：{name}')
            if not image_root.is_dir():
                raise FileNotFoundError(f'图片目录不存在：{image_root}；不会静默跳过未下载的数据集')
            # 与参考项目一致，配对文件为可信的 numpy object 数组。
            file_missing = 0
            for pair in np.load(meta_path, allow_pickle=True):
                path1, path2 = str(pair[0]), str(pair[1])
                if '.gif' in path1.lower() or '.gif' in path2.lower():
                    continue
                label = int(pair[2])
                if label not in (0, 1):
                    raise ValueError(f'非法分类标签 {pair[2]}：{meta_path}')
                image1, image2 = image_root / path1, image_root / path2
                # 官方 metadata 可能比当前下载的图片归档更完整；保留可用 pair，
                # 同时显式报告数量，避免训练跑到中途才因缺文件失败。
                if not image1.is_file() or not image2.is_file():
                    if self.strict_files:
                        raise FileNotFoundError(
                            f'配对图片不存在：{image1} 或 {image2}；'
                            '请补齐 DG++ 数据，或关闭 strict_files 做 smoke test。')
                    missing_pairs += 1
                    file_missing += 1
                    continue
                self.all_pairs.append((image1, image2, label))
            if file_missing:
                missing_files.append(f'{name}:{file_missing}')
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError('max_samples 必须为正数')
            indices = np.random.default_rng(self.seed).permutation(len(self.all_pairs))[:max_samples]
            self.all_pairs = [self.all_pairs[i] for i in indices]
        if not self.all_pairs:
            raise ValueError('数据集没有可用图片对')
        if missing_pairs:
            print(f'警告：跳过 {missing_pairs} 个缺失图片 pair（{", ".join(missing_files)}）', flush=True)

    def __len__(self):
        return len(self.all_pairs)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _prepare_image(self, path, resolution, rng):
        return prepare_image(path, resolution, rng, self.aug_crop, self.transform)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            index, ar_index = index
        else:
            if len(self._resolutions) != 1:
                raise ValueError('多分辨率训练需使用 make_sampler()')
            ar_index = 0
        rng = np.random.default_rng(self.seed + int(index) + self.epoch * len(self))
        p1, p2, label = self.all_pairs[index]
        views = [self._prepare_image(path, self._resolutions[ar_index], rng) for path in (p1, p2)]
        for view in views:
            view['dopp_label'] = np.int64(label)
        return views
