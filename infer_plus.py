"""使用 Reloc3r+ 对两张图片进行相对位姿和视觉歧义置信度推理。

脚本沿用 ``wild_relpose.py`` 的单对图片使用方式，但额外调用已经训练好的
视觉歧义分类头。输出的 ``pose2to1`` 表示把第二张图片坐标系中的点变换到
第一张图片坐标系，平移向量会归一化为单位长度，与原始 wild_relpose 的约定一致。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reloc3r.reloc3r_plus import Reloc3rPlus
from reloc3r.utils.image import load_images


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent / "checkpoints" / "reloc3rplus" /
    "classifier-5epoch.pth"
)


def _resolve_img_reso(img_reso=None, resolution=None):
    """兼容旧分辨率参数，将其转换为 wild_relpose 的长边尺寸参数。"""
    if resolution is not None:
        if len(resolution) != 2:
            raise ValueError("resolution 必须包含 WIDTH HEIGHT")
        width, height = (int(resolution[0]), int(resolution[1]))
        if width < height or height <= 0 or width % 16 or height % 16:
            raise ValueError("resolution 须为宽>=高且宽高均为16的倍数")
        # 旧接口的 WIDTH 用作 wild_relpose 长边尺寸；图像宽高比由原图决定。
        return width
    size = 512 if img_reso is None else int(img_reso)
    if size <= 0:
        raise ValueError("img_reso 必须为正数")
    return size


def load_relpose_view(image_path, device, img_reso=512):
    """按 wild_relpose 读取图像，并转置竖图张量以满足模型输入布局。

    load_images 会按长边缩放和中心裁剪到 patch 的整数倍，不会做 padding。
    对竖图只交换张量的高宽轴，true_shape 仍保存裁剪后的原始方向，供
    Reloc3r 的 PatchEmbed 和 pose head 正确处理竖屏几何关系。
    """
    view = load_images([str(image_path)], size=int(img_reso), verbose=False)[0]
    height, width = map(int, view["true_shape"][0])
    if width < height:
        view["img"] = view["img"].swapaxes(-1, -2)
    return {
        "img": view["img"].to(device, non_blocking=True),
        "true_shape": torch.as_tensor(view["true_shape"], device=device),
    }


def _normalize_translation(pose):
    """将 Reloc3r 的无尺度平移归一化为单位方向。"""
    pose = np.asarray(pose, dtype=np.float64).copy()
    translation_norm = float(np.linalg.norm(pose[:3, 3]))
    if translation_norm > 1e-8:
        pose[:3, 3] /= translation_norm
    return pose


def infer_pair(model, image1, image2, device, resolution=None, threshold=0.8,
               amp=False, return_pose=True, img_reso=512):
    """推理一对图片，返回 JSON 可序列化前的置信度和相对位姿结果。"""
    img_reso = _resolve_img_reso(img_reso, resolution)
    # 使用原始 Reloc3r 读取流程，竖图仅转置张量，不缩放形变或补边。
    views = [load_relpose_view(path, device, img_reso) for path in (image1, image2)]

    # 分类头内部固定使用 fp32；AMP 只加速冻结的 Reloc3r 主干。
    with torch.autocast(device_type=device.type,
                        enabled=bool(amp and device.type == "cuda")):
        result = model.predict_matches(*views, threshold=threshold,
                                       return_pose=return_pose)

    branch_probabilities = result["logits"].float().softmax(dim=-1)[0, :, 1]
    output = {
        "image1": str(image1),
        "image2": str(image2),
        "confidence": float(result["match_score"][0].detach().cpu()),
        "match_score": float(result["match_score"][0].detach().cpu()),
        "is_match": bool(result["is_match"][0].detach().cpu()),
        "threshold": float(threshold),
        "branch_probabilities": branch_probabilities.detach().cpu().tolist(),
    }
    if return_pose:
        # pose2 是 view2 -> view1，正好对应 wild_relpose 的 pose2to1。
        pose2to1 = _normalize_translation(result["pose2"]["pose"][0].detach().cpu().numpy())
        pose1to2 = _normalize_translation(result["pose1"]["pose"][0].detach().cpu().numpy())
        output["pose2to1"] = pose2to1.tolist()
        output["pose1to2"] = pose1to2.tolist()
        output["translation_normalized"] = True
    return output


def main():
    parser = argparse.ArgumentParser(description="Reloc3r+ image-pair inference")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT),
                        help="Reloc3r+ 分类头 checkpoint")
    parser.add_argument("--pretrained", help="可覆盖 checkpoint 中记录的 Reloc3r 基础模型路径或 ID")
    # 支持旧的 resolution 写法及 wild_relpose 的长边尺寸写法。
    parser.add_argument("--resolution", nargs=2, type=int, default=None,
                        metavar=("WIDTH", "HEIGHT"),
                        help="兼容旧参数；WIDTH 用作缩放长边，图像比例按原图处理")
    parser.add_argument("--img_reso", "--img-reso", type=int, default=512,
                        help="按 wild_relpose 的长边缩放尺寸，默认512")
    parser.add_argument("--image1", "--v1_path", "--v1-path", required=True,
                        help="第一张图片")
    parser.add_argument("--image2", "--v2_path", "--v2-path", required=True,
                        help="第二张图片")
    parser.add_argument("--threshold", type=float, default=0.8,
                        help="匹配置信度阈值，范围为 [0, 1]")
    # 旧命令行包含该开关；当前脚本始终输出 pose，因此保留它以兼容旧调用。
    parser.add_argument("--return-pose", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output_folder", "--output-folder", default=None,
                        help="可选输出目录；会保存 pose2to1.txt 和 result.json")
    parser.add_argument("--amp", action="store_true", help="仅对冻结主干启用 CUDA AMP")
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("threshold 必须在 [0, 1] 内")
    try:
        img_reso = _resolve_img_reso(args.img_reso, args.resolution)
    except ValueError as exc:
        parser.error(str(exc))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Reloc3r+ on {device}...")
    model = Reloc3rPlus.from_classifier_checkpoint(
        args.checkpoint, args.pretrained).to(device).eval()
    result = infer_pair(model, args.image1, args.image2, device,
                        resolution=args.resolution, img_reso=img_reso,
                        threshold=args.threshold, amp=args.amp, return_pose=True)

    if args.output_folder:
        output_folder = Path(args.output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)
        # 与 wild_relpose 保持兼容，单独保存 4x4 相对位姿矩阵。
        pose_file = output_folder / "pose2to1.txt"
        result_file = output_folder / "result.json"
        np.savetxt(pose_file, np.asarray(result["pose2to1"], dtype=np.float64))
        result["pose_file"] = str(pose_file)
        result["result_file"] = str(result_file)
        result_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
