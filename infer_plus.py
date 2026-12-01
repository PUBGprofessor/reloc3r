"""加载 Reloc3r+ 分类头，对一对图片输出匹配概率，可同时输出原始相对位姿。"""
import argparse
import json

import torch
from torch.utils.data import default_collate

from reloc3r.datasets.doppelgangers import prepare_image
from reloc3r.reloc3r_plus import Reloc3rPlus


def main():
    parser = argparse.ArgumentParser(description="Reloc3r+ image-pair inference")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pretrained", help="可覆盖 checkpoint 中记录的基础模型路径")
    parser.add_argument("--image1", required=True)
    parser.add_argument("--image2", required=True)
    parser.add_argument("--resolution", nargs=2, type=int, default=[512, 336], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--return-pose", action="store_true")
    parser.add_argument("--amp", action="store_true", help="冻结主干使用 AMP，分类头保持 fp32")
    args = parser.parse_args()
    width, height = args.resolution
    if width < height or height <= 0 or width % 16 or height % 16:
        parser.error("resolution 须为宽>=高的16倍数")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Reloc3rPlus.from_classifier_checkpoint(args.checkpoint, args.pretrained).to(device).eval()
    views = []
    for path in (args.image1, args.image2):
        view = default_collate([prepare_image(path, args.resolution)])
        views.append({k: v.to(device) if torch.is_tensor(v) else v for k, v in view.items()})
    with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
        result = model.predict_matches(*views, args.threshold, args.return_pose)
    output = {"match_score": result["match_score"].item(),
              "is_match": result["is_match"].item(), "threshold": args.threshold,
              "two_probabilities": result["logits"].softmax(-1)[0, :, 1].cpu().tolist()}
    if args.return_pose:
        output["pose1"] = result["pose1"]["pose"][0].cpu().tolist()
        output["pose2"] = result["pose2"]["pose"][0].cpu().tolist()
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
