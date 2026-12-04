"""统一运行 Reloc3r 和 Reloc3rPlus 的 map/query 运动平均定位。"""

import argparse
import json
import os
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from reloc3r.reloc3r_plus import Reloc3rPlus
from reloc3r.reloc3r_relpose import setup_reloc3r_relpose_model, inference_relpose
from reloc3r.reloc3r_visloc import Reloc3rVisloc
from reloc3r.utils.device import to_numpy
from reloc3r.utils.image import load_images
from reloc3r.utils.pose_consensus import (rotation_consensus,
                                          translation_ray_consensus)


DEFAULT_CHECKPOINT = (Path(__file__).resolve().parent / "checkpoints" /
                      "reloc3rplus" / "classifier-5epoch.pth")


def _read_colmap_images(path):
    """读取 COLMAP images.txt，并返回图像名到 world-to-camera 矩阵的映射。"""
    poses = {}
    with open(path, "r", encoding="utf-8") as stream:
        lines = stream.read().splitlines()
    line_index = 0
    while line_index < len(lines):
        line = lines[line_index]
        if not line or line.startswith("#"):
            line_index += 1
            continue
        fields = line.split()
        if len(fields) >= 10:
            try:
                qw, qx, qy, qz = map(float, fields[1:5])
                tx, ty, tz = map(float, fields[5:8])
            except ValueError:
                line_index += 1
                continue
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = R.from_quat([qx, qy, qz, qw]).as_matrix()
            pose[:3, 3] = [tx, ty, tz]
            poses[fields[9]] = pose
            # COLMAP 的每张图像记录由位姿行和 2D 点行组成。
            line_index += 2
        else:
            line_index += 1
    return poses


def _load_global_descriptors(path):
    """读取 HLoc HDF5 全局描述子并逐行 L2 归一化。"""
    descriptors = {}
    with h5py.File(path, "r") as handle:
        def collect(name, item):
            if isinstance(item, h5py.Group) and "global_descriptor" in item:
                descriptors[name] = np.asarray(
                    item["global_descriptor"], dtype=np.float32)

        handle.visititems(collect)

    names = sorted(descriptors)
    vectors = [descriptors[name] for name in names]
    matrix = (np.stack(vectors, axis=0) if vectors else
              np.zeros((0, 4096), dtype=np.float32))
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return names, matrix / norms


def _resolve_image_path(dataset_dir, images_dir, image_name):
    """兼容 images 子目录和数据集根目录下的图像路径。"""
    candidates = (os.path.join(images_dir, image_name),
                  os.path.join(dataset_dir, image_name))
    return next((path for path in candidates if os.path.isfile(path)), candidates[0])


def _prepare_image_view(image_view):
    """按 Reloc3r 标准视图布局处理图像，并保留真实图像方向。"""
    image = image_view["img"]
    true_shape = np.asarray(image_view["true_shape"], dtype=np.int32)
    height, width = map(int, true_shape[0])

    if width < height:
        # 标准数据集将竖图张量转为横向存储，true_shape 仍记录原始竖屏方向。
        image = image.swapaxes(-1, -2)

    return {"img": image, "true_shape": true_shape}


def _normalise_relative_pose(pose, strict):
    """将无尺度平移归一化为单位方向，并检查相对位姿有效性。"""
    pose = np.asarray(pose, dtype=np.float64).copy()
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("网络输出的相对位姿不是有限的 4x4 矩阵")
    translation_norm = float(np.linalg.norm(pose[:3, 3]))
    if strict and translation_norm <= 1e-8:
        raise ValueError("网络输出的相对平移接近零，无法进行运动平均")
    if translation_norm > 1e-8:
        pose[:3, 3] /= translation_norm
    return pose


def _rotation_error_deg(rotation_estimate, rotation_ground_truth):
    """计算两个旋转矩阵间的测地角误差。"""
    relative = rotation_estimate.T @ rotation_ground_truth
    cosine = (np.trace(relative) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _write_pose_file(path, results):
    """按 COLMAP 四元数顺序写出 world-to-camera 位姿。"""
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("# Estimated query poses (world-to-camera, COLMAP convention)\n")
        stream.write("# name QW QX QY QZ TX TY TZ\n")
        for result in results:
            pose = result["w2c"]
            qx, qy, qz, qw = R.from_matrix(pose[:3, :3]).as_quat()
            tx, ty, tz = pose[:3, 3]
            stream.write(
                f"{result['name']} {qw:.9f} {qx:.9f} {qy:.9f} {qz:.9f} "
                f"{tx:.9f} {ty:.9f} {tz:.9f}\n")


def _save_pose_details(output_dir, query_name, pair_details, filter_summary,
                       query_c2w=None, query_w2c=None):
    """保存候选置信度、几何筛选状态和最终位姿。"""
    details_dir = Path(output_dir) / "pose_details"
    details_dir.mkdir(parents=True, exist_ok=True)
    safe_name = query_name.replace("\\", "_").replace("/", "_")
    candidates = []
    for detail in pair_details:
        item = dict(detail)
        pose = item.get("pose_q2d")
        item["pose_q2d"] = pose.tolist() if pose is not None else None
        candidates.append(item)

    payload = {
        "query_image": query_name,
        "candidates": candidates,
        "filter_summary": filter_summary,
    }
    if query_c2w is not None:
        payload["camera_to_world"] = np.asarray(query_c2w).tolist()
    if query_w2c is not None:
        payload["world_to_camera"] = np.asarray(query_w2c).tolist()
    (details_dir / f"{safe_name}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _finite_or_none(value):
    """把 NumPy 非有限值转换成 JSON 可表达的 null。"""
    return float(value) if np.isfinite(value) else None


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Reloc3r / Reloc3rPlus map/query visual localization")
    parser.add_argument("--model", choices=("reloc3r", "reloc3rplus"),
                        help="选择基础 Reloc3r 或带置信度筛选的 Reloc3rPlus")
    parser.add_argument("--map_dir", "--map-dir", type=str,
                        default=r"D:\Datasets\Indoor_map_51")
    parser.add_argument("--query_dir", "--query-dir", type=str,
                        default=r"D:\Datasets\Indoor_query_38_38")
    parser.add_argument("--output_dir", "--output-dir", type=str,
                        default=str(Path(__file__).resolve().parent / "output" / "Indoor127_reloc3r_plus_consensus_t0.7_top5"),
                        help="输出目录，默认 output/reloc_all/<model>")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT),
                        help="Reloc3rPlus 分类头 checkpoint")
    parser.add_argument("--pretrained", type=str,
                        help="覆盖 checkpoint 中记录的 Reloc3r 基础模型路径或 ID")
    parser.add_argument("--img_reso", "--img-reso", type=int, default=512,
                        help="模型输入长边，默认 512")
    parser.add_argument("--resolution", nargs=2, type=int, default=None,
                        metavar=("WIDTH", "HEIGHT"),
                        help="Reloc3rPlus 的兼容分辨率参数，WIDTH 用作长边")
    parser.add_argument("--topk", type=int, default=5,
                        help="每个 query 的数据库候选数")
    parser.add_argument("--threshold", type=float, default=0.7,
                        help="Reloc3rPlus 匹配置信度阈值")
    parser.add_argument("--rotation_threshold_deg", type=float, default=20.0,
                        help="旋转 medoid 一致性筛选阈值（度）")
    parser.add_argument("--rotation_consensus", dest="rotation_consensus",
                        action="store_true", default=True,
                        help="启用旋转一致性筛选（默认启用）")
    parser.add_argument("--no_rotation_consensus", dest="rotation_consensus",
                        action="store_false", help="关闭旋转一致性筛选")
    parser.add_argument("--translation_parallel_threshold_deg", type=float,
                        default=5.0,
                        help="跳过小于该夹角的近似平行射线对（度）")
    parser.add_argument("--translation_consensus", dest="translation_consensus",
                        action="store_true", default=True,
                        help="启用平移射线一致性筛选（默认启用）")
    parser.add_argument("--no_translation_consensus", dest="translation_consensus",
                        action="store_false", help="关闭平移射线一致性筛选")
    parser.add_argument("--query_image", "--query-image", type=str, nargs="+",
                        default=None, help="只定位指定的 query 图片名")
    parser.add_argument("--pose_details", "--pose-details", action="store_true",
                        help="保存每个候选的置信度、筛选状态和相对位姿")
    parser.add_argument("--amp", type=int, default=0, choices=(0, 1),
                        help="启用 CUDA 自动混合精度")
    args = parser.parse_args(argv)

    # 参数检查
    if args.topk <= 0:
        parser.error("topk 必须为正数")
    if args.img_reso <= 0:
        parser.error("img_reso 必须为正数")
    if args.model == "reloc3r" and args.img_reso not in (224, 512):
        parser.error("Reloc3r 的 img_reso 必须为 224 或 512")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("threshold 必须在 [0, 1] 内")
    if not np.isfinite(args.rotation_threshold_deg) or args.rotation_threshold_deg < 0:
        parser.error("rotation_threshold_deg 必须为非负有限数")
    if (not np.isfinite(args.translation_parallel_threshold_deg)
            or not 0.0 <= args.translation_parallel_threshold_deg <= 90.0):
        parser.error("translation_parallel_threshold_deg 必须在 [0, 90] 内")
    image_size = args.img_reso
    if args.resolution is not None:
        if args.model != "reloc3rplus":
            parser.error("--resolution 仅适用于 --model reloc3rplus")
        width, height = args.resolution
        if width < height or height <= 0 or width % 16 or height % 16:
            parser.error("resolution 须为宽>=高且宽高均为16的倍数")
        image_size = width

    if args.output_dir is None:
        args.output_dir = str(Path(__file__).resolve().parent / "output" /
                              "reloc_all" / args.model)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    map_images_dir = os.path.join(args.map_dir, "images")
    query_images_dir = os.path.join(args.query_dir, "images")
    map_pose_path = os.path.join(args.map_dir, "sparse", "0", "images.txt")
    query_pose_path = os.path.join(args.query_dir, "sparse", "0", "images.txt")
    if not os.path.isfile(map_pose_path):
        raise FileNotFoundError(f"缺少数据库 COLMAP 位姿文件：{map_pose_path}")
    print("Loading COLMAP poses...")
    map_gt = _read_colmap_images(map_pose_path)
    query_gt = _read_colmap_images(query_pose_path) if os.path.isfile(query_pose_path) else {}
    print(f"  map images: {len(map_gt)}, query GT images: {len(query_gt)}")

    # 使用 HLoc 导出的 Megaloc 全局描述子产生 top-K 检索候选。
    print("Loading Megaloc global descriptors...")
    db_names, db_descs_all = _load_global_descriptors(
        os.path.join(args.map_dir, "hloc_outputs", "global-feats-megaloc.h5"))
    query_names, query_descs = _load_global_descriptors(
        os.path.join(args.query_dir, "hloc_outputs", "global-feats-megaloc.h5"))
    usable_db = [index for index, name in enumerate(db_names) if name in map_gt]
    db_names = [db_names[index] for index in usable_db]
    db_descs = db_descs_all[usable_db]
    if not db_names:
        raise ValueError("没有同时拥有描述子和 COLMAP 位姿的数据库图片")
    if args.query_image is not None:
        missing = sorted(set(args.query_image) - set(query_names))
        if missing:
            raise ValueError("Query images not found in descriptors: " + ", ".join(missing))
    print(f"  usable db images: {len(db_names)}; query descriptors: {len(query_names)}")

    # 加载模型
    if args.model == "reloc3rplus":
        print("Loading Reloc3rPlus model...")
        model = Reloc3rPlus.from_classifier_checkpoint(
            args.checkpoint, args.pretrained).to(device).eval()
    else:
        print(f"Loading Reloc3r-{args.img_reso} model...")
        model = setup_reloc3r_relpose_model(model_args=str(args.img_reso), device=device)
    visloc = Reloc3rVisloc()

    # 缓存处理后的 CPU 图片，避免重复解码；数据集较大时限制缓存占用。
    image_cache = OrderedDict()
    image_cache_limit = 128

    def get_image(image_path):
        image_path = str(image_path)
        if image_path in image_cache:
            cached = image_cache.pop(image_path)
            image_cache[image_path] = cached
        else:
            loaded_view = load_images([image_path], size=image_size, verbose=False)[0]
            cached = _prepare_image_view(
                loaded_view)
            image_cache[image_path] = cached
            # 数据集图片很多，限制缓存避免完整定位时把全部图像张量留在内存。
            if len(image_cache) > image_cache_limit:
                image_cache.popitem(last=False)

        return {
            "img": cached["img"].to(device, non_blocking=True),
            "true_shape": torch.as_tensor(cached["true_shape"], device=device),
        }

    results = []
    query_items = [(index, name) for index, name in enumerate(query_names)
                   if args.query_image is None or name in args.query_image]
    # 对于每个 query，按 Megaloc 检索 top-K 数据库候选，计算相对位姿，并进行旋转/平移一致性筛选。
    for query_index, query_name in tqdm(query_items, desc="Localizing"):
        query_path = _resolve_image_path(args.query_dir, query_images_dir, query_name)
        if not os.path.isfile(query_path):
            print(f"  skip {query_name} (no image file)")
            continue
        query_view = get_image(query_path)

        # 选取topk
        similarities = db_descs @ query_descs[query_index]
        order = np.argsort(-similarities)[:args.topk]
        pair_details = []
        candidates = []
        # 对每个候选数据库图片，计算相对位姿，并记录置信度和筛选状态。
        for db_index in order:
            db_name = db_names[db_index]
            db_path = _resolve_image_path(args.map_dir, map_images_dir, db_name)
            detail = {
                "db_name": db_name,
                "retrieval_similarity": float(similarities[db_index]),
                "confidence": None,
                "confidence_selected": args.model == "reloc3r",
                "rotation_selected": None,
                "translation_selected": None,
                "selected": False,
                "reason": "confidence accepted" if args.model == "reloc3r" else "below threshold",
                "pose_q2d": None,
            }
            if not os.path.isfile(db_path):
                detail["confidence_selected"] = False
                detail["reason"] = "no image file"
                pair_details.append(detail)
                continue

            db_view = get_image(db_path)
            try:
                if args.model == "reloc3rplus":
                    # view1=db、view2=query，pose2 表示 query 到 database。
                    with torch.autocast(
                            device_type=device.type,
                            enabled=bool(args.amp and device.type == "cuda")):
                        prediction = model.predict_matches(
                            db_view, query_view, threshold=args.threshold, return_pose=True)
                    confidence = float(prediction["match_score"][0].detach().cpu())
                    detail["confidence"] = confidence
                    if confidence <= args.threshold:
                        detail["reason"] = "below threshold"
                        pair_details.append(detail)
                        continue
                    pose_q2d = _normalise_relative_pose(
                        prediction["pose2"]["pose"][0].detach().cpu().numpy(), strict=True)
                else:
                    batch = [db_view, query_view]
                    pose_q2d = to_numpy(inference_relpose(
                        batch, model, device, use_amp=bool(args.amp))[0])
                    pose_q2d = _normalise_relative_pose(pose_q2d, strict=False)
            except ValueError as exc:
                detail["reason"] = str(exc)
                pair_details.append(detail)
                continue

            detail["confidence_selected"] = True
            detail["selected"] = True
            detail["reason"] = "confidence accepted" if args.model == "reloc3rplus" else "candidate accepted"
            detail["pose_q2d"] = pose_q2d.copy()
            pair_details.append(detail)
            candidates.append({
                "db_name": db_name,
                "pose_db_c2w": np.linalg.inv(map_gt[db_name]),
                "pose_q2d": pose_q2d,
                "detail_index": len(pair_details) - 1,
            })

        accepted_count = len(candidates)
        filter_summary = {
            "model": args.model,
            "confidence_threshold": args.threshold if args.model == "reloc3rplus" else None,
            "confidence_candidate_count": accepted_count,
            "rotation_consensus": bool(args.rotation_consensus),
            "rotation_threshold_deg": float(args.rotation_threshold_deg),
            "rotation_medoid": None,
            "rotation_retained_count": 0,
            "translation_consensus": bool(args.translation_consensus),
            "translation_parallel_threshold_deg": float(
                args.translation_parallel_threshold_deg),
            "translation_retained_count": 0,
        }
        if accepted_count < 2:
            reason = "motion averaging requires at least 2 accepted candidates"
            print(f"  skip {query_name} ({reason})")
            filter_summary["failure_reason"] = reason
            if args.pose_details:
                _save_pose_details(args.output_dir, query_name, pair_details, filter_summary)
            continue

        candidate_rotations = np.asarray([
            (candidate["pose_db_c2w"] @ candidate["pose_q2d"])[:3, :3]
            for candidate in candidates], dtype=np.float64)
        rotation_keep = np.ones(len(candidates), dtype=bool)
        rotation_distances = None
        rotation_medoid = None
        # 旋转一致性筛选，保留与 medoid 旋转距离小于阈值的候选。
        if args.rotation_consensus:
            try:
                rotation_distances, rotation_medoid, rotation_keep = rotation_consensus(
                    candidate_rotations, threshold_deg=args.rotation_threshold_deg)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                filter_summary["failure_reason"] = f"rotation consensus failed: {exc}"
                print(f"  skip {query_name} ({filter_summary['failure_reason']})")
                if args.pose_details:
                    _save_pose_details(args.output_dir, query_name, pair_details, filter_summary)
                continue
            filter_summary["rotation_medoid"] = candidates[rotation_medoid]["db_name"]

        for local_index, candidate in enumerate(candidates):
            detail = pair_details[candidate["detail_index"]]
            detail["rotation_selected"] = bool(rotation_keep[local_index])
            detail["rotation_error_deg"] = (
                float(rotation_distances[rotation_medoid, local_index])
                if rotation_distances is not None else None)
            if not rotation_keep[local_index]:
                detail["selected"] = False
                detail["reason"] = "rotation consensus rejected"
        candidates = [candidate for candidate, keep in zip(candidates, rotation_keep) if keep]
        filter_summary["rotation_retained_count"] = len(candidates)
        # 旋转一致性筛选后剩余候选数量不足，位姿估计失败
        if len(candidates) < 2:
            reason = "rotation consensus retained fewer than 2 candidates"
            print(f"  skip {query_name} ({reason})")
            filter_summary["failure_reason"] = reason
            if args.pose_details:
                _save_pose_details(args.output_dir, query_name, pair_details, filter_summary)
            continue

        # 平移射线一致性筛选。
        translation_keep = np.ones(len(candidates), dtype=bool)
        if args.translation_consensus and len(candidates) > 2:
            ray_centers = np.asarray([
                candidate["pose_db_c2w"][:3, 3] for candidate in candidates], dtype=np.float64)
            ray_directions = np.asarray([
                candidate["pose_db_c2w"][:3, :3] @ candidate["pose_q2d"][:3, 3]
                for candidate in candidates], dtype=np.float64)
            try:
                translation_keep, translation_details = translation_ray_consensus(
                    ray_centers, ray_directions,
                    [candidate["db_name"] for candidate in candidates],
                    parallel_threshold_deg=args.translation_parallel_threshold_deg)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                filter_summary["failure_reason"] = f"translation consensus failed: {exc}"
                print(f"  skip {query_name} ({filter_summary['failure_reason']})")
                if args.pose_details:
                    _save_pose_details(args.output_dir, query_name, pair_details, filter_summary)
                continue
            filter_summary["translation_statistics"] = {
                "median": _finite_or_none(translation_details["median"]),
                "mad": _finite_or_none(translation_details["mad"]),
                "sigma": _finite_or_none(translation_details["sigma"]),
                "threshold": _finite_or_none(translation_details["threshold"]),
                "outlier_indices": [int(index) for index in
                                     translation_details["outlier_indices"]],
            }

        for local_index, candidate in enumerate(candidates):
            detail = pair_details[candidate["detail_index"]]
            detail["translation_selected"] = bool(translation_keep[local_index])
            if not translation_keep[local_index]:
                detail["selected"] = False
                detail["reason"] = "translation consensus rejected"
        candidates = [candidate for candidate, keep in zip(candidates, translation_keep) if keep]
        filter_summary["translation_retained_count"] = len(candidates)
        if len(candidates) < 2:
            reason = "translation consensus retained fewer than 2 candidates"
            print(f"  skip {query_name} ({reason})")
            filter_summary["failure_reason"] = reason
            if args.pose_details:
                _save_pose_details(args.output_dir, query_name, pair_details, filter_summary)
            continue

        # 运动平均求解 query 的 camera-to-world 位姿。
        poses_db_c2w = [candidate["pose_db_c2w"] for candidate in candidates]
        poses_q2d = [candidate["pose_q2d"] for candidate in candidates]
        try:
            query_c2w = visloc.motion_averaging(poses_db_c2w, poses_q2d)
            query_w2c = np.linalg.inv(query_c2w)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            filter_summary["failure_reason"] = f"motion averaging failed: {exc}"
            print(f"  skip {query_name} ({filter_summary['failure_reason']})")
            if args.pose_details:
                _save_pose_details(args.output_dir, query_name, pair_details, filter_summary)
            continue

        results.append({
            "name": query_name,
            "c2w": query_c2w,
            "w2c": query_w2c,
            "top_names": [db_names[index] for index in order],
            "selected_names": [candidate["db_name"] for candidate in candidates],
        })
        print(f"  {query_name}: {accepted_count} accepted, "
              f"{len(candidates)} used for motion averaging")
        if args.query_image is not None:
            print(f"Estimated pose (camera-to-world):\n{query_c2w}")
            print(f"Estimated pose (world-to-camera):\n{query_w2c}")
        if args.pose_details:
            _save_pose_details(args.output_dir, query_name, pair_details,
                               filter_summary, query_c2w, query_w2c)

    if not results:
        print("No query localized, aborting.")
        return

    if args.model == "reloc3rplus" or args.query_image is None:
        pose_path = os.path.join(args.output_dir, "query_poses.txt")
        _write_pose_file(pose_path, results)
        print(f"Poses saved to {pose_path}")

    errors = []
    for result in results:
        query_name = result["name"]
        if query_name not in query_gt:
            continue
        gt_c2w = np.linalg.inv(query_gt[query_name])
        translation_error = float(np.linalg.norm(result["c2w"][:3, 3] - gt_c2w[:3, 3]))
        rotation_error = _rotation_error_deg(result["c2w"][:3, :3], gt_c2w[:3, :3])
        errors.append((query_name, translation_error, rotation_error, result["top_names"][0]))
    if not errors:
        print("Ground-truth pose unavailable; localization completed without pose-error evaluation.")
        return

    translation_errors = np.asarray([item[1] for item in errors])
    rotation_errors = np.asarray([item[2] for item in errors])
    report = [
        f"Visual localization evaluation ({args.model})",
        "=" * 70,
        f"Number of localized queries: {len(results)}",
        "",
        "Per-query errors (camera-center distance / rotation):",
    ]
    report.extend(
        f"{name:20s}  t={terr:8.4f} m  r={rerr:7.3f} deg  top1={top1}"
        for name, terr, rerr, top1 in errors)
    report.extend([
        "",
        "Aggregate metrics:",
        f"  translation error: mean {np.mean(translation_errors):.4f} m, "
        f"median {np.median(translation_errors):.4f} m, max {np.max(translation_errors):.4f} m",
        f"  rotation error   : mean {np.mean(rotation_errors):.4f} deg, "
        f"median {np.median(rotation_errors):.4f} deg, max {np.max(rotation_errors):.4f} deg",
    ])
    if args.model == "reloc3r":
        report.append("  recall @ (t <= T m AND r <= R deg):")
        for translation_threshold, rotation_threshold in (
                (0.25, 2.0), (0.25, 5.0), (0.5, 5.0),
                (0.5, 10.0), (1.0, 10.0), (5.0, 30.0)):
            localized = np.sum(
                (translation_errors <= translation_threshold)
                & (rotation_errors <= rotation_threshold))
            report.append(
                f"    ({translation_threshold:5.2f} m, {rotation_threshold:5.1f} deg): "
                f"{localized / len(errors):.4f} ({localized}/{len(errors)})")
    report_text = "\n".join(report)
    print("\n" + report_text)
    Path(args.output_dir, "results.txt").write_text(report_text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
