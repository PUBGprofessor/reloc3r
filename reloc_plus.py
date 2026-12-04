"""使用 Reloc3r+ 分类头进行整套 map/query 数据集的视觉定位。

流程与 ``reloc.py`` 相同：先使用 HLoc 导出的全局描述子检索数据库图片，再对
query 与 top-K 数据库图片做相对位姿推理。Reloc3r+ 的分类头先负责共视歧义
判断并按置信度筛选候选，随后继续执行 Reloc3r 的旋转一致性和平移射线一致性
筛选，最后调用运动平均得到 query 的绝对位姿。

运行示例（conda 环境 dl）：
    conda activate dl
    python reloc_plus.py --map_dir <map> --query_dir <query> \
        --checkpoint checkpoints/reloc3rplus/classifier-5epoch.pth
"""

import argparse
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from reloc import (load_netvlad_h5, read_colmap_images_txt,
                   resolve_image_path, rotation_error_deg)
from reloc3r.reloc3r_plus import Reloc3rPlus
from reloc3r.reloc3r_visloc import Reloc3rVisloc
from reloc3r.utils.image import load_images
from reloc3r.utils.pose_consensus import (rotation_consensus,
                                          translation_ray_consensus)


DEFAULT_CHECKPOINT = (Path(__file__).resolve().parent / "checkpoints" /
                      "reloc3rplus" / "classifier-5epoch.pth")


def _resolve_img_reso(img_reso=None, resolution=None):
    """兼容旧的宽高参数，并转换为 wild_relpose 的长边缩放尺寸。"""
    if resolution is not None:
        if len(resolution) != 2:
            raise ValueError("resolution 必须包含 WIDTH HEIGHT")
        width, height = (int(resolution[0]), int(resolution[1]))
        if width < height or height <= 0 or width % 16 or height % 16:
            raise ValueError("resolution 须为宽>=高且宽高均为16的倍数")
        return width
    size = 512 if img_reso is None else int(img_reso)
    if size <= 0:
        raise ValueError("img_reso 必须为正数")
    return size


def load_relpose_view(image_path, device, img_reso=512):
    """用 wild_relpose 的缩放和中心裁剪读取图片，并正确适配竖屏张量布局。

    竖图只交换张量的高宽轴，不补边、不拉伸；true_shape 保持裁剪后的竖屏
    尺寸，让 Reloc3r 的 PatchEmbed 和 pose head 按原方向转换特征。
    """
    view = load_images([str(image_path)], size=int(img_reso), verbose=False)[0]
    height, width = map(int, view["true_shape"][0])
    if width < height:
        view["img"] = view["img"].swapaxes(-1, -2)
    return {
        "img": view["img"].to(device, non_blocking=True),
        "true_shape": torch.as_tensor(view["true_shape"], device=device),
    }


def _normalise_relative_pose(pose):
    """保留相对位姿旋转，并把无尺度平移变成单位方向。"""
    pose = np.asarray(pose, dtype=np.float64).copy()
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("网络输出的相对位姿不是有限的 4x4 矩阵")
    norm = float(np.linalg.norm(pose[:3, 3]))
    if norm <= 1e-8:
        raise ValueError("网络输出的相对平移接近零，无法进行运动平均")
    pose[:3, 3] /= norm
    return pose


def _save_pose_details(output_dir, query_name, details, final_c2w=None,
                       final_w2c=None, filter_summary=None):
    """保存每个 query 的检索置信度、筛选状态和最终位姿，便于排查阈值。"""
    details_dir = Path(output_dir) / "pose_details"
    details_dir.mkdir(parents=True, exist_ok=True)
    safe_name = query_name.replace("\\", "_").replace("/", "_")
    serializable = []
    for detail in details:
        item = dict(detail)
        item["pose_q2d"] = item["pose_q2d"].tolist() if item.get("pose_q2d") is not None else None
        serializable.append(item)
    payload = {"query_image": query_name, "candidates": serializable}
    if final_c2w is not None:
        payload["camera_to_world"] = np.asarray(final_c2w).tolist()
    if final_w2c is not None:
        payload["world_to_camera"] = np.asarray(final_w2c).tolist()
    if filter_summary is not None:
        payload["filter_summary"] = filter_summary
    (details_dir / f"{safe_name}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_pose_file(path, results):
    """按照 COLMAP images.txt 的四元数顺序保存估计的 world-to-camera 位姿。"""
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


def _parse_img_reso(args, parser):
    """把命令行输入统一为 wild_relpose 的长边缩放尺寸。"""
    try:
        return _resolve_img_reso(args.img_reso, args.resolution)
    except ValueError as exc:
        parser.error(str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reloc3r+ visual localization")
    parser.add_argument("--map_dir", "--map-dir", type=str,
                        default=r"D:\Datasets\Indoor_map_51")
    parser.add_argument("--query_dir", "--query-dir", type=str,
                        default=r"D:\Datasets\Indoor_query_38_38")
    parser.add_argument("--output_dir", "--output-dir", type=str,
                        default=str(Path(__file__).resolve().parent / "output" / "Indoor127_reloc3r_plus_wildcrop_t0.7_top5"),
                        help="输出目录，保存 query_poses.txt 和每个 query 的 pose_details")
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT),
                        help="Reloc3r+ 分类头 checkpoint")
    parser.add_argument("--pretrained", type=str,
                        help="可覆盖 checkpoint 中记录的 Reloc3r 基础模型路径或 ID")
    parser.add_argument("--img_reso", "--img-reso", type=int, default=512,
                        help="按 wild_relpose 的长边缩放尺寸，默认512")
    parser.add_argument("--resolution", nargs=2, type=int, default=None,
                        metavar=("WIDTH", "HEIGHT"),
                        help="兼容旧参数；WIDTH 用作缩放长边，图像比例按原图处理")
    parser.add_argument("--topk", type=int, default=5,
                        help="每个 query 的数据库候选数")
    parser.add_argument("--threshold", type=float, default=0.7,
                        help="分类头匹配置信度阈值")
    parser.add_argument("--rotation_threshold_deg", type=float, default=15.0,
                        help="旋转 medoid 一致性筛选阈值（度）")
    parser.add_argument("--rotation_consensus", dest="rotation_consensus",
                        action="store_true", default=True,
                        help="启用旋转一致性筛选（默认启用）")
    parser.add_argument("--no_rotation_consensus", dest="rotation_consensus",
                        action="store_false", help="关闭旋转一致性筛选")
    parser.add_argument("--translation_parallel_threshold_deg", type=float, default=5.0,
                        help="平移射线夹角小于该阈值时跳过距离计算（度）")
    parser.add_argument("--translation_consensus", dest="translation_consensus",
                        action="store_true", default=True,
                        help="启用平移射线一致性筛选（默认启用）")
    parser.add_argument("--no_translation_consensus", dest="translation_consensus",
                        action="store_false", help="关闭平移射线一致性筛选")
    parser.add_argument("--query_image", "--query-image", type=str, nargs="+", default=None,
                        help="只定位指定的 query 图片名")
    parser.add_argument("--pose_details", "--pose-details", action="store_true",
                        help="保存每个候选的置信度、筛选状态和相对位姿")
    parser.add_argument("--amp", type=int, default=0, choices=[0, 1],
                        help="CUDA 上对冻结主干启用 AMP")
    args = parser.parse_args(argv)
    # 参数合法检查
    if args.topk <= 0:
        parser.error("topk 必须为正数")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("threshold 必须在 [0, 1] 内")
    if not np.isfinite(args.rotation_threshold_deg) or args.rotation_threshold_deg < 0:
        parser.error("rotation_threshold_deg 必须为非负有限数")
    if (not np.isfinite(args.translation_parallel_threshold_deg)
            or not 0.0 <= args.translation_parallel_threshold_deg <= 90.0):
        parser.error("translation_parallel_threshold_deg 必须在 [0, 90] 内")
    img_reso = _parse_img_reso(args, parser)

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    map_images_dir = os.path.join(args.map_dir, "images")
    query_images_dir = os.path.join(args.query_dir, "images")
    map_pose_path = os.path.join(args.map_dir, "sparse", "0", "images.txt")
    query_pose_path = os.path.join(args.query_dir, "sparse", "0", "images.txt")
    if not os.path.isfile(map_pose_path):
        raise FileNotFoundError(f"缺少数据库 COLMAP 位姿文件：{map_pose_path}")
    print("Loading COLMAP database poses...")
    map_gt = read_colmap_images_txt(map_pose_path)
    query_gt = read_colmap_images_txt(query_pose_path) if os.path.isfile(query_pose_path) else {}
    print(f"  map images: {len(map_gt)}, query GT images: {len(query_gt)}")

    # HLoc 导出的描述子文件同时兼容 NetVLAD 和 Megaloc 的 group 结构。
    print("Loading Megaloc global descriptors...")
    db_names, db_descs_all = load_netvlad_h5(
        os.path.join(args.map_dir, "hloc_outputs", "global-feats-megaloc.h5"))
    q_names, q_descs = load_netvlad_h5(
        os.path.join(args.query_dir, "hloc_outputs", "global-feats-megaloc.h5"))
    keep = [index for index, name in enumerate(db_names) if name in map_gt]
    db_names = [db_names[index] for index in keep]
    db_descs = db_descs_all[keep]
    if not db_names:
        raise ValueError("没有同时拥有描述子和 COLMAP 位姿的数据库图片")
    print(f"  usable db images: {len(db_names)}; query descriptors: {len(q_names)}")

    if args.query_image is not None:
        missing = sorted(set(args.query_image) - set(q_names))
        if missing:
            raise ValueError("Query images not found in descriptors: " + ", ".join(missing))

    print("Loading Reloc3r+ model...")
    model = Reloc3rPlus.from_classifier_checkpoint(
        args.checkpoint, args.pretrained).to(device).eval()
    visloc = Reloc3rVisloc()

    # 缓存按原始 Reloc3r 逻辑预处理后的 CPU 图片张量。
    image_cache = OrderedDict()
    image_cache_limit = 128

    def get_image(path):
        path = str(path)
        if path in image_cache:
            cached = image_cache.pop(path)
            image_cache[path] = cached
        else:
            cached = load_images([path], size=img_reso, verbose=False)[0]
            height, width = map(int, cached["true_shape"][0])
            if width < height:
                # 对于竖屏图片，Reloc3r 的 PatchEmbed 和 pose head 需要按原始竖屏布局处理特征。
                # 与 BaseStereoViewDataset.transpose_to_landscape 一致，仅转置布局。
                cached["img"] = cached["img"].swapaxes(-1, -2)
            cached = {"img": cached["img"], "true_shape": cached["true_shape"]}
            image_cache[path] = cached
            # 数据集图片很多，限制缓存避免完整定位时把全部图像张量留在内存。
            if len(image_cache) > image_cache_limit:
                image_cache.popitem(last=False)
        return {key: value.to(device, non_blocking=True) if torch.is_tensor(value)
                else torch.as_tensor(value, device=device) for key, value in cached.items()}

    results = []
    query_items = [(index, name) for index, name in enumerate(q_names)
                   if args.query_image is None or name in args.query_image]

    # 对每张图片进行位姿估计
    for qi, query_name in tqdm(query_items, desc="Localizing"):
        query_path = resolve_image_path(args.query_dir, query_images_dir, query_name)
        if not os.path.isfile(query_path):
            print(f"  skip {query_name} (no image file)")
            continue
        query_view = get_image(query_path)

        # 全局描述子只负责给出 top-K，最终保留由分类头的共视置信度决定。
        similarities = db_descs @ q_descs[qi]
        order = np.argsort(-similarities)[:args.topk]
        poses_db_c2w, poses_q2d, selected_names = [], [], []
        pair_details = []
        for db_index in order:
            db_name = db_names[db_index]
            db_path = resolve_image_path(args.map_dir, map_images_dir, db_name)
            if not os.path.isfile(db_path):
                pair_details.append({
                    "db_name": db_name, "retrieval_similarity": float(similarities[db_index]),
                    "confidence": None, "confidence_selected": False,
                    "rotation_selected": False, "translation_selected": False,
                    "selected": False, "reason": "no image file", "pose_q2d": None})
                continue

            db_view = get_image(db_path)
            # view1=db、view2=query，所以 pose2 正是 query -> database。
            with torch.autocast(device_type=device.type,
                                enabled=bool(args.amp and device.type == "cuda")):
                prediction = model.predict_matches(
                    db_view, query_view, threshold=args.threshold, return_pose=True)
            confidence = float(prediction["match_score"][0].detach().cpu())
            detail = {
                "db_name": db_name,
                "retrieval_similarity": float(similarities[db_index]),
                "confidence": confidence,
                "confidence_selected": False,
                "rotation_selected": False,
                "translation_selected": False,
                "selected": False,
                "reason": "below threshold",
                "pose_q2d": None,
            }
            # 先按置信度筛选，再验证 pose，避免错误候选参与运动平均。
            if confidence > args.threshold:
                try:
                    pose_q2d = _normalise_relative_pose(
                        prediction["pose2"]["pose"][0].detach().cpu().numpy())
                except ValueError as exc:
                    detail["reason"] = str(exc)
                else:
                    detail["confidence_selected"] = True
                    detail["rotation_selected"] = None
                    detail["translation_selected"] = None
                    detail["selected"] = True
                    detail["reason"] = "confidence accepted"
                    detail["pose_q2d"] = pose_q2d
                    poses_db_c2w.append(np.linalg.inv(map_gt[db_name]))
                    poses_q2d.append(pose_q2d)
                    selected_names.append(db_name)
            pair_details.append(detail)

        accepted_count = len(poses_q2d)
        print(f"  {query_name}: {accepted_count}/{len(order)} candidates over threshold")
        filter_summary = {
            "confidence_threshold": float(args.threshold),
            "confidence_candidate_count": int(accepted_count),
            "rotation_consensus": bool(args.rotation_consensus),
            "rotation_threshold_deg": float(args.rotation_threshold_deg),
            "rotation_medoid": None,
            "rotation_retained_count": 0,
            "translation_consensus": bool(args.translation_consensus),
            "translation_parallel_threshold_deg": float(
                args.translation_parallel_threshold_deg),
            "translation_retained_count": 0,
        }
        # 超过阈值的候选数不足 2 个，无法进行几何一致性筛选和运动平均。
        if accepted_count < 2:
            print(f"  skip {query_name} (motion averaging requires at least 2 accepted candidates)")
            if args.pose_details:
                _save_pose_details(args.output_dir, query_name, pair_details,
                                   filter_summary=filter_summary)
            continue

        # 第一步：对已经通过视觉歧义分类的候选做旋转 medoid 一致性筛选。
        candidate_detail_indices = [
            index for index, detail in enumerate(pair_details)
            if detail["confidence_selected"]
        ]
        # candidate_rotations 是 query -> database 的旋转矩阵，供旋转一致性计算。
        candidate_rotations = np.asarray([
            (pose_db @ pose_q)[:3, :3]
            for pose_db, pose_q in zip(poses_db_c2w, poses_q2d)
        ], dtype=np.float64)
        rotation_keep = np.ones(accepted_count, dtype=bool)
        rotation_distances = None
        rotation_medoid_idx = None
        if args.rotation_consensus:
            try:
                rotation_distances, rotation_medoid_idx, rotation_keep = rotation_consensus(
                    candidate_rotations, threshold_deg=args.rotation_threshold_deg)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                failure_reason = f"rotation consensus failed: {exc}"
                print(f"  skip {query_name} ({failure_reason})")
                filter_summary["failure_reason"] = failure_reason
                if args.pose_details:
                    _save_pose_details(args.output_dir, query_name, pair_details,
                                       filter_summary=filter_summary)
                continue
            filter_summary["rotation_medoid"] = selected_names[rotation_medoid_idx]

        for local_index, detail_index in enumerate(candidate_detail_indices):
            detail = pair_details[detail_index]
            detail["rotation_selected"] = bool(rotation_keep[local_index])
            detail["rotation_error_deg"] = (
                float(rotation_distances[rotation_medoid_idx, local_index])
                if rotation_distances is not None else None
            )
            if not rotation_keep[local_index]:
                detail["selected"] = False
                detail["reason"] = "rotation consensus rejected"
            elif not args.rotation_consensus:
                detail["reason"] = "confidence accepted; rotation consensus disabled"

        poses_db_c2w = [pose for pose, keep in zip(poses_db_c2w, rotation_keep) if keep]
        poses_q2d = [pose for pose, keep in zip(poses_q2d, rotation_keep) if keep]
        selected_names = [name for name, keep in zip(selected_names, rotation_keep) if keep]
        candidate_detail_indices = [
            index for index, keep in zip(candidate_detail_indices, rotation_keep) if keep
        ]
        rotation_retained_count = len(poses_q2d)
        filter_summary["rotation_retained_count"] = int(rotation_retained_count)
        print(f"  {query_name}: rotation consistency "
              f"{rotation_retained_count}/{accepted_count} candidates retained")
        if rotation_retained_count < 2:
            failure_reason = "rotation consensus retained fewer than 2 candidates"
            print(f"  skip {query_name} ({failure_reason})")
            filter_summary["failure_reason"] = failure_reason
            if args.pose_details:
                _save_pose_details(args.output_dir, query_name, pair_details,
                                   filter_summary=filter_summary)
            continue

        # 第二步：对旋转筛选后的候选做平移射线一致性筛选。
        translation_keep = np.ones(rotation_retained_count, dtype=bool)
        translation_details = None
        if args.translation_consensus:
            ray_centers = np.asarray([pose_db[:3, 3] for pose_db in poses_db_c2w],
                                     dtype=np.float64)
            ray_directions = np.asarray([
                pose_db[:3, :3] @ pose_q[:3, 3]
                for pose_db, pose_q in zip(poses_db_c2w, poses_q2d)
            ], dtype=np.float64)
            try:
                translation_keep, translation_details = translation_ray_consensus(
                    ray_centers, ray_directions, selected_names,
                    parallel_threshold_deg=args.translation_parallel_threshold_deg)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                failure_reason = f"translation consensus failed: {exc}"
                print(f"  skip {query_name} ({failure_reason})")
                filter_summary["failure_reason"] = failure_reason
                if args.pose_details:
                    _save_pose_details(args.output_dir, query_name, pair_details,
                                       filter_summary=filter_summary)
                continue

            def _finite_or_none(value):
                return float(value) if np.isfinite(value) else None

            filter_summary["translation_statistics"] = {
                "median": _finite_or_none(translation_details["median"]),
                "mad": _finite_or_none(translation_details["mad"]),
                "sigma": _finite_or_none(translation_details["sigma"]),
                "threshold": _finite_or_none(translation_details["threshold"]),
                "outlier_indices": [int(index) for index in
                                     translation_details["outlier_indices"]],
            }

        for local_index, detail_index in enumerate(candidate_detail_indices):
            detail = pair_details[detail_index]
            detail["translation_selected"] = bool(translation_keep[local_index])
            if not translation_keep[local_index]:
                detail["selected"] = False
                detail["reason"] = "translation consensus rejected"
            elif not args.translation_consensus:
                detail["reason"] = "rotation accepted; translation consensus disabled"

        poses_db_c2w = [pose for pose, keep in zip(poses_db_c2w, translation_keep) if keep]
        poses_q2d = [pose for pose, keep in zip(poses_q2d, translation_keep) if keep]
        selected_names = [name for name, keep in zip(selected_names, translation_keep) if keep]
        filter_summary["translation_retained_count"] = int(len(poses_q2d))
        print(f"  {query_name}: translation consistency "
              f"{len(poses_q2d)}/{rotation_retained_count} candidates retained")
        if len(poses_q2d) < 2:
            failure_reason = "translation consensus retained fewer than 2 candidates"
            print(f"  skip {query_name} ({failure_reason})")
            filter_summary["failure_reason"] = failure_reason
            if args.pose_details:
                _save_pose_details(args.output_dir, query_name, pair_details,
                                   filter_summary=filter_summary)
            continue

        try:
            # 两级一致性筛选后，对剩余候选执行原 Reloc3r 运动平均。
            query_c2w = visloc.motion_averaging(poses_db_c2w, poses_q2d)
            query_w2c = np.linalg.inv(query_c2w)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            print(f"  skip {query_name} (motion averaging failed: {exc})")
            filter_summary["failure_reason"] = f"motion averaging failed: {exc}"
            if args.pose_details:
                _save_pose_details(args.output_dir, query_name, pair_details,
                                   filter_summary=filter_summary)
            continue

        results.append({
            "name": query_name,
            "c2w": query_c2w,
            "w2c": query_w2c,
            "top_names": [db_names[index] for index in order],
            "top_sims": similarities[order],
            "selected_names": selected_names,
            "pair_details": pair_details,
        })
        if args.query_image is not None:
            print(f"\nQuery image: {query_name}")
            print("Estimated pose (camera-to-world):\n", query_c2w)
            print("Estimated pose (world-to-camera):\n", query_w2c)
        if args.pose_details:
            _save_pose_details(args.output_dir, query_name, pair_details,
                               query_c2w, query_w2c, filter_summary)

    if not results:
        print("No query localized, aborting.")
        return

    pose_path = os.path.join(args.output_dir, "query_poses.txt")
    _write_pose_file(pose_path, results)
    print(f"Poses saved to {pose_path}")

    # 有 query COLMAP 真值时沿用 reloc.py 的误差统计；没有真值也可正常输出定位结果。
    errors = []
    for result in results:
        if result["name"] not in query_gt:
            continue
        gt_c2w = np.linalg.inv(query_gt[result["name"]])
        translation_error = float(np.linalg.norm(result["c2w"][:3, 3] - gt_c2w[:3, 3]))
        rotation_error = rotation_error_deg(result["c2w"][:3, :3], gt_c2w[:3, :3])
        errors.append((result["name"], translation_error, rotation_error,
                       result["top_names"][0]))
    if not errors:
        print("Ground-truth pose unavailable; localization completed without pose-error evaluation.")
        return

    translation_errors = np.asarray([item[1] for item in errors])
    rotation_errors = np.asarray([item[2] for item in errors])
    summary = [
        "Visual localization evaluation (Reloc3r+)",
        "=" * 70,
        f"Number of localized queries: {len(results)}",
        "",
        "Per-query errors (camera-center distance / rotation):",
    ]
    summary.extend(f"{name:20s}  t={terr:8.4f} m  r={rerr:7.3f} deg  top1={top1}"
                   for name, terr, rerr, top1 in errors)
    summary.extend([
        "",
        "Aggregate metrics:",
        f"  translation error: mean {np.mean(translation_errors):.4f} m, "
        f"median {np.median(translation_errors):.4f} m, max {np.max(translation_errors):.4f} m",
        f"  rotation error   : mean {np.mean(rotation_errors):.4f} deg, "
        f"median {np.median(rotation_errors):.4f} deg, max {np.max(rotation_errors):.4f} deg",
    ])
    report = "\n".join(summary)
    print("\n" + report)
    Path(args.output_dir, "results.txt").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
