"""Reloc3r 运动平均前的旋转和平移几何一致性筛选。"""

import numpy as np


def rotation_consensus(rotations, threshold_deg=20.0):
    """返回候选旋转两两距离、medoid 索引和内点掩码。"""
    rotations = np.asarray(rotations, dtype=np.float64)
    # 格式检查
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError('Expected candidate rotations with shape (N, 3, 3).')
    if len(rotations) == 0 or not np.isfinite(rotations).all():
        raise ValueError('Candidate rotations are empty or contain NaN/Inf.')

    distances = np.zeros((len(rotations), len(rotations)), dtype=np.float64)
    for i in range(len(rotations)):
        for j in range(i + 1, len(rotations)):
            relative = rotations[i].T @ rotations[j]
            cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
            angle_deg = np.degrees(np.arccos(cosine))
            distances[i, j] = distances[j, i] = angle_deg

    medoid_idx = int(np.argmin(distances.sum(axis=1)))
    inlier_mask = distances[medoid_idx] <= float(threshold_deg)
    return distances, medoid_idx, inlier_mask


def translation_ray_consensus(centers, directions, candidate_names,
                              parallel_threshold_deg=5.0):
    """根据候选 query 半射线的两两距离筛除平移方向异常项。"""
    centers = np.asarray(centers, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    count = len(centers)
    # 格式检查
    if centers.shape != (count, 3) or directions.shape != (count, 3):
        raise ValueError('Ray centers and directions must have shape (N, 3).')
    if len(candidate_names) != count:
        raise ValueError('Ray candidate names must match the candidate count.')
    if not np.isfinite(centers).all() or not np.isfinite(directions).all():
        raise ValueError('Ray centers or directions contain NaN/Inf.')
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError('Ray direction has near-zero length.')
    directions = directions / norms[:, None]

    distances = np.full((count, count), np.nan, dtype=np.float64)
    angles = np.full((count, count), np.nan, dtype=np.float64)
    skipped_pairs = []
    for i in range(count):
        for j in range(i + 1, count):
            dot = float(np.clip(np.dot(directions[i], directions[j]), -1.0, 1.0))
            angle_deg = float(np.degrees(np.arccos(np.clip(abs(dot), 0.0, 1.0))))
            angles[i, j] = angles[j, i] = angle_deg
            if angle_deg < parallel_threshold_deg:
                skipped_pairs.append((i, j, angle_deg))
                continue

            # 求两条半射线在参数非负约束下的最短距离。
            offset = centers[i] - centers[j]
            direction_dot = float(np.clip(
                np.dot(directions[i], directions[j]), -1.0, 1.0))
            # 对 f=||offset+s*di-t*dj||^2 求导可得：
            # s-b*t=-di·offset，-b*s+t=dj·offset，因此 rhs_j 必须为正号。
            rhs_i = -float(np.dot(directions[i], offset))
            rhs_j = float(np.dot(directions[j], offset))
            denominator = 1.0 - direction_dot * direction_dot
            parameters = [(0.0, 0.0)]
            if denominator > 1e-12:
                first = (rhs_i + direction_dot * rhs_j) / denominator
                second = (rhs_j + direction_dot * rhs_i) / denominator
                if first >= -1e-12 and second >= -1e-12:
                    parameters.append((max(0.0, first), max(0.0, second)))
            parameters.append((0.0, max(0.0, rhs_j)))
            parameters.append((max(0.0, rhs_i), 0.0))
            distances[i, j] = distances[j, i] = min(
                np.linalg.norm(offset + first * directions[i] - second * directions[j])
                for first, second in parameters)

    min_comparisons = max(2, int(np.ceil(0.5 * (count - 1))))
    scores = np.full(count, np.nan, dtype=np.float64)
    valid_counts = np.zeros(count, dtype=np.int32)
    for i in range(count):
        valid = np.isfinite(distances[i])
        valid_counts[i] = int(valid.sum())
        if valid_counts[i] >= min_comparisons:
            scores[i] = float(np.median(distances[i, valid]))

    score_valid = np.isfinite(scores)
    inlier_mask = np.ones(count, dtype=bool)
    median_score = mad = threshold = float('nan')
    outlier_indices = []
    if int(score_valid.sum()) >= 3:
        median_score = float(np.median(scores[score_valid]))
        mad = float(np.median(np.abs(scores[score_valid] - median_score)))
        sigma = 1.4826 * mad
        threshold = max(2.0 * median_score, median_score + 4.0 * sigma)
        inlier_mask[score_valid] = scores[score_valid] <= threshold
        outlier_indices = np.flatnonzero(~inlier_mask).tolist()
        min_remaining = max(2, int(np.ceil(0.3 * count)))
        if count - len(outlier_indices) < min_remaining:
            inlier_mask[:] = True
            outlier_indices = []
    else:
        sigma = float('nan')

    details = {
        'angles': angles,
        'distances': distances,
        'skipped_pairs': skipped_pairs,
        'valid_counts': valid_counts,
        'scores': scores,
        'min_comparisons': min_comparisons,
        'median': median_score,
        'mad': mad,
        'sigma': sigma,
        'threshold': threshold,
        'outlier_indices': outlier_indices,
    }
    return inlier_mask, details
