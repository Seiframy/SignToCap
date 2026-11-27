"""Compare paired, frame-aligned COCO-WholeBody tracks and pinned Uni-Sign inputs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from phase5_compare import paired_records, tracks_for

def percentile(values, q):
    return float(np.percentile(values, q)) if values.size else None


def paired_joints(fresh, publisher):
    """Compare corresponding [frames,joints,x/y/confidence] tensors in their own units."""
    if fresh.shape != publisher.shape:
        raise ValueError("Paired landmarks must be frame and joint aligned")
    a, b = fresh[..., 2] > .3, publisher[..., 2] > .3
    both = a & b
    error = np.linalg.norm(fresh[..., :2] - publisher[..., :2], axis=-1)[both]
    return {"joint_pairs": int(both.sum()), "observations": int(a.size),
            "fresh_masked": int((~a).sum()), "publisher_masked": int((~b).sum()),
            "mask_disagreements": int((a ^ b).sum()), "xy_distance_p50": percentile(error, 50),
            "xy_distance_p95": percentile(error, 95)}


def shoulder_steps(points, scores):
    centers = points[:, 0, [5, 6], :].mean(axis=1)
    good = (scores[:, 0, [5, 6]] > .3).all(axis=1)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=-1)[good[:-1] & good[1:]]
    return {"observed_steps": len(steps), "p95": percentile(steps, 95), "max": percentile(steps, 100)}


def fingertip_path(points, scores, fps, sampled_fps=6):
    """Compare chord and full path over identical intervals with every fingertip observation valid."""
    if fps is None or not np.isfinite(fps) or fps < sampled_fps:
        raise ValueError("Verified source FPS at or above sample rate required")
    grid = (np.arange(int(np.ceil(len(points) * sampled_fps / fps))) * fps / sampled_fps).astype(int)
    tips = [95, 99, 103, 107, 111, 116, 120, 124, 128, 132]
    points, valid = points[:, 0, tips], scores[:, 0, tips] > .3
    arc, chord, count = 0., 0., 0
    for start, end in zip(grid, grid[1:]):
        okay = valid[start:end + 1].all(axis=0)
        segment = points[start:end + 1, okay]
        count += int(okay.sum())
        chord += float(np.linalg.norm(segment[-1] - segment[0], axis=-1).sum())
        arc += float(np.linalg.norm(np.diff(segment, axis=0), axis=-1).sum())
    return {"target_fps": sampled_fps, "grid_frames": len(grid), "valid_tip_intervals": count,
            "native_path_length": arc, "sampled_path_length": chord,
            "path_fraction": chord / arc if arc > 0 else None}


def compare(fresh, publisher, load_parts):
    points, scores, fps = fresh
    pub_points, pub_scores, pub_fps = publisher
    if points.shape != pub_points.shape or (pub_fps is not None and not np.isclose(fps, pub_fps)):
        raise ValueError("Expected matching frame counts and cadence for the paired sources")
    fresh_xyc = np.concatenate((points[:, 0], scores[:, 0, :, None]), axis=-1)
    pub_xyc = np.concatenate((pub_points[:, 0], pub_scores[:, 0, :, None]), axis=-1)
    regions = {"body": [0, *range(3, 11)], "left": list(range(91, 112)), "right": list(range(112, 133)),
               "fingertips": [95, 99, 103, 107, 111, 116, 120, 124, 128, 132],
               "face_all": [*range(23, 40, 2), *range(83, 91), 53]}
    raw = {name: paired_joints(fresh_xyc[:, joints], pub_xyc[:, joints]) for name, joints in regions.items()}
    # Full native sequences above the model cap still contribute raw quality observations.
    # Leave their model-space measurements absent to avoid inventing a sampling policy.
    normalized = None
    if len(points) <= 256:
        a = load_parts(points, scores, force_ok=True)
        b = load_parts(pub_points, pub_scores, force_ok=True)
        normalized = {key: paired_joints(np.asarray(a[key]), np.asarray(b[key])) for key in a}
    return {"frames": len(points), "source_fps": fps, "raw": raw, "model_space": normalized,
            "missing_signer_frames": {"fresh": int((scores.max(axis=(1, 2)) <= 0).sum()),
                                      "publisher": int((pub_scores.max(axis=(1, 2)) <= 0).sum())},
            "shoulder_midpoint_step": {"fresh": shoulder_steps(points, scores),
                                       "publisher": shoulder_steps(pub_points, pub_scores)},
            "fresh_fingertip_motion": fingertip_path(points, scores, fps)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Existing pose_audit.py output with paired manifests")
    parser.add_argument("--upstream", type=Path, required=True, help="Staged pinned Uni-Sign checkout")
    parser.add_argument("--split", choices=("diagnostic", "heldout"), default="diagnostic")
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream.resolve(strict=True)))
    from datasets import load_part_kp

    for fresh, publisher, record in paired_records(args.directory, args.split):
        tracks, fps = tracks_for(args.directory, fresh, publisher, record)
        stats = compare((*tracks["fresh"], fps), (*tracks["publisher"], fps), load_part_kp)
        print(json.dumps(dict(id=fresh["id"], split=args.split, **stats), allow_nan=False))


if __name__ == "__main__":
    main()
