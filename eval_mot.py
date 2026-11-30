"""Evaluate tracking output against MOT17 ground truth (MOTA, IDF1, ID switches).

Ground truth rows: frame,id,x,y,w,h,conf_flag,class,visibility,...
Only rows with conf_flag == 1 and class == 1 (pedestrian) are scored, as in the MOT17 protocol.
Predictions: frame,id,x,y,w,h,conf,-1,-1,-1 (the format written by track_video.py).
"""
import argparse

import motmetrics as mm
import numpy as np
import pandas as pd

# motmetrics 1.4 still calls np.asfarray, which NumPy 2 removed. Provide the equivalent.
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)


def load_gt(path: str, min_visibility: float) -> pd.DataFrame:
    df = pd.read_csv(path, header=None)
    return df[(df[6] == 1) & (df[7] == 1) & (df[8] >= min_visibility)]


def load_pred(path: str) -> pd.DataFrame:
    return pd.read_csv(path, header=None)


def evaluate(gt: pd.DataFrame, pred: pd.DataFrame, name: str) -> pd.DataFrame:
    acc = mm.MOTAccumulator(auto_id=True)
    gt_by_frame = {f: g for f, g in gt.groupby(0)}
    pred_by_frame = {f: p for f, p in pred.groupby(0)}

    for frame in sorted(set(gt_by_frame) | set(pred_by_frame)):
        g = gt_by_frame.get(frame)
        p = pred_by_frame.get(frame)
        gt_ids = g[1].tolist() if g is not None else []
        gt_boxes = g[[2, 3, 4, 5]].to_numpy(dtype=float) if g is not None else np.empty((0, 4))
        tr_ids = p[1].tolist() if p is not None else []
        tr_boxes = p[[2, 3, 4, 5]].to_numpy(dtype=float) if p is not None else np.empty((0, 4))
        dists = mm.distances.iou_matrix(gt_boxes, tr_boxes, max_iou=0.5)
        acc.update(gt_ids, tr_ids, dists)

    mh = mm.metrics.create()
    return mh.compute(
        acc,
        metrics=[
            "num_frames", "num_objects", "num_detections", "num_false_positives", "num_misses",
            "num_switches", "mota", "motp", "idf1", "mostly_tracked", "mostly_lost",
        ],
        name=name,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, help="path to gt/gt.txt")
    parser.add_argument("--pred", required=True, help="tracker output in MOT format")
    parser.add_argument("--min-visibility", type=float, default=0.0)
    parser.add_argument("--name", default="sequence")
    args = parser.parse_args()

    gt = load_gt(args.gt, args.min_visibility)
    pred = load_pred(args.pred)
    summary = evaluate(gt, pred, args.name)
    pd.set_option("display.width", 200)
    print(mm.io.render_summary(summary, formatters=mm.metrics.create().formatters, namemap=mm.io.motchallenge_metric_names))


if __name__ == "__main__":
    main()
