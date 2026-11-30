"""Track people in a video with YOLOv8 + ByteTrack.

Outputs:
  * an annotated MP4 with boxes and track IDs
  * a MOT-format text file (frame,id,x,y,w,h,conf,-1,-1,-1) for MOT metric evaluation
  * a stats JSON with FPS, unique IDs and per-frame detection counts
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", default="models/yolov8n.pt")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--person-only", action="store_true", default=True)
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--name", default="people")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"{args.name}_tracked.mp4"
    mot_path = out_dir / f"{args.name}_mot.txt"
    stats_path = out_dir / f"{args.name}_stats.json"

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    model = YOLO(args.weights)
    classes = [0] if args.person_only else None

    unique_ids: set[int] = set()
    per_frame_counts: list[int] = []
    inference_ms: list[float] = []
    mot_lines: list[str] = []
    frame_idx = 0
    t0 = time.perf_counter()

    results = model.track(
        source=args.source,
        tracker=args.tracker,
        persist=True,
        stream=True,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        classes=classes,
        device=args.device,
        verbose=False,
    )

    for r in results:
        frame_idx += 1
        inference_ms.append(r.speed["inference"])
        boxes = r.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else []
        xyxy = boxes.xyxy.tolist() if boxes is not None else []
        confs = boxes.conf.tolist() if boxes is not None else []

        per_frame_counts.append(len(ids))
        for tid, (x1, y1, x2, y2), c in zip(ids, xyxy, confs):
            unique_ids.add(tid)
            mot_lines.append(f"{frame_idx},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{c:.4f},-1,-1,-1")

        writer.write(r.plot())

    writer.release()
    total_s = time.perf_counter() - t0
    mot_path.write_text("\n".join(mot_lines) + "\n")

    stats = {
        "source": args.source,
        "weights": args.weights,
        "tracker": args.tracker,
        "device": args.device,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "classes": "person" if args.person_only else "all",
        "frames": frame_idx,
        "unique_track_ids": len(unique_ids),
        "mean_people_per_frame": round(float(np.mean(per_frame_counts)), 2) if per_frame_counts else 0.0,
        "mean_inference_ms": round(float(np.mean(inference_ms)), 2) if inference_ms else None,
        "end_to_end_fps": round(frame_idx / total_s, 2) if total_s > 0 else None,
    }
    stats_path.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
