# Person tracking with YOLOv8 and ByteTrack

Detects and tracks people in video with a YOLOv8n detector and the ByteTrack tracker.
Each person keeps the same track ID across frames. Outputs an annotated video, a MOT-format
results file, and speed statistics.

## Demo

[`docs/people_tracked.mp4`](docs/people_tracked.mp4): the tracked output on the Intel
people-detection sample (596 frames, 768×432, 12 FPS).

Run statistics ([`docs/people_stats.json`](docs/people_stats.json)):

| Metric | Value |
|---|---|
| Frames | 596 |
| Unique track IDs | 7 |
| Mean people per frame | 0.67 |
| Mean inference time | 49.8 ms (YOLOv8n, CPU, 640 input) |
| End-to-end FPS | 15.4 (CPU, includes tracking and drawing) |

The video is mostly an empty room with few people, so the per-frame count is low.
These numbers describe speed and visual behavior, not accuracy.

## Usage

```bash
pip install -r requirements.txt
mkdir -p data models
curl -L -o data/people.mp4 https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4
# place yolov8n.pt in models/ (download from ultralytics, or export your own)
python track_video.py --source data/people.mp4 --weights models/yolov8n.pt --name people
```

Outputs go to `runs/`:
- `people_tracked.mp4`: annotated video with boxes and IDs
- `people_mot.txt`: `frame,id,x,y,w,h,conf,-1,-1,-1` per detection, for MOT metric tools
- `people_stats.json`: FPS, unique IDs, per-frame counts

Options: `--conf`, `--iou`, `--imgsz`, `--device` (use `0` for a GPU), `--tracker`.

## Notes

- Only the `person` class (COCO class 0) is tracked by default.
- Tracking uses the ultralytics implementation of ByteTrack (`bytetrack.yaml`), which needs `lap`.

## Accuracy on MOT17-02

Evaluated on the MOT17-02 training sequence (600 frames, 1920×1080, dense pedestrians)
using ground truth from `gt/gt.txt`. Scored with `eval_mot.py` (motmetrics): pedestrian
class, confidence flag 1.

| Setting | MOTA | IDF1 | ID switches | False negatives | False positives | FPS (CPU) |
|---|---|---|---|---|---|---|
| imgsz 640, all visibility | 15.6% | 26.4% | 46 | 14,444 | 1,192 | 13.7 |
| imgsz 640, visibility ≥ 0.5 | 28.5% | 47.3% | 30 | 3,569 | 1,610 | 13.7 |
| imgsz 1280, all visibility | 25.2% | 36.3% | 109 | 12,260 | 1,530 | 4.6 |

What the numbers show:
- Most of the error is missed detections. Heavily occluded and very small people are almost
  never detected by YOLOv8n at 640 px. Filtering by visibility raises MOTA from 15.6% to 28.5%.
- A larger input (1280 px) finds more people (fewer false negatives) but produces many more
  ID switches, and runs three times slower on CPU.
- ByteTrack uses its default parameters here. Tuning the association thresholds is the next
  step for reducing ID switches.

These are not comparable to the official MOT17 leaderboard. That benchmark uses the provided
public detections, and this project uses its own YOLOv8n detector.

Reproduce:

```bash
python track_video.py --source MOT17-02-FRCNN/img1 --fps 30 --no-video --name mot17_02
python eval_mot.py --gt MOT17-02-FRCNN/gt/gt.txt --pred runs/mot17_02_mot.txt --min-visibility 0.5
```

## ByteTrack parameter sweep (MOT17-02, 640 px)

Each row changes only `track_buffer` and `match_thresh` from the ByteTrack defaults
(`configs/*.yaml`). Scored on all visibility levels.

| Config | MOTA | IDF1 | ID switches | False positives |
|---|---|---|---|---|
| default (buffer 30, match 0.8) | 15.6% | 26.4% | 46 | 1,192 |
| buffer 60, match 0.7 | 16.4% | 26.5% | 73 | 728 |
| buffer 30, match 0.9 | 15.3% | 28.0% | 36 | 1,300 |
| buffer 60, match 0.8 | 15.4% | 26.0% | 51 | 1,227 |
| buffer 60, match 0.9 | 15.3% | 27.0% | 52 | 1,311 |
| buffer 90, match 0.8 | 15.4% | 26.0% | 51 | 1,233 |

Raising `track_buffer` did not help on this sequence. A higher `match_thresh` lowers ID switches
and raises IDF1. A lower one removes false positives but creates more ID switches. The gains
are one to four points. Missed detections still limit the score most. This sweep uses one
sequence, so the chosen values may not transfer to other scenes.

## Limitations and next steps

- Accuracy is measured on one MOT17 sequence only. Other sequences (crowded, moving camera)
  are not evaluated.
- Speed numbers are from a CPU. The GPU run is not included yet.
- Next: tune ByteTrack's `track_thresh`, `match_thresh` and `track_buffer` to reduce ID switches.
