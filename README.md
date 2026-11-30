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

## Limitations and next steps

- No accuracy metric yet. MOTA and IDF1 need ground-truth annotations. The planned evaluation
  is on MOT17, using the `people_mot.txt` output format.
- Only one short video was run. Results on crowded scenes and occlusions are not measured.
- Speed numbers are from a CPU. The GPU run is not included yet.
