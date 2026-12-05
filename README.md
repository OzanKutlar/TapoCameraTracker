# TapoCameraTracker
A small Python app that connects to a local Tapo camera to track faces, people, cats and dogs.

## Models (open source)
- **YOLOv8n + ByteTrack** (Ultralytics) for people, cats and dogs, with persistent track IDs
- **OpenCV Haar cascade** for faces (searched inside person boxes), with an IoU tracker for face IDs

Faces are detected and tracked anonymously. No identity recognition is performed.

## Setup
1. In the Tapo app: Camera Settings > Advanced Settings > Camera Account. Create an RTSP username and password.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in `TAPO_HOST`, `TAPO_USER` and `TAPO_PASSWORD`.

## Run
```bash
python main.py             # with preview window (press q to quit)
python main.py --headless  # no window, logging only
```

New sightings are appended to `logs/events.csv` (timestamp, label, track_id).

## Configuration
| Variable | Default | Description |
|---|---|---|
| TAPO_HOST | (required) | Camera IP address |
| TAPO_USER / TAPO_PASSWORD | (required) | Camera account credentials |
| TAPO_STREAM | stream2 | stream1 = HD, stream2 = SD |
| YOLO_MODEL | yolov8n.pt | Any Ultralytics detection model |
| DETECTION_CONFIDENCE | 0.45 | Minimum detection confidence |
| MAX_FRAMES | 10000000 | Upper bound on processed frames |
| RECONNECT_ATTEMPTS | 5 | Bounded RTSP reconnect attempts |
| EVENT_LOG | logs/events.csv | Sightings log path |
