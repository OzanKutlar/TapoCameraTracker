# TapoCameraTracker
A small Python app that connects to a local Tapo camera to detect and track pets (cats, dogs, birds) and pan/tilt the camera to follow them.

## Models & control (open source)
- **YOLOv8 + ByteTrack** (Ultralytics) for cats, dogs, and birds with persistent track IDs
- **pytapo** (default) or **ONVIF** for pan/tilt control

## Setup
1. Video: in the Tapo app open Camera Settings > Advanced Settings > Camera Account and create an RTSP username and password.
2. Pan/tilt: `pytapo` uses `admin` + your TP-Link ID password in `PTZ_CLOUD_PASSWORD` (enable Me > Tapo Lab > Third-Party Compatibility). Alternatively set `PTZ_PROTOCOL=onvif` to use the camera account on port 2020. Test with `py tools/ptz_login_check.py --pytapo --nudge` or `--nudge`.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy `.env.example` to `.env` and fill it in.

## Run
```bash
python main.py             # with preview window (p=pause PTZ, q=quit)
python main.py --headless  # no window, logging only
```

New sightings are appended to `logs/events.csv` (timestamp, label, track_id).

## Configuration
| Variable | Default | Description |
|---|---|---|
| TAPO_HOST | (required) | Camera IP address |
| TAPO_USER / TAPO_PASSWORD | (required) | RTSP camera account |
| TAPO_STREAM | stream2 | stream1 = HD, stream2 = SD (lower latency) |
| RTSP_TRANSPORT | udp | udp = lowest latency, tcp = most reliable |
| YOLO_MODEL | yolov8n.pt | Any Ultralytics detection model (`yolov8s.pt` recommended on GPU for pets) |
| YOLO_DEVICE | auto | auto, cpu or cuda |
| TRACK_CLASSES | cat,dog,bird | Comma-separated pet classes to track |
| INFERENCE_SIZE | 480 | YOLO input size (multiple of 32) |
| DETECTION_CONFIDENCE | 0.35 | Minimum detection confidence |
| MAX_FRAMES | 10000000 | Upper bound on processed frames |
| RECONNECT_ATTEMPTS | 5 | Bounded RTSP reconnect attempts |
| EVENT_LOG | logs/events.csv | Sightings log path |
| PTZ_ENABLED | true | Follow pets with pan/tilt |
| PTZ_PROTOCOL | pytapo | `pytapo` (quiet native steps) or `onvif` (port 2020) |
| ONVIF_PORT | 2020 | Tapo ONVIF port |
| PTZ_CONTINUOUS | false | Smooth ONVIF velocity vs discrete steps |
| PTZ_CLOUD_PASSWORD | (empty) | TP-Link ID password (for `PTZ_PROTOCOL=pytapo`) |
| PTZ_DEAD_ZONE | 0.18 | Allowed off-centre drift before moving |
| PTZ_GAIN | 25 | Step gain (lower if it overshoots) |
| PTZ_COOLDOWN | 0.35 | Settle seconds after each step |
| PTZ_LEAD_SECONDS | 0.25 | Velocity lookahead to compensate for RTSP delay |
| PTZ_INVERT_X / PTZ_INVERT_Y | false | Flip if the camera moves the wrong way |
