# TapoCameraTracker
A small Python app that connects to a local Tapo camera to track faces, people, cats and dogs, and pans/tilts the camera to follow them.

## Models (open source)
- **YOLOv8n + ByteTrack** (Ultralytics) for people, cats and dogs, with persistent track IDs
- **OpenCV Haar cascade** for faces (searched inside person boxes), with an IoU tracker for face IDs
- **pytapo** for pan/tilt control

Faces are detected and tracked anonymously. No identity recognition is performed.

## Setup
1. Video: in the Tapo app open Camera Settings > Advanced Settings > Camera Account and create an RTSP username and password.
2. Pan/tilt: by default uses **ONVIF (port 2020)** with the same camera account (`TAPO_USER` / `TAPO_PASSWORD`)—no TP-Link cloud password needed. Test it with `py tools/ptz_login_check.py --nudge`.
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
| RTSP_TRANSPORT | tcp | tcp = reliable, udp = lowest latency |
| YOLO_MODEL | yolov8n.pt | Any Ultralytics detection model |
| YOLO_DEVICE | auto | auto, cpu or cuda |
| INFERENCE_SIZE | 320 | YOLO input size (multiple of 32; smaller = faster) |
| DETECTION_CONFIDENCE | 0.45 | Minimum detection confidence |
| MAX_FRAMES | 10000000 | Upper bound on processed frames |
| RECONNECT_ATTEMPTS | 5 | Bounded RTSP reconnect attempts |
| EVENT_LOG | logs/events.csv | Sightings log path |
| PTZ_ENABLED | true | Follow targets with pan/tilt |
| PTZ_PROTOCOL | onvif | `onvif` (port 2020, camera account) or `pytapo` (port 443) |
| ONVIF_PORT | 2020 | Tapo ONVIF port |
| PTZ_CLOUD_PASSWORD | (empty) | TP-Link ID password (only if `PTZ_PROTOCOL=pytapo`) |
| PTZ_CONTINUOUS | true (onvif) | Smooth continuous ONVIF velocity vs discrete pulses |
| PTZ_DEAD_ZONE | 0.15 | Allowed off-centre drift before moving |
| PTZ_GAIN | 25 | Speed / step gain (lower if it overshoots) |
| PTZ_COOLDOWN | 0.35 | Settle seconds after each step (step mode / pytapo) |
| PTZ_LEAD_SECONDS | 0.25 | Velocity lookahead to compensate for RTSP delay |
| PTZ_INVERT_X / PTZ_INVERT_Y | false | Flip if the camera moves the wrong way |

## Tuning
- Camera overshoots: lower `PTZ_GAIN`.
- Camera hunts back and forth: raise `PTZ_DEAD_ZONE` or `PTZ_COOLDOWN`.
- Still laggy: use `TAPO_STREAM=stream2`, lower `INFERENCE_SIZE` to 416 or 320, or try `RTSP_TRANSPORT=udp`.
