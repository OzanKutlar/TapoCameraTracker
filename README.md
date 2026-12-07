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
python main.py               # preview window with keyboard camera controls
python main.py --headless    # start directly in background monitoring mode
python main.py --test-notify # send a test desktop notification and exit
python main.py --test-beep   # emit a short test beep from the Tapo camera and exit
```

### Controls
| Key | Action |
|---|---|
| `W` / `A` / `S` / `D` or Arrow keys | Pan / tilt the camera manually |
| `[` / `]` (or `-` / `+`) | Decrease / increase manual camera step size |
| `h` (or window `X` button) | Close preview window while keeping monitoring & alerts running |
| `p` | Toggle PTZ auto-follow on/off |
| `o` | Toggle showing all detected objects vs. pets only |
| `n` | Mute / unmute all alerts (desktop + camera beep) |
| `b` | Toggle camera speaker beep on/off |
| `q` | Quit the application |

While running in the background (with the preview window closed), press `v` in the Windows terminal to reopen the preview window, `n` to mute/unmute alerts, `b` to toggle camera beep, or `q` / `Ctrl+C` to quit.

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
| PTZ_ENABLED | true | Enable camera pan/tilt control |
| PTZ_AUTO_FOLLOW | false | Automatically follow pets (`false` keeps manual keyboard aim; toggle with `p`) |
| PTZ_MANUAL_STEP | 15 | Step size per keyboard pan/tilt press (5-60) |
| PTZ_PROTOCOL | pytapo | `pytapo` (quiet native steps) or `onvif` (port 2020) |
| ONVIF_PORT | 2020 | Tapo ONVIF port |
| PTZ_CONTINUOUS | false | Smooth ONVIF velocity vs discrete steps |
| PTZ_CLOUD_PASSWORD | (empty) | TP-Link ID password (for `PTZ_PROTOCOL=pytapo`) |
| PTZ_DEAD_ZONE | 0.18 | Allowed off-centre drift before moving |
| PTZ_GAIN | 25 | Step gain (lower if it overshoots) |
| PTZ_COOLDOWN | 0.35 | Settle seconds after each step |
| PTZ_LEAD_SECONDS | 0.25 | Velocity lookahead to compensate for RTSP delay |
| PTZ_INVERT_X / PTZ_INVERT_Y | false | Flip if the camera moves the wrong way |
| NOTIFY_ENABLED | true | Send native desktop notifications when a target pet enters range |
| NOTIFY_CLASSES | cat | Comma-separated pet classes that trigger alerts (`cat`, `dog`, `bird`) |
| NOTIFY_COOLDOWN | 60 | Minimum seconds between desktop notifications |
| NOTIFY_ABSENCE_SECONDS | 15 | Seconds target must be out of view before re-arming entry alerts |
| NOTIFY_CONFIRM_FRAMES | 2 | Consecutive frames required before sending an alert |
| NOTIFY_SOUND | true | Play notification sound with desktop alerts |
| CAMERA_BEEP_ENABLED | true | Pulse the Tapo camera speaker/tone while a target pet is in range (requires `pytapo` / `PTZ_CLOUD_PASSWORD`) |
| CAMERA_BEEP_DURATION | 0.4 | Duration in seconds of the camera beep pulse (`0.1`–`5.0`) |
| CAMERA_BEEP_INTERVAL | 2.0 | Seconds between repeated camera alarm pulses while target remains in view (`0` = beep once on entry) |
| CAMERA_BEEP_AUDIO_ID | 1 | Camera audio ID (`0` = siren, `1` = tone/beep, or custom clip recorded in the Tapo app) |
| CAMERA_BEEP_VOLUME | 30 | Temporary speaker volume (`1`–`100`) during the beep (restored afterward) |
