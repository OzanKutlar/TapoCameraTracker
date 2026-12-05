'''Configuration loading for the Tapo camera tracker.'''
import os
from dataclasses import dataclass
from urllib.parse import quote

VALID_STREAMS = ('stream1', 'stream2')


@dataclass(frozen=True)
class AppConfig:
    '''Immutable runtime configuration.'''

    rtsp_url: str
    model_path: str
    device: str
    confidence: float
    max_frames: int
    reconnect_attempts: int
    show_window: bool
    log_path: str


def build_rtsp_url(host: str, user: str, password: str, stream: str) -> str:
    '''Build the Tapo RTSP URL, URL-encoding the credentials.'''
    if not host or not user or not password:
        raise ValueError('TAPO_HOST, TAPO_USER and TAPO_PASSWORD must all be set')
    if stream not in VALID_STREAMS:
        raise ValueError('TAPO_STREAM must be stream1 (HD) or stream2 (SD)')
    safe_user = quote(user, safe='')
    safe_password = quote(password, safe='')
    return f'rtsp://{safe_user}:{safe_password}@{host}:554/{stream}'


def _read_number(name: str, default: str, low: float, high: float) -> float:
    '''Read a bounded numeric environment variable.'''
    raw = os.getenv(name, default)
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f'{name} must be a number, got {raw!r}') from exc
    if not low <= value <= high:
        raise ValueError(f'{name} must be between {low} and {high}, got {value}')
    return value


def load_config(show_window: bool) -> AppConfig:
    '''Read configuration from environment variables (and a .env file).'''
    rtsp_url = build_rtsp_url(
        os.getenv('TAPO_HOST', '').strip(),
        os.getenv('TAPO_USER', ''),
        os.getenv('TAPO_PASSWORD', ''),
        os.getenv('TAPO_STREAM', 'stream2').strip(),
    )
    return AppConfig(
        rtsp_url=rtsp_url,
        model_path=os.getenv('YOLO_MODEL', 'yolov8n.pt'),
        device=os.getenv('YOLO_DEVICE', 'auto').strip().lower(),
        confidence=_read_number('DETECTION_CONFIDENCE', '0.45', 0.05, 0.95),
        max_frames=int(_read_number('MAX_FRAMES', '10000000', 1, 1e9)),
        reconnect_attempts=int(_read_number('RECONNECT_ATTEMPTS', '5', 1, 50)),
        show_window=show_window,
        log_path=os.getenv('EVENT_LOG', 'logs/events.csv'),
    )
