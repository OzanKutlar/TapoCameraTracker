'''Configuration loading for the Tapo camera tracker.'''
import os
from dataclasses import dataclass
from typing import Tuple
from urllib.parse import quote

VALID_STREAMS = ('stream1', 'stream2')
VALID_TRANSPORTS = ('tcp', 'udp')
VALID_DEVICES = ('auto', 'cpu', 'cuda')
VALID_PTZ_PROTOCOLS = ('onvif', 'pytapo')
PET_CLASS_IDS = {'cat': 15, 'dog': 16, 'bird': 14}
TRUE_VALUES = ('1', 'true', 'yes', 'on')
FALSE_VALUES = ('0', 'false', 'no', 'off')


@dataclass(frozen=True)
class PtzSettings:
    '''Pan/tilt settings. Supports pytapo (default) and ONVIF.'''

    enabled: bool
    auto_follow: bool
    manual_step: int
    protocol: str
    continuous: bool
    onvif_port: int
    host: str
    user: str
    password: str
    cloud_password: str
    dead_zone: float
    gain: float
    cooldown: float
    lead_seconds: float
    invert_x: bool
    invert_y: bool


@dataclass(frozen=True)
class NotificationSettings:
    '''Desktop notification and camera beep settings for pet entry alerts.'''

    enabled: bool
    classes: Tuple[str, ...]
    cooldown: float
    absence_seconds: float
    confirm_frames: int
    sound: bool
    camera_beep: bool
    camera_beep_duration: float
    camera_beep_audio_id: int
    camera_beep_volume: int
    camera_beep_interval: float = 2.0


@dataclass(frozen=True)
class AppConfig:
    '''Immutable runtime configuration.'''

    rtsp_url: str
    rtsp_transport: str
    model_path: str
    device: str
    inference_size: int
    confidence: float
    target_classes: Tuple[int, ...]
    max_frames: int
    reconnect_attempts: int
    show_window: bool
    log_path: str
    ptz: PtzSettings
    notifications: NotificationSettings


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


def _read_bool(name: str, default: bool) -> bool:
    '''Read a true/false environment variable.'''
    raw = os.getenv(name)
    if raw is None or raw.strip() == '':
        return default
    value = raw.strip().lower()
    if value in TRUE_VALUES:
        return True
    if value in FALSE_VALUES:
        return False
    raise ValueError(f'{name} must be true or false, got {raw!r}')


def _read_choice(name: str, default: str, choices: Tuple[str, ...]) -> str:
    '''Read an environment variable restricted to a fixed set of values.'''
    value = os.getenv(name, default).strip().lower()
    if value not in choices:
        raise ValueError(f'{name} must be one of {choices}, got {value!r}')
    return value


def _read_pet_classes() -> Tuple[int, ...]:
    '''Read comma-separated pet class names (cat, dog, bird) as COCO class IDs.'''
    raw = os.getenv('TRACK_CLASSES', 'cat,dog,bird')
    ids = []
    for part in raw.split(','):
        name = part.strip().lower()
        if not name:
            continue
        if name not in PET_CLASS_IDS:
            raise ValueError(f'Unknown pet class {name!r}; allowed: {tuple(PET_CLASS_IDS)}')
        class_id = PET_CLASS_IDS[name]
        if class_id not in ids:
            ids.append(class_id)
    if not ids:
        raise ValueError('TRACK_CLASSES must contain at least one pet class')
    return tuple(ids)


def _read_inference_size() -> int:
    '''Read the YOLO input size; must be a multiple of 32.'''
    size = int(_read_number('INFERENCE_SIZE', '480', 160, 1280))
    if size % 32 != 0:
        raise ValueError('INFERENCE_SIZE must be a multiple of 32')
    return size


def _resolve_ptz_credentials(protocol: str, cloud_password: str) -> Tuple[str, str]:
    '''ONVIF always uses the camera account; pytapo defaults to admin + cloud password.'''
    if protocol == 'onvif':
        return os.getenv('TAPO_USER', '').strip(), os.getenv('TAPO_PASSWORD', '')
    user = os.getenv('PTZ_USER', '').strip() or 'admin'
    password = os.getenv('PTZ_PASSWORD', '') or cloud_password or os.getenv('TAPO_PASSWORD', '')
    return user, password


def _read_notify_classes() -> Tuple[str, ...]:
    '''Read comma-separated pet class names that trigger desktop alerts.'''
    raw = os.getenv('NOTIFY_CLASSES', 'cat')
    names = []
    for part in raw.split(','):
        name = part.strip().lower()
        if not name:
            continue
        if name not in PET_CLASS_IDS:
            raise ValueError(f'Unknown notify class {name!r}; allowed: {tuple(PET_CLASS_IDS)}')
        if name not in names:
            names.append(name)
    if not names:
        raise ValueError('NOTIFY_CLASSES must contain at least one pet class')
    return tuple(names)


def load_notification_settings() -> NotificationSettings:
    '''Read desktop alert and camera beep settings from environment variables.'''
    return NotificationSettings(
        enabled=_read_bool('NOTIFY_ENABLED', True),
        classes=_read_notify_classes(),
        cooldown=_read_number('NOTIFY_COOLDOWN', '60', 1.0, 86400.0),
        absence_seconds=_read_number('NOTIFY_ABSENCE_SECONDS', '15', 1.0, 3600.0),
        confirm_frames=int(_read_number('NOTIFY_CONFIRM_FRAMES', '2', 1, 30)),
        sound=_read_bool('NOTIFY_SOUND', True),
        camera_beep=_read_bool('CAMERA_BEEP_ENABLED', True),
        camera_beep_duration=_read_number('CAMERA_BEEP_DURATION', '0.4', 0.1, 5.0),
        camera_beep_audio_id=int(_read_number('CAMERA_BEEP_AUDIO_ID', '1', 0, 20)),
        camera_beep_volume=int(_read_number('CAMERA_BEEP_VOLUME', '30', 1, 100)),
        camera_beep_interval=_read_number('CAMERA_BEEP_INTERVAL', '2.0', 0.0, 3600.0),
    )


def load_pytapo_beep_credentials() -> Tuple[str, str, str]:
    '''Resolve (user, password, cloud_password) for pytapo port-443 camera alarm control.'''
    cloud_password = os.getenv('PTZ_CLOUD_PASSWORD', '')
    user = os.getenv('PTZ_USER', '').strip() or 'admin'
    password = os.getenv('PTZ_PASSWORD', '') or cloud_password
    return user, password, cloud_password


def load_ptz_settings(host: str) -> PtzSettings:
    '''Read pan/tilt settings. ONVIF uses TAPO_USER/TAPO_PASSWORD; pytapo uses admin + cloud password.'''
    enabled = _read_bool('PTZ_ENABLED', True)
    protocol = _read_choice('PTZ_PROTOCOL', 'pytapo', VALID_PTZ_PROTOCOLS)
    cloud_password = os.getenv('PTZ_CLOUD_PASSWORD', '')
    user, password = _resolve_ptz_credentials(protocol, cloud_password)
    if enabled and (not user or not password):
        raise ValueError('PTZ needs credentials (TAPO_USER/TAPO_PASSWORD for onvif, or PTZ_CLOUD_PASSWORD for pytapo)')
    return PtzSettings(
        enabled=enabled,
        auto_follow=_read_bool('PTZ_AUTO_FOLLOW', False),
        manual_step=int(_read_number('PTZ_MANUAL_STEP', '15', 5, 60)),
        protocol=protocol,
        continuous=_read_bool('PTZ_CONTINUOUS', False),
        onvif_port=int(_read_number('ONVIF_PORT', '2020', 1, 65535)),
        host=host,
        user=user,
        password=password,
        cloud_password=cloud_password,
        dead_zone=_read_number('PTZ_DEAD_ZONE', '0.18', 0.05, 0.9),
        gain=_read_number('PTZ_GAIN', '25', 1, 90),
        cooldown=_read_number('PTZ_COOLDOWN', '0.35', 0.1, 10),
        lead_seconds=_read_number('PTZ_LEAD_SECONDS', '0.25', 0.0, 1.0),
        invert_x=_read_bool('PTZ_INVERT_X', False),
        invert_y=_read_bool('PTZ_INVERT_Y', False),
    )


def load_config(show_window: bool) -> AppConfig:
    '''Read configuration from environment variables (and a .env file).'''
    host = os.getenv('TAPO_HOST', '').strip()
    rtsp_url = build_rtsp_url(
        host,
        os.getenv('TAPO_USER', ''),
        os.getenv('TAPO_PASSWORD', ''),
        os.getenv('TAPO_STREAM', 'stream2').strip(),
    )
    return AppConfig(
        rtsp_url=rtsp_url,
        rtsp_transport=_read_choice('RTSP_TRANSPORT', 'tcp', VALID_TRANSPORTS),
        model_path=os.getenv('YOLO_MODEL', 'yolov8n.pt'),
        device=_read_choice('YOLO_DEVICE', 'auto', VALID_DEVICES),
        inference_size=_read_inference_size(),
        confidence=_read_number('DETECTION_CONFIDENCE', '0.35', 0.05, 0.95),
        target_classes=_read_pet_classes(),
        max_frames=int(_read_number('MAX_FRAMES', '10000000', 1, 1e9)),
        reconnect_attempts=int(_read_number('RECONNECT_ATTEMPTS', '5', 1, 50)),
        show_window=show_window,
        log_path=os.getenv('EVENT_LOG', 'logs/events.csv'),
        ptz=load_ptz_settings(host),
        notifications=load_notification_settings(),
    )
