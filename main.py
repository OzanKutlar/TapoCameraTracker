'''Entry point: python main.py [--headless]'''
import argparse
import logging
import os
import sys

from dotenv import load_dotenv

from tapo_tracker.app import run
from tapo_tracker.config import load_config, load_notification_settings, load_pytapo_beep_credentials
from tapo_tracker.notifier import DEFAULT_TITLE, send_desktop_notification
from tapo_tracker.ptz import test_camera_beep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Position a Tapo camera, monitor in the background, and receive alerts when your cat enters range.'
    )
    parser.add_argument('--headless', action='store_true', help='Start directly in background mode without a preview window')
    parser.add_argument('--test-notify', action='store_true', help='Send a test desktop notification and exit')
    parser.add_argument('--test-beep', action='store_true', help='Emit a short test beep from the Tapo camera and exit')
    return parser.parse_args()


def _run_test_notification() -> int:
    settings = load_notification_settings()
    ok = send_desktop_notification(
        DEFAULT_TITLE,
        'Test alert: notifications are working for Tapo Pet Tracker!',
        sound=settings.sound,
    )
    if not ok:
        logging.error('Test notification failed; see warning/error details above')
        return 1
    logging.info('Test notification sent')
    return 0


def _run_test_beep() -> int:
    host = os.getenv('TAPO_HOST', '').strip()
    if not host:
        raise ValueError('TAPO_HOST must be set in .env to test camera beep')
    user, password, cloud_password = load_pytapo_beep_credentials()
    if not password:
        raise ValueError('PTZ_CLOUD_PASSWORD must be set in .env to test camera beep')
    settings = load_notification_settings()
    logging.info(
        'Sending %.1fs test beep (audio_id=%d, volume=%d) to camera at %s...',
        settings.camera_beep_duration,
        settings.camera_beep_audio_id,
        settings.camera_beep_volume,
        host,
    )
    test_camera_beep(
        host,
        user,
        password,
        cloud_password,
        settings.camera_beep_duration,
        audio_id=settings.camera_beep_audio_id,
        volume=settings.camera_beep_volume,
    )
    logging.info('Camera test beep completed')
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    load_dotenv()
    args = parse_args()
    try:
        if args.test_notify:
            return _run_test_notification()
        if args.test_beep:
            return _run_test_beep()
        run(load_config(show_window=not args.headless))
    except (ValueError, ConnectionError, RuntimeError) as exc:
        logging.error('%s', exc)
        return 1
    except KeyboardInterrupt:
        logging.info('Stopped by user')
    return 0


if __name__ == '__main__':
    sys.exit(main())
