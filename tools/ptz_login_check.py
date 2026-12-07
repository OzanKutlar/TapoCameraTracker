'''Diagnostic check for Tapo PTZ control (ONVIF by default; --pytapo for port 443).

Usage:
  py tools/ptz_login_check.py           # test ONVIF connection (safe, no lockout)
  py tools/ptz_login_check.py --nudge   # also do a tiny pan right to verify movement
  py tools/ptz_login_check.py --pytapo  # test port-443 pytapo as admin (once)
'''
import argparse
import os
import sys
import threading
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tapo_tracker.onvif_ptz import OnvifPtzClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Test Tapo PTZ login and optional small move.')
    parser.add_argument('--nudge', action='store_true', help='Send a small pan-right pulse after connecting')
    parser.add_argument('--pytapo', action='store_true', help='Test port-443 pytapo login instead of ONVIF')
    return parser.parse_args()


def check_onvif(host: str, user: str, password: str, port: int, nudge: bool) -> int:
    print(f'Testing ONVIF on {host}:{port} as {user!r}...')
    try:
        client = OnvifPtzClient(host, user, password, port=port)
    except Exception as exc:
        print(f'ONVIF FAILED: {exc}')
        return 1
    try:
        print('ONVIF OK! Camera accepted the camera account and returned a PTZ profile.')
        if nudge:
            print('Sending a small pan-right nudge...')
            client.move(10, 0, threading.Event())
            print('Nudge command accepted.')
    except Exception as exc:
        print(f'ONVIF move FAILED: {exc}')
        return 1
    finally:
        client.close()
    return 0


def check_pytapo(host: str, cloud_password: str, nudge: bool) -> int:
    if not cloud_password:
        print('Set PTZ_CLOUD_PASSWORD in .env (in single quotes) to test pytapo.')
        return 1
    from pytapo import Tapo
    print(f'Testing pytapo on {host}:443 as "admin" (1 attempt only)...')
    tapo = None
    try:
        tapo = Tapo(host, 'admin', cloud_password, cloudPassword=cloud_password)
        tapo.getBasicInfo()
        print('pytapo OK! Use PTZ_PROTOCOL=pytapo with PTZ_CLOUD_PASSWORD.')
        if nudge:
            print('Sending a small pan-right nudge...')
            tapo.moveMotor(10, 0)
            print('Nudge command accepted.')
    except Exception as exc:
        print(f'pytapo FAILED: {type(exc).__name__}: {exc}')
        return 1
    finally:
        if tapo is not None:
            tapo.close()
    return 0


def main() -> int:
    load_dotenv()
    args = parse_args()
    host = os.getenv('TAPO_HOST', '').strip()
    if not host:
        print('TAPO_HOST is not set in .env')
        return 1
    if args.pytapo:
        return check_pytapo(host, os.getenv('PTZ_CLOUD_PASSWORD', ''), args.nudge)
    user = os.getenv('TAPO_USER', '').strip()
    password = os.getenv('TAPO_PASSWORD', '')
    port = int(os.getenv('ONVIF_PORT', '2020'))
    if not user or not password:
        print('TAPO_USER and TAPO_PASSWORD must be set in .env')
        return 1
    return check_onvif(host, user, password, port, args.nudge)


if __name__ == '__main__':
    sys.exit(main())
