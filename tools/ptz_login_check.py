'''One-shot test of Tapo control API logins. Tries each method once, in order.

Usage: py tools/ptz_login_check.py   (run from the project folder so .env is found)
'''
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import List, Tuple

from dotenv import load_dotenv
from pytapo import Tapo

Attempt = Tuple[str, str, str, str]
LOCKOUT_HINTS = ('suspension', 'try again in', 'too many')


def build_attempts() -> List[Attempt]:
    '''(label, user, password, cloud_password) combos to try, skipping incomplete ones.'''
    cam_user = os.getenv('TAPO_USER', '')
    cam_password = os.getenv('TAPO_PASSWORD', '')
    cloud = os.getenv('PTZ_CLOUD_PASSWORD', '')
    attempts = [
        ('camera account', cam_user, cam_password, ''),
        ('camera account + cloudPassword', cam_user, cam_password, cloud),
        ('admin + TP-Link password', 'admin', cloud, cloud),
    ]
    return [a for a in attempts if a[1] and a[2] and (a[0] == 'camera account' or a[3])]


def try_login(host: str, user: str, password: str, cloud: str) -> str:
    '''Attempt one login and return OK or the error text (never the password).'''
    try:
        tapo = Tapo(host, user, password, cloudPassword=cloud) if cloud else Tapo(host, user, password)
        tapo.getBasicInfo()
    except Exception as exc:
        return f'FAILED: {type(exc).__name__}: {exc}'
    return 'OK'


def pytapo_version() -> str:
    try:
        return version('pytapo')
    except PackageNotFoundError:
        return 'unknown'


def main() -> int:
    load_dotenv()
    host = os.getenv('TAPO_HOST', '').strip()
    if not host:
        print('TAPO_HOST is not set in .env')
        return 1
    print(f'pytapo {pytapo_version()}, camera {host}')
    attempts = build_attempts()
    if not attempts:
        print('No credentials found. Set TAPO_USER/TAPO_PASSWORD and optionally PTZ_CLOUD_PASSWORD.')
        return 1
    for label, user, password, cloud in attempts:
        result = try_login(host, user, password, cloud)
        print(f'[{label}] user={user!r}: {result}')
        if result == 'OK':
            print('This method works. Use the same user/password (and PTZ_CLOUD_PASSWORD if it was used).')
            return 0
        if any(hint in result.lower() for hint in LOCKOUT_HINTS):
            print('The camera is temporarily blocking logins. Wait about 30 minutes before trying again.')
            return 1
    print('No login method worked. Paste the FAILED lines above into the chat.')
    return 1


if __name__ == '__main__':
    sys.exit(main())
