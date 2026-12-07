'''Lightweight ONVIF PTZ client for Tapo cameras (port 2020, camera account).'''
import base64
import hashlib
import logging
import os
import threading
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple
from xml.sax.saxutils import escape

import requests
from requests.auth import HTTPDigestAuth

LOG = logging.getLogger(__name__)
DEFAULT_ONVIF_PORT = 2020
SOAP_CONTENT_TYPE = 'application/soap+xml; charset=utf-8'
NS_WSSE = 'http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd'
NS_WSU = 'http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd'
PW_DIGEST_TYPE = 'http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest'
NONCE_ENC_TYPE = 'http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary'
MIN_AXIS_VELOCITY = 0.25
MIN_MOVE_SECONDS = 0.08
MAX_MOVE_SECONDS = 0.50


def _local_name(tag: str) -> str:
    return tag.rsplit('}', 1)[-1] if '}' in tag else tag


def _extract_fault(root: ET.Element) -> Optional[str]:
    for elem in root.iter():
        if _local_name(elem.tag) != 'Fault':
            continue
        texts = [c.text.strip() for c in elem.iter() if _local_name(c.tag) in ('Text', 'faultstring') and c.text]
        return '; '.join(texts) if texts else 'SOAP Fault'
    return None


def _parse_utc_datetime(root: ET.Element) -> Optional[datetime]:
    for elem in root.iter():
        if _local_name(elem.tag) != 'UTCDateTime':
            continue
        fields = {_local_name(c.tag): c.text for c in elem.iter() if c.text}
        try:
            return datetime(
                int(fields['Year']), int(fields['Month']), int(fields['Day']),
                int(fields['Hour']), int(fields['Minute']), int(fields['Second']),
                tzinfo=timezone.utc,
            )
        except (KeyError, ValueError):
            return None
    return None


def _build_wsse_header(user: str, password: str, now_utc: datetime) -> str:
    nonce = os.urandom(16)
    created = now_utc.strftime('%Y-%m-%dT%H:%M:%S.000Z')
    raw_digest = hashlib.sha1(nonce + created.encode('utf-8') + password.encode('utf-8')).digest()
    digest_b64 = base64.b64encode(raw_digest).decode('ascii')
    nonce_b64 = base64.b64encode(nonce).decode('ascii')
    return (
        f'<wsse:Security s:mustUnderstand="1" xmlns:wsse="{NS_WSSE}" xmlns:wsu="{NS_WSU}">'
        '<wsse:UsernameToken>'
        f'<wsse:Username>{escape(user)}</wsse:Username>'
        f'<wsse:Password Type="{PW_DIGEST_TYPE}">{digest_b64}</wsse:Password>'
        f'<wsse:Nonce EncodingType="{NONCE_ENC_TYPE}">{nonce_b64}</wsse:Nonce>'
        f'<wsu:Created>{created}</wsu:Created>'
        '</wsse:UsernameToken>'
        '</wsse:Security>'
    )


def _build_envelope(body: str, header: str = '') -> bytes:
    head_xml = f'<s:Header>{header}</s:Header>' if header else ''
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
        f'{head_xml}<s:Body>{body}</s:Body></s:Envelope>'
    )
    return xml.encode('utf-8')


def _find_xaddr(root: ET.Element, service_name: str, fallback: str) -> str:
    for elem in root.iter():
        if _local_name(elem.tag) != service_name:
            continue
        for child in elem:
            if _local_name(child.tag) == 'XAddr' and child.text:
                url = child.text.strip()
                if url.startswith('http://') and '0.0.0.0' not in url:
                    return url
    return fallback


def _find_profile_token(root: ET.Element) -> str:
    first_token: Optional[str] = None
    for elem in root.iter():
        if _local_name(elem.tag) != 'Profiles':
            continue
        token = elem.attrib.get('token', '').strip()
        if not token:
            continue
        if first_token is None:
            first_token = token
        if any(_local_name(c.tag) == 'PTZConfiguration' for c in elem.iter()):
            return token
    if first_token is not None:
        return first_token
    raise RuntimeError('ONVIF camera returned no media profiles')


def _axis_velocity(step: int) -> float:
    if step == 0:
        return 0.0
    magnitude = min(max(abs(step) / 25.0, MIN_AXIS_VELOCITY), 1.0)
    return magnitude if step > 0 else -magnitude


def _velocity_and_duration(pan: int, tilt: int) -> Tuple[float, float, float]:
    vx = _axis_velocity(pan)
    vy = _axis_velocity(tilt)
    duration = min(max(max(abs(pan), abs(tilt)) / 60.0, MIN_MOVE_SECONDS), MAX_MOVE_SECONDS)
    return vx, vy, duration


class OnvifPtzClient:
    '''Controls pan/tilt over ONVIF using the camera account (port 2020).'''

    def __init__(self, host: str, user: str, password: str, port: int = DEFAULT_ONVIF_PORT, timeout: float = 5.0) -> None:
        if not host or not user or not password:
            raise ValueError('ONVIF host, user and password must not be empty')
        if not 1 <= port <= 65535:
            raise ValueError('ONVIF port must be between 1 and 65535')
        if timeout <= 0:
            raise ValueError('ONVIF timeout must be positive')
        self._user = user
        self._password = password
        self._timeout = timeout
        self._session = requests.Session()
        self._auth = HTTPDigestAuth(user, password)
        self._device_url = f'http://{host}:{port}/onvif/device_service'
        fallback_service = f'http://{host}:{port}/onvif/service'
        self._clock_offset = self._sync_clock()
        media_url, self._ptz_url = self._discover_services(fallback_service)
        self._token = self._discover_profile(media_url)
        LOG.info('Connected to ONVIF PTZ at %s (profile %s)', self._ptz_url, self._token)

    def _sync_clock(self) -> timedelta:
        body = '<tds:GetSystemDateAndTime xmlns:tds="http://www.onvif.org/ver10/device/wsdl"/>'
        try:
            root = self._post(self._device_url, body, authenticated=False)
            cam_utc = _parse_utc_datetime(root)
            if cam_utc is not None:
                return cam_utc - datetime.now(timezone.utc)
        except Exception as exc:
            LOG.debug('ONVIF clock sync skipped: %s', exc)
        return timedelta(0)

    def _discover_services(self, fallback: str) -> Tuple[str, str]:
        body = (
            '<tds:GetCapabilities xmlns:tds="http://www.onvif.org/ver10/device/wsdl">'
            '<tds:Category>All</tds:Category></tds:GetCapabilities>'
        )
        root = self._post(self._device_url, body)
        return _find_xaddr(root, 'Media', fallback), _find_xaddr(root, 'PTZ', fallback)

    def _discover_profile(self, media_url: str) -> str:
        body = '<trt:GetProfiles xmlns:trt="http://www.onvif.org/ver10/media/wsdl"/>'
        return _find_profile_token(self._post(media_url, body))

    def _post(self, url: str, body: str, authenticated: bool = True) -> ET.Element:
        header = _build_wsse_header(self._user, self._password, datetime.now(timezone.utc) + self._clock_offset) if authenticated else ''
        payload = _build_envelope(body, header)
        try:
            response = self._session.post(
                url,
                data=payload,
                headers={'Content-Type': SOAP_CONTENT_TYPE},
                auth=self._auth if authenticated else None,
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f'ONVIF request to {url} failed: {exc}') from exc
        root = self._parse_response(response)
        fault = _extract_fault(root)
        if fault is not None:
            raise RuntimeError(f'ONVIF SOAP fault: {fault}')
        if response.status_code >= 400:
            raise RuntimeError(f'ONVIF HTTP {response.status_code} from {url}')
        return root

    @staticmethod
    def _parse_response(response: requests.Response) -> ET.Element:
        try:
            return ET.fromstring(response.content)
        except ET.ParseError as exc:
            raise RuntimeError(f'ONVIF invalid XML (HTTP {response.status_code})') from exc

    supports_continuous = True

    def start_move(self, vx: float, vy: float) -> None:
        '''Start or update continuous pan/tilt velocity in [-1.0, 1.0].'''
        vx = max(-1.0, min(1.0, vx))
        vy = max(-1.0, min(1.0, vy))
        if vx == 0.0 and vy == 0.0:
            self.stop()
            return
        body = (
            '<tptz:ContinuousMove xmlns:tptz="http://www.onvif.org/ver20/ptz/wsdl" '
            'xmlns:tt="http://www.onvif.org/ver10/schema">'
            f'<tptz:ProfileToken>{escape(self._token)}</tptz:ProfileToken>'
            f'<tptz:Velocity><tt:PanTilt x="{vx:.3f}" y="{vy:.3f}"/></tptz:Velocity>'
            '</tptz:ContinuousMove>'
        )
        self._post(self._ptz_url, body)

    def stop(self) -> None:
        '''Stop pan/tilt movement immediately.'''
        body = (
            '<tptz:Stop xmlns:tptz="http://www.onvif.org/ver20/ptz/wsdl">'
            f'<tptz:ProfileToken>{escape(self._token)}</tptz:ProfileToken>'
            '<tptz:PanTilt>true</tptz:PanTilt><tptz:Zoom>false</tptz:Zoom>'
            '</tptz:Stop>'
        )
        try:
            self._post(self._ptz_url, body)
        except Exception as exc:
            LOG.warning('ONVIF Stop failed: %s', exc)

    def move(self, pan: int, tilt: int, stop_event: threading.Event) -> None:
        '''Pulse pan/tilt via ContinuousMove then Stop.'''
        if pan == 0 and tilt == 0:
            return
        vx, vy, duration = _velocity_and_duration(pan, tilt)
        self.start_move(vx, vy)
        try:
            stop_event.wait(duration)
        finally:
            self.stop()

    def close(self) -> None:
        '''Close the underlying HTTP session.'''
        self._session.close()
