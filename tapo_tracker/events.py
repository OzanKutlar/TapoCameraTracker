'''CSV log of first sightings for each tracked ID.'''
import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Set, Tuple

LOG = logging.getLogger(__name__)
MAX_SEEN_KEYS = 10000
HEADER = ['timestamp', 'label', 'track_id']


class EventLog:
    '''Appends one row the first time a (label, track_id) pair is seen.'''

    def __init__(self, path: str) -> None:
        if not path:
            raise ValueError('path must not be empty')
        self._path = Path(path)
        self._seen: Set[Tuple[str, int]] = set()
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if not self._path.exists():
                self._write_row(HEADER)
        except OSError as exc:
            raise RuntimeError(f'Cannot create event log at {self._path}') from exc

    def record(self, label: str, track_id: int) -> None:
        '''Log a new sighting; ignores untracked or already-seen IDs.'''
        key = (label, track_id)
        if track_id < 0 or key in self._seen:
            return
        if len(self._seen) >= MAX_SEEN_KEYS:
            self._seen.clear()
        self._seen.add(key)
        LOG.info('New %s tracked (id %d)', label, track_id)
        try:
            self._write_row([datetime.now().isoformat(timespec='seconds'), label, track_id])
        except OSError as exc:
            LOG.error('Failed to write event log: %s', exc)

    def _write_row(self, row: list) -> None:
        with self._path.open('a', newline='', encoding='utf-8') as handle:
            csv.writer(handle).writerow(row)
