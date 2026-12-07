'''Entry point: python main.py [--headless]'''
import argparse
import logging
import sys

from dotenv import load_dotenv

from tapo_tracker.app import run
from tapo_tracker.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Track pets (cats, dogs, birds) on a Tapo camera.')
    parser.add_argument('--headless', action='store_true', help='Run without a preview window')
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    load_dotenv()
    args = parse_args()
    try:
        run(load_config(show_window=not args.headless))
    except (ValueError, ConnectionError, RuntimeError) as exc:
        logging.error('%s', exc)
        return 1
    except KeyboardInterrupt:
        logging.info('Stopped by user')
    return 0


if __name__ == '__main__':
    sys.exit(main())
