"""Dataset fingerprints and safe names for experiment artifacts."""
import hashlib
from pathlib import Path
import re


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def slug(value):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', value)

