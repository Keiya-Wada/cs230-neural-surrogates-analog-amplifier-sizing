"""Atomic file replacement that tolerates brief Windows sharing violations.

os.replace is atomic on one filesystem, but on Windows it fails with PermissionError (WinError 5/32) while another
process (an indexer, antivirus scanner or editor) briefly holds the target open. Training writes status.json every
evaluation, so with eval_every = 1 such a collision crashed a run on 2026-11-21. Retrying for a few seconds removes
that failure mode; any other error, or a lock that persists, is still raised.
"""
import os
import time

ATTEMPTS, FIRST_DELAY_S, MAX_DELAY_S = 25, 0.02, 0.5


def replace(src, dst, attempts=ATTEMPTS, sleep=time.sleep):
    """os.replace(src, dst), retried with backoff on PermissionError (total wait about 9 s at most)."""
    delay = FIRST_DELAY_S
    for i in range(attempts):
        try:
            return os.replace(src, dst)
        except PermissionError:
            if i == attempts - 1:
                raise
            sleep(delay)
            delay = min(delay * 2, MAX_DELAY_S)
