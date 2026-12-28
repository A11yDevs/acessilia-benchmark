"""Seeded round-robin ordering shared by plan preparation and verification."""

import hashlib
from collections import deque


def stratified_cases(groups, seed):
    queues = []
    for group in sorted(
        groups, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()
    ):
        entries = sorted(
            groups[group],
            key=lambda case: hashlib.sha256(f"{seed}:{case['id']}".encode()).hexdigest(),
        )
        queues.append(deque(entries))
    while any(queues):
        for queue in queues:
            if queue:
                yield queue.popleft()
