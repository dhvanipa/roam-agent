"""Measures whether a model notices the personal notes among routine ones, using invented people.

python3 -m tests.sweep_quality [--reader gemma4:26b] [--other-person]

Worth running before trusting a new model: a sweep that misses things still sounds sure of itself.
"""

import argparse
import dataclasses
import time

from src import sweep
from src.ollama import Ollama
from src.roam import flatten
from src.store import Store
from tests import made_up

parser = argparse.ArgumentParser()
parser.add_argument("--reader", default=sweep.READER_MODEL)
parser.add_argument("--ollama", default="http://127.0.0.1:11434")
parser.add_argument("--part-chars", type=int, default=sweep.SORT.part_chars)
parser.add_argument("--filler", type=int, default=200, help="filler words per day")
parser.add_argument("--other-person", action="store_true", help="the one kept apart for checking")
args = parser.parse_args()

events = made_up.OTHER_EVENTS if args.other_person else made_up.EVENTS
planted = {(day, text) for day, event in events.items()
           for item in event for text in ([item] if isinstance(item, str) else item)}
store = Store(":memory:")
store.replace_notes(*flatten(made_up.build(args.filler, events=events)))
parts = sweep.all_parts(store, None, None, dataclasses.replace(sweep.SORT, part_chars=args.part_chars))
started = time.monotonic()
result = sweep.read(store, Ollama(args.reader, args.ollama, sweep.READER_CONTEXT), sweep.SORT, parts)

found = {(n.date, n.text) for n in result.notes} & planted
print(f"{len(parts)} parts in {time.monotonic() - started:.0f}s, failed on {len(result.unread)}")
print(f"found {len(found)} of {len(planted)} personal notes, and let through {len(result.notes) - len(found)} routine ones")
for day, text in sorted(planted - found):
    print(f"  missed {day}: {text}")
