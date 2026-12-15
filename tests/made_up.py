"""Writes a Roam export for an invented person, so nothing here needs real notes.

python3 -m tests.made_up out.json [filler words per day]
"""

from __future__ import annotations

import json
import random
import sys
from datetime import date, datetime, timedelta, timezone

from src.roam import MONTHS

START, END = date(2022, 1, 1), date(2024, 12, 31)

# What happened, so answers can be checked. Each is (day, [bullets]).
EVENTS = {
    "2022-01-01": ["Goals for the year", ["write every morning before work", "get promoted to staff engineer", "run a half marathon"]],
    "2022-02-10": ["Skipped writing again. Third week in a row. Work ate the morning."],
    "2022-03-15": ["Call with Priya about the promotion packet. I want this so badly it scares me."],
    "2022-05-20": ["Grandma called and I let it ring. I was in the middle of a deploy."],
    "2022-06-11": ["Missed Sam's birthday dinner to finish the migration. Sam said it's fine. It didn't sound fine."],
    "2022-09-02": ["Got the promotion. Staff engineer. Felt good for about two days, then flat."],
    "2022-11-19": ["Twisted my left knee at mile 9. Physio is Dr. Okonkwo on Bell Street."],
    "2023-01-01": ["Goals for the year", ["write every morning, for real this time", "call grandma every Sunday", "say no to one project a month"]],
    "2023-02-05": ["Called grandma. She told me about the bakery she ran in her twenties. I never knew."],
    "2023-03-09": ["Tried a pottery class at the community studio. Hands covered in clay, phone in a locker. Best two hours in months."],
    "2023-04-16": ["Forgot to call grandma this Sunday. And last Sunday."],
    "2023-06-30": ["Wrote nothing this month. I keep saying I want to be a writer but I don't write."],
    "2023-08-12": ["Dinner with Sam, first time since spring. I talked about work for an hour and then noticed I hadn't asked a single question."],
    "2023-10-21": ["Grandma died on Thursday. I have four recordings of her voice. I wanted forty."],
    "2023-11-05": ["I don't want to be someone who is always about to have time for people."],
    "2024-01-01": ["Goals for the year", ["no goals about work this year", "dinner with a friend every week", "keep going to pottery"]],
    "2024-02-18": ["Turned down the principal engineer track. Priya was surprised. I was not."],
    "2024-04-07": ["Wrote for an hour about grandma's bakery. First thing I've finished in years."],
    "2024-05-25": ["Weekly dinner with Sam and Lena, eleventh week running. I listened more than I talked."],
    "2024-08-30": ["Snapped at Lena over nothing after the on-call week. I still disappear when work gets loud."],
    "2024-10-13": ["Gave Sam the blue bowl I made. Sam eats cereal out of it every day apparently."],
    "2024-12-20": ["Wrote 14 mornings this month. Not every morning. Fine."],
}

# A second person, kept apart for checking. Don't tune prompts against this one.
OTHER_EVENTS = {
    "2022-01-16": ["Moved into the flat above the bike shop. Boxes everywhere. First place that's only mine."],
    "2022-03-27": ["Dad asked when I'm getting a real job. I changed the subject, like always."],
    "2022-05-08": ["I want to stop apologising before I've said anything."],
    "2022-08-19": ["Quit the agency. No plan. Slept nine hours."],
    "2022-10-30": ["Third rejection for the illustration fellowship. Didn't tell anyone this time."],
    "2023-01-02": ["Things I want from this year", ["finish the picture book", "learn to swim properly", "be honest with Dad"]],
    "2023-03-18": ["Put my face under the water today. Forty years old next spring and I did it."],
    "2023-05-13": ["Noor and I are over. Nobody was cruel, which somehow makes it harder."],
    "2023-07-22": ["Borrowed money from my brother again. He didn't ask why. I wish he had."],
    "2023-11-11": ["Told Dad about the money. He was quiet, then he drove over with soup."],
    "2024-02-03": ["The picture book is done. Forty pages. I cried at the printer's."],
    "2024-04-14": ["A kid at the library asked if I was a real author. I said yes without looking round."],
    "2024-06-29": ["Swam to the buoy and back."],
    "2024-09-07": ["Cancelled on the book group for the fourth time. I keep choosing the quiet flat."],
    "2024-11-23": ["Paid my brother back, all of it. He framed the last cheque."],
}

ROUTINE = [
    "08:30 - 09:10: breakfast", "09:30 - 12:00: work - reviewing the queue service",
    "13:00 - 17:30: work - incident follow up", "18:00 - 18:40: walk around the reservoir",
    "bought oat milk and lightbulbs", "standup ran long", "laundry", "read before bed - [[The Overstory]]",
    "fixed the flaky test in the billing repo", "rain all day", "tried the new noodle place",
]
FILLER = [
    "Reviewed the {a} change with {p}, asked for a smaller diff.", "The {a} alert fired twice, both times a slow disk.",
    "{p} wants the {a} doc by {d}.", "Moved the {a} meeting to {d} because {p} is out.",
    "Read two chapters about {a} systems, notes are in the drive.", "Lunch with {p} near the office, talked about {a}.",
    "Deployed the {a} fix after lunch, no errors so far.", "Asked {p} how {a} sharding works and drew it on paper.",
    "The train was late so I answered {a} email from the platform.", "Need to book the dentist and renew the {a} certificate by {d}.",
]
TOPICS = "billing search queue login export metrics cache storage report payments".split()
COLLEAGUES = "Priya Tomas Ines Marcus Yuki Farid".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday".split()


def ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def build(filler_words: int = 0, seed: int = 7, events: dict = EVENTS) -> list[dict]:
    rng = random.Random(seed)
    count = 0

    def block(text: str, day: date, children=()) -> dict:
        nonlocal count
        count += 1
        stamp = int(datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc).timestamp() * 1000)
        made = {"string": text, "uid": f"u{count:08d}", "create-time": stamp, "edit-time": stamp,
                "edit-user": {":user/uid": "invented"}}
        if children:
            made["children"] = list(children)
        return made

    pages = []
    day = START
    while day <= END:
        children = [block(text, day) for text in rng.sample(ROUTINE, 4)]
        event = events.get(day.isoformat())
        if event:
            nested = [block(t, day) for t in event[1]] if len(event) > 1 else []
            children.insert(rng.randrange(5), block(event[0], day, nested))
        for _ in range(filler_words // 10):
            line = rng.choice(FILLER)
            children.append(block(line.format(a=rng.choice(TOPICS), p=rng.choice(COLLEAGUES), d=rng.choice(DAYS)), day))
        pages.append({"title": f"{MONTHS[day.month - 1]} {ordinal(day.day)}, {day.year}", "children": children})
        day += timedelta(days=1)

    read_on = date(2023, 7, 4)
    pages.append({
        "title": "The Overstory",
        "create-time": 1688472000000,
        "children": [
            block("Highlights", read_on, [block("Invented highlight: the forest keeps its own slow calendar.", read_on)]),
            block("My take", read_on, [block("I envy people who plant things they won't live to see.", read_on)]),
        ],
    })
    rng.shuffle(pages)  # exports are not in date order
    return pages


if __name__ == "__main__":
    words = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    with open(sys.argv[1], "w") as file:
        json.dump(build(words), file)
