"""Offline study planner. All dates are local calendar dates."""
import argparse
import csv
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class Topic:
    name: str
    minutes: int
    priority: int
    last: date | None = None
    streak: int = 0


@dataclass(frozen=True)
class Review:
    topic: Topic
    risk: float

    @property
    def score(self):
        return self.topic.priority * self.risk


def rows(path, columns):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, []) != columns.split(","):
            raise ValueError(f"{path} needs header {columns}")
        for line, row in enumerate(reader, 2):
            if len(row) != len(columns.split(",")) or not all(x.strip() for x in row):
                raise ValueError(f"{path} row {line} has missing or extra fields")
            yield tuple(x.strip() for x in row)


def features(topic, day):
    gap = (day - topic.last).days
    return (1, math.log1p(gap), math.log1p(topic.streak))


def predict(weights, x):
    logit = sum(w * v for w, v in zip(weights, x))
    return 1 / (1 + math.exp(-max(-40, min(40, logit))))


def train(deck, history, day):
    topics = {}
    for name, minutes, priority in rows(deck, "topic,minutes,priority"):
        if name in topics or not 1 <= int(minutes) <= 240 or not 1 <= int(priority) <= 5:
            raise ValueError(f"Duplicate topic or invalid minutes/priority for {name}")
        topics[name] = Topic(name, int(minutes), int(priority))
    if not topics:
        raise ValueError("Empty topic list")

    weights = [1.5, -1.0, 0.8]
    examples = 0
    for stamp, name, result in sorted(rows(history, "date,topic,recalled")):
        when = date.fromisoformat(stamp)
        if when.isoformat() != stamp or when > day or name not in topics or result not in ("0", "1"):
            raise ValueError(f"Invalid review for {name} on {stamp}")
        topic = topics[name]
        if when == topic.last:
            raise ValueError(f"Duplicate review for {name} on {stamp}")
        # Predict from the state before the answer, then learn from the answer.
        if topic.last:
            x = features(topic, when)
            error = int(result) - predict(weights, x)
            rate = 0.25 / (1 + sum(v*v for v in x))
            weights = [w + rate * error * v for w, v in zip(weights, x)]
            weights[1] = min(-0.05, weights[1])
            weights[2] = max(0, weights[2])
            examples += 1
        streak = topic.streak + 1 if result == "1" else 0
        topics[name] = Topic(name, topic.minutes, topic.priority, when, streak)
    return topics, weights, examples


def candidates(topics, weights, day):
    for topic in topics.values():
        if topic.last == day:
            continue
        risk = 1 - predict(weights, features(topic, day)) if topic.last else 1.0
        yield Review(topic, risk)


def choose(items, budget):
    """Exact 0/1 knapsack. One byte per item/capacity stores each decision."""
    if not 1 <= budget <= 240:
        raise ValueError("Budget must be 1–240 minutes")
    best = [0.0] * (budget + 1)
    decisions = []
    for item in items:
        take = bytearray(budget + 1)
        cost = item.topic.minutes
        # Descending capacity keeps every source in the previous item's row.
        for cap in range(budget, cost - 1, -1):
            score = best[cap - cost] + item.score
            if score > best[cap]:
                best[cap] = score
                take[cap] = 1
        decisions.append((item, take))
    picked = []
    for item, take in reversed(decisions):
        if take[budget]:
            picked.append(item)
            budget -= item.topic.minutes
    return sorted(reversed(picked), key=lambda r: -r.score)


def plan(deck, history, day, budget):
    topics, weights, count = train(deck, history, day)
    options = list(candidates(topics, weights, day))
    picked = choose(options, budget)
    used = sum(r.topic.minutes for r in picked)
    yield f"RecallBudget | {day} | {used}/{budget} min | {count} training examples"
    for r in picked:
        t = r.topic
        reason = f"{(day-t.last).days}d gap, {r.risk:.0%} estimated miss" if t.last else "new topic"
        yield f"{t.minutes:3} min | {t.name} | priority {t.priority} | {reason}"
    if not picked:
        yield "No topic fits." if options else "All topics reviewed today."
    yield f"Deferred: {len(options)-len(picked)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", type=Path, default=Path("topics.csv"))
    parser.add_argument("--history", type=Path, default=Path("reviews.csv"))
    parser.add_argument("--day", type=date.fromisoformat, default=date.today())
    parser.add_argument("--minutes", type=int, default=15)
    args = parser.parse_args()
    try:
        print(*plan(args.deck, args.history, args.day, args.minutes), sep="\n")
    except (ValueError, OSError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
