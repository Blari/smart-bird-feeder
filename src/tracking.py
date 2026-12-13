"""Экспериментальный подсчёт траекторий в пределах одного эпизода."""
from collections import Counter
from dataclasses import dataclass, field
from math import hypot


@dataclass
class Track:
    first: object
    last: object
    box: object
    frames: int = 0
    votes: Counter = field(default_factory=Counter)
    scores: Counter = field(default_factory=Counter)

    def update(self, now, box):
        self.last = now
        self.box = box
        self.frames += 1
        if box.custom_name:
            self.votes[box.custom_name] += 1
            self.scores[box.custom_name] += box.custom_conf

    def row(self, i):
        name = self.votes.most_common(1)[0][0] if self.votes else ""
        conf = round(self.scores[name] / self.votes[name], 3) if name else None
        return (i, self.first.isoformat(timespec="milliseconds"), self.last.isoformat(timespec="milliseconds"),
                self.frames, name, conf)


def distance(a, b):
    # Смещение центров в долях средней диагонали рамок.
    scale = hypot(a.x2 - a.x1, a.y2 - a.y1) + hypot(b.x2 - b.x1, b.y2 - b.y1)
    return hypot(a.x1 + a.x2 - b.x1 - b.x2, a.y1 + a.y2 - b.y1 - b.y2) / max(scale, 1)


def associate(tracks, now, boxes):
    pairs = []
    for i, t in enumerate(tracks):
        if (now - t.last).total_seconds() > 2.5:
            continue
        for j, b in enumerate(boxes):
            score = distance(t.box, b)
            if score <= .65:
                if b.custom_name and t.box.custom_name and b.custom_name != t.box.custom_name:
                    score += .2
                pairs.append((score, i, j))
    used, assigned = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used and j not in assigned:
            tracks[i].update(now, boxes[j])
            used.add(i)
            assigned.add(j)
    for j, box in enumerate(boxes):
        if j not in assigned:
            tracks.append(Track(now, now, box))
            tracks[-1].update(now, box)


def confirmed(tracks):
    return [t.row(i) for i, t in enumerate(tracks, 1) if t.frames >= 2]
