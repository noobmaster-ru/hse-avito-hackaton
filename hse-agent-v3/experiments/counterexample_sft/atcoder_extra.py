"""Exploratory checks for the other nine frozen TrickyBugs tasks.

These tasks were identified AFTER training. Never use them to select a split.
Rules and limits: https://atcoder.jp/contests/{slug.split('_')[0]}/tasks/{slug}?lang=en.
"""

from collections import Counter
from functools import reduce
from itertools import groupby
from math import gcd, isqrt
from operator import xor

import atcoder_oracles as primary
from validators import InputLines, InvalidInput


def mixing(lines):
    n, ma, mb = lines.integers(3, 1, 40)
    if max(ma, mb) > 10 or gcd(ma, mb) != 1:
        raise InvalidInput("ratio must be coprime with both terms in 1..10")
    # Keep only nonempty subsets, indexed by a * Mb - b * Ma.
    costs = {}
    for _ in range(n):
        a, b, cost = lines.integers(3, 1, 100)
        if max(a, b) > 10:
            raise InvalidInput("each ingredient weight must be in 1..10")
        shift = a * mb - b * ma
        next_costs = costs.copy()
        next_costs[shift] = min(next_costs.get(shift, cost), cost)
        for diff, spent in costs.items():
            dest = diff + shift
            next_costs[dest] = min(next_costs.get(dest, spent + cost), spent + cost)
        costs = next_costs
    return costs.get(0, -1)


def rectangles(lines):
    width, a, b = lines.integers(3, 1, 10**5)
    return max(0, abs(a - b) - width)


def bench(lines):
    width, person, gap = lines.integers(3, 1, 10**5)
    if person + 2 * gap > width:
        raise InvalidInput("Y + 2Z exceeds X")
    return (width - gap) // (person + gap)


def good_integer(lines):
    digits = str(lines.integer(1000, 9999))
    return "Yes" if digits[0] == digits[1] == digits[2] or digits[1] == digits[2] == digits[3] else "No"


def perfect_power(lines):
    x = lines.integer(1, 1000)
    best = 1
    for b in range(2, isqrt(x) + 1):
        p = b * b
        while p <= x:
            best = max(best, p)
            p *= b
    return best


def unfair_nim(lines):
    n = lines.integer(2, 300)
    a, b, *rest = lines.integers(n, 1, 10**12)
    target = reduce(xor, rest, 0)
    # Loss for the first mover needs x XOR y == target for the first two piles.
    # x + y = target + 2 * (x AND y). Shared bits must be disjoint from target.
    diff = a + b - target
    shared = diff // 2
    if diff < 0 or diff % 2 or shared & target or shared > a:
        return -1
    # Maximize the remaining x <= a by assigning the free bits from high to low.
    x = shared
    for i in reversed(range(target.bit_length())):
        bit = 1 << i
        if target & bit and x + bit <= a:
            x += bit
    return a - x if x > 0 else -1


def dice(lines):
    n = lines.integer(3, 100)
    longest = streak = 0
    for _ in range(n):
        left, right = lines.integers(2, 1, 6)
        streak = streak + 1 if left == right else 0
        longest = max(longest, streak)
    return "Yes" if longest >= 3 else "No"


def repeats(lines):
    s = lines.word("[a-z]+", 1, 100)
    copies = lines.integer(1, 10**9)
    groups = [len(list(g)) for _, g in groupby(s)]
    if len(groups) == 1:
        return (len(s) * copies) // 2
    total = sum(k // 2 for k in groups) * copies
    if s[0] == s[-1] and groups[0] % 2 == groups[-1] % 2 == 1:
        total += copies - 1
    return total


def together(lines):
    n = lines.integer(1, 100000)
    counts = Counter(lines.integers(n, 0, 99999))
    return max(counts[k] + counts[k + 1] + counts[k + 2] for k in counts)


EXTRA = {
    "abc054_d": mixing,
    "abc056_b": rectangles,
    "abc078_b": bench,
    "abc079_a": good_integer,
    "abc097_b": perfect_power,
    "abc172_f": unfair_nim,
    "abc179_b": dice,
    "agc039_a": repeats,
    "arc082_a": together,
}
ORACLES = {**primary.ORACLES, **EXTRA}
SMALL_MEMORY = {"abc054_d", "abc056_b", "abc078_b", "abc079_a", "arc082_a"}
LIMITS = {**primary.LIMITS, **{s: (2, (256 if s in SMALL_MEMORY else 1024) * 1024**2) for s in EXTRA}}


def evaluate(slug, stdin):
    if slug not in EXTRA:
        return primary.evaluate(slug, stdin)
    lines = InputLines(stdin)
    answer = EXTRA[slug](lines)
    lines.finish()
    return f"{answer}\n"


def outputs_match(slug, expected, actual):
    if slug not in EXTRA:
        return primary.outputs_match(slug, expected, actual)
    return isinstance(actual, str) and actual.isascii() and actual.split() == expected.split()
