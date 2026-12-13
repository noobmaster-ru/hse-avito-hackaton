"""Independent exact-answer oracles for the predeclared TrickyBugs execution holdout.

The authors identify Python submissions for these tasks in the TrickyBugs README
(agc004_a) and Table 7 of https://chenzhenpeng18.github.io/papers/ISSTA23_OJ.pdf.
Input grammars, output spelling and resource limits follow the official English
statements at https://atcoder.jp/contests/{contest}/tasks/{slug}?lang=en.
"""
import re

from validators import InputLines, InvalidInput


def divide_cuboid(lines):
    sides = lines.integers(3, 2, 10**9)
    if any(n % 2 == 0 for n in sides):
        return 0
    # Cutting the longest odd side in half leaves a difference of one face.
    a, b, _ = sorted(sides)
    return a * b


def multiplication_table(lines):
    n = lines.integer(1, 100)
    return "Yes" if any(n % i == 0 and n // i <= 9 for i in range(1, 10)) else "No"


def one_swap(lines):
    n = lines.integer(2, 50)
    values = lines.integers(n, 1, n)
    if len(set(values)) != n:
        raise InvalidInput("input must be a permutation of 1 through N")
    misplaced = sum(value != position for position, value in enumerate(values, 1))
    return "YES" if misplaced <= 2 else "NO"


def airplane(lines):
    durations = lines.integers(3, 1, 100)
    return sum(durations) - max(durations)


def guess_number(lines):
    width, count = lines.integers(2, 0, 5)
    if not 1 <= width <= 3:
        raise InvalidInput("N must be between 1 and 3")
    constraints = [lines.integers(2, 0, 9) for _ in range(count)]
    if any(not 1 <= position <= width for position, _ in constraints):
        raise InvalidInput("digit position outside 1 through N")
    first = 0 if width == 1 else 10 ** (width - 1)
    for candidate in range(first, 10**width):
        digits = str(candidate)
        if all(digits[position - 1] == str(digit) for position, digit in constraints):
            return candidate
    return -1


def multiplication_three(lines):
    # B has exactly two digits after the decimal point. Keep exact hundredths.
    fields = re.fullmatch(r"(0|[1-9][0-9]{0,15}) ([0-9])\.([0-9]{2})", lines.line())
    if not fields or int(fields[1]) > 10**15:
        raise InvalidInput("expected an integer A in [0, 10^15] and B in 0.00 through 9.99")
    hundredths = int(fields[2]) * 100 + int(fields[3])
    return int(fields[1]) * hundredths // 100


def cookie_exchanges(lines):
    a, b, c = lines.integers(3, 1, 10**9)
    if a == b == c and a % 2 == 0:
        return -1
    rounds = 0
    # For unequal even triples the max-min range halves each round.
    while a % 2 == b % 2 == c % 2 == 0:
        a, b, c = (b + c) // 2, (a + c) // 2, (a + b) // 2
        rounds += 1
    return rounds


def five_hundred_yen(lines):
    coins, price = lines.integers(2, 1, 10**5)
    if coins > 100:
        raise InvalidInput("K must be between 1 and 100")
    return "Yes" if 500 * coins >= price else "No"


ORACLES = {
    "abc129_a": airplane,
    "abc135_b": one_swap,
    "abc144_b": multiplication_table,
    "abc150_a": five_hundred_yen,
    "abc157_c": guess_number,
    "abc169_c": multiplication_three,
    "agc004_a": divide_cuboid,
    "agc014_a": cookie_exchanges,
}
HOLDOUT_SLUGS = tuple(sorted(ORACLES))
LIMITS = {slug: (2, (256 if slug.startswith("agc") else 1024) * 1024**2) for slug in HOLDOUT_SLUGS}


def evaluate(slug, stdin):
    """Return canonical stdout or raise ValueError on an unsupported or malformed input."""
    if slug not in ORACLES:
        raise ValueError(f"No AtCoder oracle for {slug}")
    lines = InputLines(stdin)
    answer = ORACLES[slug](lines)
    lines.finish()
    return f"{answer}\n"


def outputs_match(slug, expected, actual):
    """Single exact, case-sensitive answer token, permitting ASCII output whitespace."""
    if slug not in ORACLES:
        raise ValueError(f"No AtCoder output checker for {slug}")
    return isinstance(actual, str) and actual.isascii() and actual.split() == expected.split()
