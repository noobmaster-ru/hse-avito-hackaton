"""Line-oriented input contracts and independent oracles for the pilot.

Each catalogue key is a Codeforces problem ID. Its source statement is
https://codeforces.com/problemset/problem/<contest>/<index>.
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Iterator


class InvalidInput(ValueError):
    """The candidate violates an input format or a task constraint."""


class InputLines:
    def __init__(self, stdin: str):
        # The largest canonical input in this catalogue is under 2 MB. This
        # outer bound protects the trusted judge from malformed model output.
        if len(stdin) > 4_000_000 or not stdin.isascii():
            raise InvalidInput("input exceeds catalogue size bound or contains non-ASCII")
        self.lines = stdin.replace("\r\n", "\n").removesuffix("\n").split("\n")
        self.position = 0
        self.characters = 0
        self.word_count = 0

    def line(self) -> str:
        if self.position >= len(self.lines):
            raise InvalidInput("missing line")
        value = self.lines[self.position]
        self.position += 1
        return value

    def integers(self, count: int, low: int, high: int) -> list[int]:
        # A single ASCII space between numbers is the contest input format.
        parts = self.line().split(" ")
        if len(parts) != count:
            raise InvalidInput("wrong number of integer fields on a line")
        result = []
        for part in parts:
            if len(part) > len(str(high)) or not re.fullmatch(r"0|[1-9][0-9]*", part):
                raise InvalidInput("expected a canonical decimal integer")
            number = int(part)
            if not low <= number <= high:
                raise InvalidInput("integer outside statement bounds")
            result.append(number)
        return result

    def integer(self, low: int, high: int) -> int:
        return self.integers(1, low, high)[0]

    def word(self, alphabet: str, low: int, high: int) -> str:
        word = self.line()
        if not low <= len(word) <= high or not re.fullmatch(alphabet, word):
            raise InvalidInput("wrong word length or alphabet")
        self.characters += len(word)
        self.word_count += 1
        return word

    def finish(self) -> None:
        if self.position != len(self.lines):
            raise InvalidInput("extra input after final case")


def polycarp_coins(lines: InputLines) -> str:
    n = lines.integer(1, 10**9)
    # |c1 - c2| = |n - 3*c2|. For integral n, n/3 is never a half-integer,
    # so the nearest feasible count of two-burle coins is unique.
    twos = (n + 1) // 3
    return f"{n - 2 * twos} {twos}"


def wonderful_coloring(lines: InputLines) -> int:
    counts = Counter(lines.word("[a-z]+", 1, 50))
    return sum(min(2, n) for n in counts.values()) // 2


def interesting_story(lines: InputLines) -> int:
    n = lines.integer(1, 200_000)
    if lines.word_count + n > 200_000:
        raise InvalidInput("total word count exceeds 200000")
    words = [lines.word("[a-e]+", 1, 400_000) for _ in range(n)]
    if lines.characters > 400_000:
        raise InvalidInput("total length over all words exceeds 400000")
    longest = 0
    for letter in "abcde":
        scores = sorted((2 * word.count(letter) - len(word) for word in words), reverse=True)
        balance = 0
        for size, score in enumerate(scores, 1):
            balance += score
            if balance <= 0:
                break
            longest = max(longest, size)
    return longest


def domino_easy(lines: InputLines) -> str:
    n, m, horizontal = lines.integers(3, 0, 5000)
    if not (1 <= n <= 100 and 1 <= m <= 100) or n * m % 2 or horizontal > n * m // 2:
        raise InvalidInput("invalid board dimensions or horizontal count")
    if n % 2:
        # An unpaired row requires at least m/2 horizontal dominoes.
        horizontal -= m // 2
        n -= 1
    # An unpaired column consumes only vertical dominoes. Every remaining
    # 2x2 square can contribute zero or two horizontal dominoes.
    m -= m % 2
    feasible = 0 <= horizontal <= n * m // 2 and horizontal % 2 == 0
    return "YES" if feasible else "NO"


def subsequence_permutation(lines: InputLines) -> int:
    n = lines.integer(1, 40)
    word = lines.word("[a-z]+", n, n)
    return sum(a != b for a, b in zip(word, sorted(word)))


def digits_sum(lines: InputLines) -> int:
    n = lines.integer(1, 10**9)
    return (n + 1) // 10  # adding one decreases the digit sum exactly at x ending in 9


def backspace(lines: InputLines) -> str:
    source = lines.word("[a-z]+", 1, 100_000)
    target = lines.word("[a-z]+", 1, 100_000)
    if lines.characters > 200_000:
        raise InvalidInput("total length over all strings exceeds 200000")
    i, j = len(source) - 1, len(target) - 1
    while i >= 0 and j >= 0:
        if source[i] == target[j]:
            i -= 1
            j -= 1
        else:
            # Remove a pair: an unused source character followed by backspace.
            i -= 2
    return "YES" if j < 0 else "NO"


# Exactly 18 of every 30 integers satisfy both filters.
_LIKED = [x for x in range(1, 1701) if x % 3 and x % 10 != 3]


def dislike_of_threes(lines: InputLines) -> int:
    return _LIKED[lines.integer(1, 1000) - 1]


def whos_opposite(lines: InputLines) -> int:
    a, b, c = lines.integers(3, 1, 10**8)
    if len({a, b, c}) != 3:
        raise InvalidInput("a, b, c must be pairwise distinct")
    half = abs(a - b)  # opposite numbers uniquely determine the circle size
    if max(a, b, c) > 2 * half:
        return -1
    return (c - 1 + half) % (2 * half) + 1


def infinity_table(lines: InputLines) -> str:
    k = lines.integer(1, 10**9)
    side = math.isqrt(k - 1) + 1
    offset = k - (side - 1) ** 2
    if offset <= side:
        return f"{offset} {side}"
    return f"{side} {2 * side - offset}"


def miracle_and_sleeper(lines: InputLines) -> int:
    l, r = lines.integers(2, 1, 10**9)
    if l > r:
        raise InvalidInput("interval endpoints are reversed")
    return r % max(l, r // 2 + 1)


def median_maximization(lines: InputLines) -> int:
    n, total = lines.integers(2, 1, 10**9)
    return total // (n // 2 + 1)


def another_sorting_problem(lines: InputLines) -> str:
    n, m = lines.integers(2, 1, 10**6)
    if n * m > 10**6:
        raise InvalidInput("n * m exceeds 1000000")
    titles = [lines.word("[A-Z]+", m, m) for _ in range(n)]
    if len(set(titles)) != n:
        raise InvalidInput("titles must be pairwise distinct")
    # Complement the even-position ASCII letters to reverse their order.
    def key(index: int) -> bytes:
        value = bytearray(titles[index], "ascii")
        value[1::2] = bytes(155 - b for b in value[1::2])  # ord('A') + ord('Z')
        return bytes(value)

    return " ".join(str(i + 1) for i in sorted(range(n), key=key))


def casimir(lines: InputLines) -> str:
    word = lines.word("[ABC]+", 1, 50)
    return "YES" if word.count("B") * 2 == len(word) else "NO"


def luntik(lines: InputLines) -> int:
    a, b, c = lines.integers(3, 1, 10**9)
    # With at least one of each denomination, all sums from 0 to total
    # are attainable (each new coin is <= 1 + sum of the preceding coins).
    return (a + 2 * b + 3 * c) % 2


def flower(lines: InputLines) -> int:
    n = lines.integer(1, 100)
    days = lines.integers(n, 0, 1)
    height = 1
    previous = None
    for watered in days:
        if watered == previous == 0:
            return -1
        if watered:
            height += 5 if previous == 1 else 1
        previous = watered
    return height


def elections(lines: InputLines) -> str:
    votes = lines.integers(3, 0, 10**9)
    result = []
    for i, current in enumerate(votes):
        competitor = max(votes[(i + 1) % 3], votes[(i + 2) % 3])
        result.append(str(max(0, competitor + 1 - current)))
    return " ".join(result)


# None denotes one problem instance with no leading test count.
_CATALOGUE: dict[str, tuple[int | None, Callable[[InputLines], str | int]]] = {
    "1551A": (10_000, polycarp_coins),
    "1551B1": (1000, wonderful_coloring),
    "1551C": (5000, interesting_story),
    "1551D1": (10, domino_easy),
    "1552A": (1000, subsequence_permutation),
    "1553A": (1000, digits_sum),
    "1553D": (100_000, backspace),
    "1560A": (100, dislike_of_threes),
    "1560B": (10_000, whos_opposite),
    "1560C": (100, infinity_table),
    "1562A": (10_000, miracle_and_sleeper),
    "1566A": (10_000, median_maximization),
    "1575A": (None, another_sorting_problem),
    "1579A": (1000, casimir),
    "1582A": (1000, luntik),
    "1585A": (100, flower),
    "1593A": (10_000, elections),
}


def supported_ids() -> frozenset[str]:
    return frozenset(_CATALOGUE)


def _read_cases(problem_id: str, lines: InputLines) -> Iterator[tuple[int, int, str]]:
    limit, solve = _CATALOGUE[problem_id]
    count = 1 if limit is None else lines.integer(1, limit)
    for _ in range(count):
        begin = lines.position
        answer = str(solve(lines)) + "\n"
        yield begin, lines.position, answer
    lines.finish()


def judge_input(problem_id: str, stdin: str) -> str:
    return "".join(answer for _, _, answer in _read_cases(problem_id, InputLines(stdin)))


def split_cases(problem_id: str, stdin: str) -> Iterator[tuple[str, str]]:
    """Extract valid single-case inputs and outputs, using LF and a final newline.

    Validate the full parent, including aggregate bounds, before yielding any
    of its cases. Each body contains exactly the original sequence of fields.
    """
    lines = InputLines(stdin)
    parsed = list(_read_cases(problem_id, lines))
    prefix = "" if _CATALOGUE[problem_id][0] is None else "1\n"
    for start, end, answer in parsed:
        yield prefix + "\n".join(lines.lines[start:end]) + "\n", answer


def _integer_token(token: str) -> str:
    # Normalize without converting unbounded contestant stdout to a bigint.
    if not re.fullmatch(r"[+-]?[0-9]+", token):
        return token
    digits = token.lstrip("+-").lstrip("0") or "0"
    return "-" + digits if token.startswith("-") and digits != "0" else digits


def outputs_equal(problem_id: str, actual_stdout: str, expected_stdout: str) -> bool:
    actual, expected = actual_stdout.split(), expected_stdout.split()
    if len(actual) != len(expected):
        return False
    if problem_id in {"1551D1", "1553D", "1579A"}:
        return all(a.isascii() and a.upper() == b.upper() for a, b in zip(actual, expected))
    return all(_integer_token(a) == _integer_token(b) for a, b in zip(actual, expected))
