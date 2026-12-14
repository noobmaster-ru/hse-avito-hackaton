"""Independent, line-oriented input contracts and mathematical answers for the held-out tasks."""

from collections import Counter, deque
from math import gcd, isqrt
from pathlib import Path
import sys
import re

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from validators import InputLines, InvalidInput  # noqa: E402

MULTI = {
    "1545_A": 50,
    "1454_B": 20000,
    "1462_A": 300,
    "1263_A": 1000,
    "1566_B": 10000,
    "1304_A": 1000,
    "1550_A": 5000,
    "1469_A": 1000,
    "1535_A": 10000,
    "1514_A": 100,
}
YESNO = {"980_A", "1545_A", "1231_A", "761_A", "349_A", "1469_A", "192_A", "1535_A", "1514_A"}
# Conservative case folding on verdict words cannot create spurious wrong answers.
FOLD = YESNO | {"1030_A"}


def require(ok):
    if not ok:
        raise InvalidInput("Task constraint violated")


def yn(value):
    return "YES" if value else "NO"


def one(task, lines):
    number = lines.integer
    numbers = lines.integers
    word = lines.word
    if task == "879_A":
        day = 0
        for _ in range(number(1, 1000)):
            start, gap = numbers(2, 1, 1000)
            day = start + max(0, (day - start) // gap + 1) * gap
        return day
    if task == "131_A":
        s = word("[A-Za-z]+", 1, 100)
        return s.swapcase() if all(c.isupper() for c in s[1:]) else s
    if task == "980_A":
        s = word("[-o]+", 3, 100)
        return yn(not s.count("o") or s.count("-") % s.count("o") == 0)
    if task == "66_B":
        n = number(1, 1000)
        a = numbers(n, 1, 1000)
        left = 0
        best = 1
        for i in range(n):
            if i and a[i] < a[i - 1]:
                left = i
            j = i
            while j + 1 < n and a[j + 1] <= a[j]:
                j += 1
            best = max(best, j - left + 1)
        return best
    if task == "1545_A":
        n = number(1, 100000)
        lines.characters += n
        require(lines.characters <= 100000)
        a = numbers(n, 1, 100000)
        return yn(sorted(a[::2]) == sorted(a)[::2])
    if task == "1231_A":
        a = numbers(4, 1, 100)
        return yn(any(2 * sum(x for j, x in enumerate(a) if k >> j & 1) == sum(a) for k in range(1, 15)))
    if task == "1133_B":
        n, k = numbers(2, 1, 200000)
        require(k <= 100)
        counts = Counter(x % k for x in numbers(n, 1, 10**9))
        usable = 0
        for r in range(k):
            other = (-r) % k
            if r == other:
                usable += counts[r] // 2 * 2
            elif r < other:
                usable += 2 * min(counts[r], counts[other])
        return usable
    if task == "59_A":
        s = word("[A-Za-z]+", 1, 100)
        return s.upper() if sum(c.isupper() for c in s) * 2 > len(s) else s.lower()
    if task == "761_A":
        a, b = numbers(2, 0, 100)
        return yn(a + b > 0 and abs(a - b) <= 1)
    if task == "918_A":
        n = number(1, 1000)
        a, b = 1, 1
        outcome = ["o"] * n
        while a <= n:
            outcome[a - 1] = "O"
            a, b = b, a + b
        return "".join(outcome)
    if task == "349_A":
        a = numbers(number(1, 100000), 25, 100)
        require(set(a) <= {25, 50, 100})
        small = medium = 0
        for bill in a:
            if bill == 25:
                small += 1
            elif bill == 50:
                small -= 1
                medium += 1
            elif medium:
                medium -= 1
                small -= 1
            else:
                small -= 3
            if small < 0:
                return "NO"
        return "YES"
    if task == "1454_B":
        n = number(1, 200000)
        lines.characters += n
        require(lines.characters <= 200000)
        a = numbers(n, 1, n)
        low = min((x for x, c in Counter(a).items() if c == 1), default=None)
        return a.index(low) + 1 if low is not None else -1
    if task == "381_A":
        n = number(1, 1000)
        a = deque(numbers(n, 1, 1000))
        require(len(set(a)) == n)
        scores = [0, 0]
        for j in range(n):
            scores[j % 2] += a.pop() if a[-1] > a[0] else a.popleft()
        return scores
    if task == "227_B":
        n = number(1, 100000)
        a = numbers(n, 1, n)
        require(len(set(a)) == n)
        pos = {x: j for j, x in enumerate(a, 1)}
        m = number(1, 100000)
        first = sum(pos[x] for x in numbers(m, 1, n))
        return [first, m * (n + 1) - first]
    if task == "465_B":
        a = numbers(number(1, 1000), 0, 1)
        indexes = [i for i, v in enumerate(a) if v]
        return len(indexes) + sum(x + 1 < y for x, y in zip(indexes, indexes[1:]))
    if task == "1462_A":
        n = number(1, 300)
        a = deque(numbers(n, 1, 10**9))
        return [a.pop() if i % 2 else a.popleft() for i in range(n)]
    if task == "1263_A":
        a = numbers(3, 1, 10**8)
        return min(sum(a) // 2, sum(a) - max(a))
    if task == "732_A":
        k, r = numbers(2, 1, 1000)
        require(r <= 9)
        return next(x for x in range(1, 11) if k * x % 10 in {0, r})
    if task == "137_B":
        n = number(1, 5000)
        return n - len({x for x in numbers(n, 1, 5000) if x <= n})
    if task == "580_A":
        a = numbers(number(1, 100000), 1, 10**9)
        best = run = 1
        for x, y in zip(a, a[1:]):
            run = run + 1 if x <= y else 1
            best = max(best, run)
        return best
    if task == "1204_B":
        n, left, right = numbers(3, 1, 1000)
        require(left <= right <= min(20, n))
        return [2**left - 1 + n - left, 2**right - 1 + (n - right) * 2 ** (right - 1)]
    if task == "1566_B":
        s = word("[01]+", 1, 100000)
        require(lines.characters <= 100000)
        return min(2, ("1" + s).count("10"))
    if task == "915_B":
        n, p, left, right = numbers(4, 1, 100)
        require(p <= n and left <= right <= n)
        if left == 1 and right == n:
            return 0
        if left == 1:
            return abs(p - right) + 1
        if right == n:
            return abs(p - left) + 1
        return min(abs(p - left), abs(p - right)) + right - left + 2
    if task == "248_A":
        n = number(2, 10000)
        columns = zip(*(numbers(2, 0, 1) for _ in range(n)))
        return sum(min(sum(col), n - sum(col)) for col in columns)
    if task == "818_A":
        n, k = numbers(2, 1, 10**12)
        d = n // (2 * (k + 1))
        return [d, d * k, n - d * (k + 1)]
    if task == "1037_A":
        return number(1, 10**9).bit_length()
    if task == "1030_A":
        return "HARD" if any(numbers(number(1, 100), 0, 1)) else "EASY"
    if task == "938_A":
        n = number(1, 100)
        return re.sub("([aeiouy])[aeiouy]*", r"\1", word("[a-z]+", n, n))
    if task == "873_B":
        n = number(1, 100000)
        s = word("[01]+", n, n)
        start = {0: 0}
        balance = best = 0
        for i, c in enumerate(s, 1):
            balance += 1 if c == "1" else -1
            best = max(best, i - start.setdefault(balance, i))
        return best
    if task == "144_A":
        n = number(2, 100)
        a = numbers(n, 1, 100)
        x, y = a.index(max(a)), a[::-1].index(min(a))
        return x + y - int(x + y >= n)
    if task == "1304_A":
        x, y, a, b = numbers(4, 0, 10**9)
        require(x < y and min(a, b) > 0)
        d, r = divmod(y - x, a + b)
        return -1 if r else d
    if task == "1550_A":
        return isqrt(number(1, 5000) - 1) + 1
    if task == "746_B":
        n = number(1, 2000)
        result = deque()
        for i, c in enumerate(word("[a-z]+", n, n)):
            if (n - i) % 2:
                result.append(c)
            else:
                result.appendleft(c)
        return "".join(result)
    if task == "1469_A":
        s = word("[()?]+", 2, 100)
        require(s.count("(") == s.count(")") == 1)
        return yn(len(s) % 2 == 0 and s[0] != ")" and s[-1] != "(")
    if task == "192_A":
        n = number(1, 10**9)
        k = isqrt(2 * n)
        terms = {j * (j + 1) // 2 for j in range(1, k + 1)}
        return yn(any(n - t in terms for t in terms))
    if task == "371_A":
        n, k = numbers(2, 1, 100)
        require(n % k == 0)
        a = numbers(n, 1, 2)
        return sum(min(a[j::k].count(1), a[j::k].count(2)) for j in range(k))
    if task == "1535_A":
        a = numbers(4, 1, 100)
        require(len(set(a)) == 4)
        return yn(sorted([max(a[:2]), max(a[2:])]) == sorted(a)[2:])
    if task == "415_A":
        n, m = numbers(2, 1, 100)
        buttons = numbers(m, 1, n)
        require(1 in buttons and len(set(buttons)) == m)
        return [next(x for x in buttons if x <= k) for k in range(1, n + 1)]
    if task == "23_A":
        s = word("[a-z]+", 1, 100)
        for k in range(len(s) - 1, 0, -1):
            if len({s[i : i + k] for i in range(len(s) - k + 1)}) < len(s) - k + 1:
                return k
        return 0
    if task == "1020_B":
        n = number(1, 1000)
        a = numbers(n, 1, n)
        result = []
        for i in range(1, n + 1):
            seen = set()
            while i not in seen:
                seen.add(i)
                i = a[i - 1]
            result.append(i)
        return result
    if task == "535_B":
        text = word("[47]+", 1, 9)
        return 2 ** len(text) - 1 + int(text.replace("4", "0").replace("7", "1"), 2)
    if task == "26_B":
        opened = length = 0
        for c in word("[()]+", 1, 10**6):
            if c == "(":
                opened += 1
            elif opened:
                length += 2
                opened -= 1
        return length
    if task == "1514_A":
        a = numbers(number(1, 100), 1, 10000)
        return yn(any(isqrt(x) ** 2 != x for x in a))
    if task == "534_B":
        a, b = numbers(2, 1, 100)
        n, d = numbers(2, 0, 100)
        require(n >= 2 and d <= 10 and abs(a - b) <= d * (n - 1))
        return sum(min(a + d * i, b + d * (n - 1 - i)) for i in range(n))
    if task == "119_A":
        a, b, n = numbers(3, 1, 100)
        turn = 0
        while n:
            n -= gcd((a, b)[turn], n)
            turn = 1 - turn
        return 1 - turn
    raise KeyError(task)


def oracle(task, text):
    lines = InputLines(text)
    count = lines.integer(1, MULTI[task]) if task in MULTI else 1
    answers = []
    for _ in range(count):
        result = one(task, lines)
        answers.append(" ".join(map(str, result)) if isinstance(result, list) else str(result))
    lines.finish()
    return "\n".join(answers)


def same(task, actual, expected):
    if task in FOLD:
        actual, expected = actual.casefold(), expected.casefold()
    return actual.split() == expected.split()
