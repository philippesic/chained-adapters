from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any


def _fmt_frac(val: Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    return f"\\frac{{{val.numerator}}}{{{val.denominator}}}"


def _gen_prob_no_replace(rng: random.Random, idx: int) -> dict[str, Any]:
    r = rng.randint(3, 12)
    b = rng.randint(3, 12)
    tot = r + b
    ans = Fraction(r * (r - 1), tot * (tot - 1))
    prompt = (
        f"A box contains {r} red marbles and {b} blue marbles. Two marbles are drawn at random "
        "without replacement. Reason step by step, explain the final result in plain language, "
        "and put the exact simplified probability that both marbles are red inside \\boxed{}."
    )
    return {
        "id": f"pmath-prob-{idx:04d}",
        "family": "prob_no_replace",
        "prompt": prompt,
        "answer": _fmt_frac(ans),
    }


def _gen_linear_system(rng: random.Random, idx: int) -> dict[str, Any]:
    x = rng.randint(4, 25)
    y = rng.randint(4, 25)
    a1, b1 = rng.randint(2, 7), rng.randint(2, 7)
    a2, b2 = rng.randint(2, 7), rng.randint(2, 7)
    while a1 * b2 == a2 * b1:
        b2 = rng.randint(2, 8)
    c1 = a1 * x + b1 * y
    c2 = a2 * x + b2 * y
    prompt = (
        f"A shop sells notebooks and pens. Buying {a1} notebooks and {b1} pens costs ${c1}, "
        f"while buying {a2} notebooks and {b2} pens costs ${c2}. Find the cost of one notebook "
        "in dollars. Explain your solution clearly and put the final number inside \\boxed{}."
    )
    return {
        "id": f"pmath-lin-{idx:04d}",
        "family": "linear_system",
        "prompt": prompt,
        "answer": str(x),
    }


def _gen_work_rate(rng: random.Random, idx: int) -> dict[str, Any]:
    a = rng.randint(3, 18)
    b = rng.randint(4, 20)
    ans = Fraction(a * b, a + b)
    prompt = (
        f"Pump A can fill a tank alone in {a} hours, and Pump B can fill the same tank alone "
        f"in {b} hours. Working together at their constant rates, how many hours do they take "
        "to fill the tank? Explain your steps and put the exact simplified answer in hours "
        "inside \\boxed{}."
    )
    return {
        "id": f"pmath-work-{idx:04d}",
        "family": "work_rate",
        "prompt": prompt,
        "answer": _fmt_frac(ans),
    }


def _gen_arith_series(rng: random.Random, idx: int) -> dict[str, Any]:
    a1 = rng.randint(2, 20)
    d = rng.randint(2, 11)
    n = rng.randint(10, 35)
    total = n * (2 * a1 + (n - 1) * d) // 2
    prompt = (
        f"An arithmetic sequence starts with first term {a1} and common difference {d}. "
        f"Compute the sum of its first {n} terms. Explain the formula you used and place "
        "the exact integer sum inside \\boxed{}."
    )
    return {
        "id": f"pmath-seq-{idx:04d}",
        "family": "arith_series",
        "prompt": prompt,
        "answer": str(total),
    }


def _gen_mod_power(rng: random.Random, idx: int) -> dict[str, Any]:
    base = rng.randint(3, 17)
    exp = rng.randint(12, 45)
    mod = rng.choice([7, 9, 11, 13, 17, 19])
    while math.gcd(base, mod) != 1:
        base += 1
    ans = pow(base, exp, mod)
    prompt = (
        f"Find the remainder when {base}^{exp} is divided by {mod}. Explain your modular "
        "arithmetic steps clearly and put the integer remainder (between 0 and "
        f"{mod - 1}) inside \\boxed{{}}."
    )
    return {
        "id": f"pmath-mod-{idx:04d}",
        "family": "mod_power",
        "prompt": prompt,
        "answer": str(ans),
    }


def _gen_mixture(rng: random.Random, idx: int) -> dict[str, Any]:
    v1 = rng.randint(2, 12) * 5
    p1 = rng.choice([10, 15, 20, 25, 30])
    v2 = rng.randint(2, 12) * 5
    p2 = rng.choice([40, 50, 60, 70, 80])
    ans = Fraction(v1 * p1 + v2 * p2, v1 + v2)
    prompt = (
        f"A chemist mixes {v1} liters of a {p1}% salt solution with {v2} liters of a {p2}% "
        "salt solution. What is the exact percentage concentration of salt in the resulting "
        "mixture? Explain clearly and put the exact simplified percentage number (without the "
        "% sign) inside \\boxed{}."
    )
    return {
        "id": f"pmath-mix-{idx:04d}",
        "family": "mixture",
        "prompt": prompt,
        "answer": _fmt_frac(ans),
    }


def _gen_kinematics(rng: random.Random, idx: int) -> dict[str, Any]:
    v0 = rng.randint(4, 24)
    acc = rng.randint(2, 10)
    t = rng.randint(3, 14)
    dist = Fraction(2 * v0 * t + acc * t * t, 2)
    prompt = (
        f"A rover starts at speed {v0} m/s and accelerates uniformly at {acc} m/s^2 for {t} "
        "seconds along a straight track. How many meters does it travel in that time? Explain "
        "the physics formula and put the exact distance in meters inside \\boxed{}."
    )
    return {
        "id": f"pmath-kin-{idx:04d}",
        "family": "kinematics",
        "prompt": prompt,
        "answer": _fmt_frac(dist),
    }


def _gen_combinatorics(rng: random.Random, idx: int) -> dict[str, Any]:
    n = rng.randint(6, 14)
    k = rng.randint(2, min(5, n - 2))
    ans = math.comb(n, k)
    prompt = (
        f"A lab has {n} distinct sensors and must choose a subset of {k} sensors for an "
        "experiment, where order does not matter. How many different subsets are possible? "
        "Explain your calculation and place the exact integer inside \\boxed{}."
    )
    return {
        "id": f"pmath-comb-{idx:04d}",
        "family": "combinatorics",
        "prompt": prompt,
        "answer": str(ans),
    }


def _gen_divisors(rng: random.Random, idx: int) -> dict[str, Any]:
    primes = [
        (2, rng.randint(1, 4)),
        (3, rng.randint(1, 3)),
        (5, rng.randint(0, 2)),
        (7, rng.randint(0, 1)),
    ]
    n = 1
    count = 1
    for p, e in primes:
        n *= p**e
        count *= e + 1
    prompt = (
        f"How many positive integer divisors does {n} have (including 1 and {n})? Show the "
        "prime factorization in plain language and place the exact count inside \\boxed{}."
    )
    return {
        "id": f"pmath-div-{idx:04d}",
        "family": "divisors",
        "prompt": prompt,
        "answer": str(count),
    }


def _gen_pythag(rng: random.Random, idx: int) -> dict[str, Any]:
    m = rng.randint(2, 10)
    n = rng.randint(1, m - 1)
    a = m * m - n * n
    b = 2 * m * n
    c = m * m + n * n
    area = Fraction(a * b, 2)
    prompt = (
        f"A right triangle has legs of length {a} cm and {b} cm (hypotenuse {c} cm). "
        "Compute its perimeter plus its area as a single combined value: first state the "
        "perimeter and area clearly, then put the exact area in square centimeters inside "
        "\\boxed{}."
    )
    return {
        "id": f"pmath-geo-{idx:04d}",
        "family": "right_triangle",
        "prompt": prompt,
        "answer": _fmt_frac(area),
    }


GENERATORS = (
    _gen_prob_no_replace,
    _gen_linear_system,
    _gen_work_rate,
    _gen_arith_series,
    _gen_mod_power,
    _gen_mixture,
    _gen_kinematics,
    _gen_combinatorics,
    _gen_divisors,
    _gen_pythag,
)


def generate_procedural_math(count: int, seed: int = 101) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    idx = 0
    while len(rows) < count:
        gen = GENERATORS[idx % len(GENERATORS)]
        item = gen(rng, idx)
        idx += 1
        if item["prompt"] in seen:
            continue
        seen.add(item["prompt"])
        rows.append(item)
    return rows
