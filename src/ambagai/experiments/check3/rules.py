"""Turn the audits of validation check 3 into pass rules, each with its worst case."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from ambagai.experiments.check3.audit import Audit
from ambagai.experiments.validation import Rule


def _seeds_with(audits: Sequence[Audit], rounds_of: Callable[[Audit], list[int]]) -> str:
    """Name the first wrong round of every seed that has one.

    Args:
        audits: one per seed.
        rounds_of: gives the wrong rounds of an audit.

    Returns:
        For example ``3 rounds: seed 0 from round 12, seed 4 from round 40``.
    """
    wrong = {one.record.seed: rounds_of(one) for one in audits if rounds_of(one)}
    total = sum(map(len, wrong.values()))
    where = ", ".join(f"seed {seed} from round {rounds[0]}" for seed, rounds in wrong.items())
    return f"{total} round{'' if total == 1 else 's'}: {where}"


def _no_round(name: str, audits: Sequence[Audit], rounds_of: Callable[[Audit], list[int]]) -> Rule:
    """Make a rule that accepts no wrong round in any seed.

    Args:
        name: what has to hold.
        audits: one per seed, at least one.
        rounds_of: gives the rounds in which it does not.

    Returns:
        The rule.
    """
    passed = not any(rounds_of(one) for one in audits)
    checked = sum(len(one.rounds) for one in audits)
    return Rule(
        name=name,
        limit="0 rounds",
        found=f"0 of {checked:,} rounds" if passed else _seeds_with(audits, rounds_of),
        passed=passed,
    )


def record_rules(audits: Sequence[Audit]) -> tuple[Rule, ...]:
    """Judge the records of the runs.

    Args:
        audits: one per seed, at least one.

    Returns:
        Five rules. The first two make sure that the records can be judged at all, the next two are
        the promise of Chapter 3, and the last is about what the thesis reports of the floor.
    """
    return (
        _no_round(
            "The round table lists the stations that the simulator drew as online",
            audits,
            lambda one: one.other_online,
        ),
        _no_round(
            "Every round has K different stations, or all online ones when they are fewer",
            audits,
            lambda one: one.wrong_size,
        ),
        _no_round(
            "With at most K stations behind the floor, none of them is left out",
            audits,
            lambda one: one.left_out,
        ),
        _no_round(
            "With more than K behind, the K furthest behind are selected",
            audits,
            lambda one: one.passed_over,
        ),
        _no_round(
            "What the floor logs about itself is what the tables give",
            audits,
            lambda one: one.other_words,
        ),
    )


def wrong_rule(right: Audit, wrong: Mapping[str, Audit]) -> Rule:
    """Judge whether every mistake was caught, and only the mistakes.

    Args:
        right: the replay with the right floor.
        wrong: the audit of every mistake.

    Returns:
        The rule.
    """
    missed = [mistake for mistake, one in wrong.items() if one.accepted]
    problems = [f"accepted: {'; '.join(missed)}"] if missed else []
    if not right.accepted:
        problems.append("the right floor was rejected")
    return Rule(
        name="Floors that are wrong on purpose are rejected, and the right one is not",
        limit="all of them",
        found="; ".join(problems) or f"all {len(wrong)} rejected",
        passed=not problems,
    )
