"""Deterministic evaluation primitives that do not require a model provider."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    input: str
    expected: str


@dataclass(frozen=True, slots=True)
class EvalResult:
    case_id: str
    actual: str
    expected: str
    passed: bool


def evaluate_exact_match(
    cases: Iterable[EvalCase],
    predict: Callable[[str], str],
    normalize: Callable[[str], str] = lambda value: value.strip().casefold(),
) -> list[EvalResult]:
    """Run a prediction function over cases and compare normalized outputs."""
    results: list[EvalResult] = []
    for case in cases:
        actual = predict(case.input)
        if not isinstance(actual, str):
            raise TypeError(f"Predictor returned non-string output for case {case.case_id}")
        results.append(
            EvalResult(
                case_id=case.case_id,
                actual=actual,
                expected=case.expected,
                passed=normalize(actual) == normalize(case.expected),
            )
        )
    return results
