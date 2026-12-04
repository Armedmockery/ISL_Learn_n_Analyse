"""Tests verifying preservation and correctness of Member 1's composition rules."""

import ast
import pandas as pd
import pytest

from src.numbers.composition_rules import SIGN_CLASSES, compose
from src.numbers.config import COMPOSITION_TESTS_PATH


def test_sign_classes_canonical_14():
    assert len(SIGN_CLASSES) == 14
    expected = [str(n) for n in range(10)] + ["Hundred", "Thousand", "Lakh", "Crore"]
    assert SIGN_CLASSES == expected


def test_composition_tests_csv_cases():
    df = pd.read_csv(COMPOSITION_TESTS_PATH)
    assert not df.empty
    for row in df.itertuples(index=False):
        tokens = ast.literal_eval(row.tokens)
        assert compose(tokens) == int(row.expected), f"Failed on case: {row.case}"


def test_compose_aliases_and_unknown_token():
    assert compose(["One", "Zero", "Thousand"]) == 10000
    with pytest.raises(ValueError, match="Unknown sign"):
        compose(["1", "000"])
