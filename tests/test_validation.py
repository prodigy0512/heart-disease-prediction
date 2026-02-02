import pandas as pd
from src.heartml.validation import validate_target_binary

def test_validate_target_binary_ok():
    df = pd.DataFrame({"target": [0, 1, 1, 0]})
    validate_target_binary(df, "target")

def test_validate_target_binary_fail():
    df = pd.DataFrame({"target": [0, 2, 1]})
    try:
        validate_target_binary(df, "target")
        assert False, "Expected ValueError"
    except ValueError:
        assert True
