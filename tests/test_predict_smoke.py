import pandas as pd
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def test_predict_proba_smoke():
    X = pd.DataFrame({"a": [1, 2, 3], "b": [0, 1, 0]})
    y = np.array([0, 1, 0])

    pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("sc", StandardScaler(with_mean=False)),
        ("clf", DummyClassifier(strategy="prior")),
    ])
    pipe.fit(X, y)
    p = pipe.predict_proba(X)[:, 1]
    assert len(p) == 3
