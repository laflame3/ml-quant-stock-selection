import numpy as np
import pandas as pd

from ml_quant.factors import FEATURE_COLUMNS
from ml_quant.research import _make_model


def test_preprocessing_statistics_come_only_from_fit_data() -> None:
    train = pd.DataFrame({column: [1.0, np.nan, 3.0] for column in FEATURE_COLUMNS})
    model = _make_model("ridge", seed=7)
    model.fit(train, [0.0, 0.1, 0.2])
    imputer = model.named_steps["imputer"]
    assert np.allclose(imputer.statistics_, 2.0)
    model.predict(pd.DataFrame({column: [1_000_000.0] for column in FEATURE_COLUMNS}))
    assert np.allclose(imputer.statistics_, 2.0)
