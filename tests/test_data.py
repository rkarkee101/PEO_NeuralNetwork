import numpy as np
import pandas as pd

from peo_nn.data import RangeCoder


def test_range_coder_roundtrip():
    df = pd.DataFrame({
        'a': [0.0, 5.0, 10.0],
        'b': [100.0, 110.0, 120.0],
    })
    coder = RangeCoder.from_data(df, ['a', 'b'], clip=False)
    X = coder.transform(df, ['a', 'b'])
    df2 = coder.inverse_transform(X, ['a', 'b'])

    assert np.allclose(df['a'].to_numpy(), df2['a'].to_numpy())
    assert np.allclose(df['b'].to_numpy(), df2['b'].to_numpy())
