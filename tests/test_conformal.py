import numpy as np

from peo_nn.calibration.conformal import fit_support_aware_conformal


def test_support_aware_conformal_q_for_target_and_monotone():
    # Simple synthetic calibration where error grows with distance.
    y_true = {"t": np.array([0.0, 1.0, 2.0, 3.0, 4.0])}
    mean = {"t": np.array([0.0, 0.0, 0.0, 0.0, 0.0])}
    std = {"t": np.array([1.0, 1.0, 1.0, 1.0, 1.0])}

    d = np.array([0.4, 0.8, 1.2, 2.5, 10.0])

    scaler = fit_support_aware_conformal(
        y_true_by_target=y_true,
        mean_by_target=mean,
        std_by_target=std,
        d_scaled=d,
        interval=0.8,
        bin_edges=[1.0, 2.0, 1e9],
        min_bin_n=1,
        monotone=True,
    )

    q = scaler.q_for_target(d, target="t")
    assert q.shape == d.shape
    assert np.all(q >= 0.0)

    q_bins = scaler.q_by_target_by_bin["t"]
    assert all(q_bins[i] <= q_bins[i + 1] for i in range(len(q_bins) - 1))
