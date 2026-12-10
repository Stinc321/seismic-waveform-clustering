import numpy as np
import pytest

from seismic_cluster.preprocessing import _band_mask, add_noise, make_noise, noise_seed_for


def _signal(n=400, nt=41, seed=0):
    t = np.arange(nt)
    rng = np.random.default_rng(seed)
    return (np.sin(2 * np.pi * t / 10.0)[None, :] * rng.uniform(0.5, 2.0, (n, 1))).astype(np.float32)


def test_white_noise_matches_v3_exactly():
    X = _signal()
    Xn, info = add_noise(X, 5.0, seed=123)
    p = float(np.mean(X.astype(np.float64) ** 2))
    sigma = np.sqrt(p / 10 ** 0.5)
    v3 = (X + np.random.default_rng(123).standard_normal(X.shape, dtype=np.float32) * np.float32(sigma)).astype(np.float32)
    assert np.array_equal(Xn, v3)
    assert set(info) == {"snr_db", "noise_seed", "noise_sigma", "signal_power", "measured_snr_db"}   # data_tag da v3


@pytest.mark.parametrize("snr", [10.0, 5.0, 2.0])
@pytest.mark.parametrize("kind,spatial", [("white", 0.0), ("bandlimited", 0.0), ("bandlimited", 1.5), ("white", 1.0)])
def test_measured_snr(snr, kind, spatial):
    X = _signal(n=20 * 30)
    _, info = add_noise(X, snr, seed=1, kind=kind, band_hz=[3, 8, 50, 70], dt_ms=4.0, spatial_sigma=spatial, grid_shape=(20, 30))
    tol = 0.3 if kind == "white" and not spatial else 1e-3   # filtrado => renormalizado exatamente
    assert abs(info["measured_snr_db"] - snr) < tol


def test_bandlimited_noise_has_no_energy_outside_band():
    n = make_noise((500, 41), 1.0, seed=0, kind="bandlimited", band_hz=[3, 8, 50, 70], dt_ms=4.0)
    spec = np.abs(np.fft.rfft(n, axis=1)) ** 2
    f = np.fft.rfftfreq(41, d=0.004)
    assert spec[:, f > 70].sum() < 1e-6 * spec.sum()
    assert np.isclose(np.sqrt(np.mean(n.astype(np.float64) ** 2)), 1.0, atol=1e-4)


def test_spatial_correlation():
    n = make_noise((40 * 40, 5), 1.0, seed=0, spatial_sigma=2.0, grid_shape=(40, 40)).reshape(40, 40, 5)
    r = np.corrcoef(n[:, :-1, 0].ravel(), n[:, 1:, 0].ravel())[0, 1]
    assert r > 0.5


def test_band_mask_validation():
    with pytest.raises(ValueError):
        _band_mask(41, 4.0, [10, 5, 50, 70])


def test_noise_seed_rule():
    assert noise_seed_for(123, 0, True) == 123      # semente 0 = realização da v3
    assert noise_seed_for(123, 7, True) == 130
    assert noise_seed_for(123, 7, False) == 123
