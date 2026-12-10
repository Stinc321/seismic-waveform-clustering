from seismic_cluster.config import condition_configs, load_config, noise_varies_with_seed
from seismic_cluster.experiment import build_jobs, clusterer_specs


def test_v3_config_has_no_v4_options():
    cfg = load_config("config/config.yaml")
    for c in condition_configs(cfg).values():
        assert set(c["noise"]) == {"snr_db", "seed"}
        assert not noise_varies_with_seed(c)
        assert all("noise_seed" not in j for j in build_jobs(c, "tag"))
    assert [s["name"] for s in clusterer_specs(cfg)] == ["kmeans", "gmm", "gmm", "som"]


def test_v4_config():
    cfg = load_config("config/config_v4.yaml")
    conds = condition_configs(cfg)
    c = conds["10 dB"]
    assert noise_varies_with_seed(c)
    assert [s["name"] for s in clusterer_specs(c)] == ["kmeans", "gmm", "gmm", "som_proto"]
    jobs = build_jobs(c, "tag")
    assert {j["noise_seed"] for j in jobs} == {123 + s for s in cfg["seeds"]}
    assert "results_v4" in c["paths"]["results_dir"]


def test_v4_banda_config():
    c = next(iter(condition_configs(load_config("config/config_v4_banda.yaml")).values()))
    assert c["noise"]["type"] == "bandlimited" and c["noise"]["spatial_sigma"] == 1.0
