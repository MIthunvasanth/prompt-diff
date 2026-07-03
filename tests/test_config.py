from pdrift.config import DEFAULTS, load_config, resolve


def test_missing_file_gives_empty_config(tmp_path):
    assert load_config(tmp_path) == {}


def _write_toml(tmp_path):
    (tmp_path / "pdrift.toml").write_text(
        'threshold = 0.8\nsamples = 5\n\n[suite.summarizer]\nthreshold = 0.7\n',
        encoding="utf-8",
    )
    return load_config(tmp_path)


def test_global_value(tmp_path):
    cfg = _write_toml(tmp_path)
    assert resolve("threshold", cfg) == (0.8, "pdrift.toml")
    assert resolve("samples", cfg, suite="other") == (5, "pdrift.toml")


def test_per_suite_override_beats_global(tmp_path):
    cfg = _write_toml(tmp_path)
    value, source = resolve("threshold", cfg, suite="summarizer")
    assert value == 0.7
    assert source == "pdrift.toml [suite.summarizer]"


def test_flag_beats_everything(tmp_path):
    cfg = _write_toml(tmp_path)
    assert resolve("threshold", cfg, suite="summarizer", flag_value=0.5) == (0.5, "flag")


def test_default_when_unset(tmp_path):
    cfg = load_config(tmp_path)
    value, source = resolve("model", cfg, suite="anything")
    assert value == DEFAULTS["model"]
    assert source == "default"
