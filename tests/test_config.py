import json

from triage import config


def test_root_is_repo_folder():
    assert (config.ROOT / "pyproject.toml").is_file()
    assert (config.ROOT / "notebooks").is_dir()


def test_paths_sit_under_root():
    for path in (config.DATA_RAW, config.MODELS, config.ASSETS, config.TRIAGE_JSON):
        assert path.is_relative_to(config.ROOT)


def test_split_dates_are_in_order():
    assert config.VALID_START < config.TEST_START


def test_threshold_file_holds_a_probability():
    threshold = json.loads(config.TRIAGE_JSON.read_text(encoding="utf-8"))["threshold"]
    assert 0 < threshold < 1
