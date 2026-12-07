import os
from pathlib import Path

import pytest

from voice_assistant.config import Config, ConfigError, load_env_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_when_no_file():
    cfg = Config.load(None)
    assert cfg.audio.input_device is None
    assert cfg.audio.output_device is None
    assert (cfg.audio.sample_rate, cfg.audio.block_size) == (16000, 512)


def test_device_names_and_indices_load_as_configured(tmp_path):
    cfg = Config.load(write_config(tmp_path, 'audio:\n  input_device: "USB Mic"\n  output_device: 3\n'))
    assert cfg.audio.input_device == "USB Mic"
    assert cfg.audio.output_device == 3


def test_missing_file_is_an_error():
    with pytest.raises(ConfigError, match="读不了配置文件"):
        Config.load(Path("/nonexistent/config.yaml"))


def test_invalid_value_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="有误"):
        Config.load(write_config(tmp_path, "audio:\n  sample_rate: 快\n"))


def test_shipped_config_is_valid():
    Config.load(PROJECT_ROOT / "config.yaml")


def test_env_file_sets_variables_without_overriding_existing_ones(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_NEW", raising=False)
    monkeypatch.setenv("TEST_EXISTING", "from-shell")
    path = tmp_path / ".env"
    path.write_text('# 注释\n\nTEST_NEW="quoted value"\nTEST_EXISTING=from-file\n', encoding="utf-8")

    load_env_file(path)

    assert os.environ["TEST_NEW"] == "quoted value"
    assert os.environ["TEST_EXISTING"] == "from-shell"  # 命令行里已经设置的优先


def test_a_missing_env_file_is_not_an_error(tmp_path):
    load_env_file(tmp_path / ".env")
