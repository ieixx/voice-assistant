"""模型下载的测试：用假的 urlopen，不碰网络。"""

import io
import urllib.error

import pytest

from voice_assistant import models

PAYLOAD = b"model-bytes"


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


def fake_urlopen(failing_hosts=()):
    def urlopen(url, timeout=None):
        if url.split("/")[2] in failing_hosts:
            raise urllib.error.URLError("connection refused")
        return FakeResponse(PAYLOAD)

    return urlopen


def test_download_writes_each_file_and_skips_existing_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(models.urllib.request, "urlopen", fake_urlopen())
    out = io.StringIO()

    paths = models.download("sense-voice", tmp_path, out.write)

    assert [path.name for path in paths] == ["model.int8.onnx", "tokens.txt"]
    assert all(path.read_bytes() == PAYLOAD for path in paths)
    assert not list(tmp_path.rglob("*.part"))

    out = io.StringIO()
    models.download("sense-voice", tmp_path, out.write)
    assert out.getvalue().count("已存在") == 2


def test_download_falls_back_to_the_next_mirror(tmp_path, monkeypatch):
    monkeypatch.setattr(models.urllib.request, "urlopen", fake_urlopen(failing_hosts={"huggingface.co"}))
    out = io.StringIO()

    paths = models.download("sense-voice", tmp_path, out.write)

    assert paths[0].read_bytes() == PAYLOAD
    assert "hf-mirror.com 下载" in out.getvalue()


def test_a_failed_download_leaves_no_partial_file_behind(tmp_path, monkeypatch):
    monkeypatch.setattr(models.urllib.request, "urlopen", fake_urlopen(failing_hosts={"huggingface.co", "hf-mirror.com"}))

    with pytest.raises(models.ModelDownloadError, match="下载失败"):
        models.download("sense-voice", tmp_path, io.StringIO().write)

    assert not list(tmp_path.rglob("*.part"))
    assert not (tmp_path / "sense-voice" / "model.int8.onnx").exists()
