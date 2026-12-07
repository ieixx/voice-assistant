import pytest

from voice_assistant.audio.devices import DeviceResolutionError, resolve_device


def test_unconfigured_device_is_rejected(fake_devices):
    with pytest.raises(DeviceResolutionError, match="没有配置麦克风"):
        resolve_device("input", None, fake_devices)


def test_full_name_matches(fake_devices):
    assert resolve_device("input", "USB Audio Device", fake_devices).index == 3


def test_unique_substring_matches(fake_devices):
    assert resolve_device("output", "扬声器", fake_devices).index == 1


def test_index_must_exist_and_have_channels_of_that_kind(fake_devices):
    assert resolve_device("output", 3, fake_devices).index == 3
    with pytest.raises(DeviceResolutionError, match="不可用"):
        resolve_device("input", 1, fake_devices)
    with pytest.raises(DeviceResolutionError, match="不可用"):
        resolve_device("input", 99, fake_devices)


def test_ambiguous_substring_lists_matches(fake_devices):
    with pytest.raises(DeviceResolutionError) as excinfo:
        resolve_device("input", "audio", fake_devices)
    assert "有歧义" in str(excinfo.value)
    assert "USB Audio Device" in str(excinfo.value)
    assert "OrayVirtualAudioDevice" in str(excinfo.value)


def test_unknown_name_lists_only_usable_candidates(fake_devices):
    with pytest.raises(DeviceResolutionError) as excinfo:
        resolve_device("output", "没有的设备", fake_devices)
    message = str(excinfo.value)
    assert "Mac mini扬声器" in message
    assert "Mac mini麦克风" not in message  # 没有输出通道的设备不列
