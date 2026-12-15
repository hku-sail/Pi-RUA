import json

import pytest

from pi_rua.envs.adapters.i2rt.agent import SYSTEM, load_provider_config, validate_profile


def test_profile_and_prompt_follow_selected_resolution():
    for width in (640, 848):
        profile = validate_profile(dict(profile=dict(width=width, height=480, fps=30)))
        assert f"{width}x480" in SYSTEM.format(**profile)
    with pytest.raises(ValueError):
        validate_profile(dict(profile=dict(width=848, height=480, fps=60)))


def test_provider_credentials_required_and_excluded_from_saved_settings(tmp_path, monkeypatch):
    path = tmp_path / "model.yaml"
    path.write_text(
        "model: deepseek-flash\nprovider_profile: passthrough.responses\n"
        "provider_url: https://api.deepseek.com\napi_key_env: TEST_I2RT_MODEL_KEY\n"
        "api_key: must-not-be-copied\n"
    )
    monkeypatch.delenv("TEST_I2RT_MODEL_KEY", raising=False)
    with pytest.raises(ValueError, match="TEST_I2RT_MODEL_KEY"):
        load_provider_config(path)
    monkeypatch.setenv("TEST_I2RT_MODEL_KEY", "test-secret-value")
    public, transport = load_provider_config(path)
    assert transport.api_key == "test-secret-value"
    assert "test-secret-value" not in json.dumps(public)
    assert "must-not-be-copied" not in json.dumps(public)
    assert transport.parallel_tool_calls is False
