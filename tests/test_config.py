from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from openauditowl.config import ReviewConfig


def model(**extra):
    return {"model_name": "openai/deepseek-v4.1-flash"} | extra


def write(tmp_path, payload, name="config.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_example_config_loads():
    config = ReviewConfig.load(Path(__file__).parents[1] / "config.example.yaml")
    assert config.audit_model.model_name == "openai/deepseek-v4.1-flash"
    assert config.audit_arms == 2


def test_unknown_top_level_key_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        ReviewConfig.load(write(tmp_path, {"audit_model": model(), "bogus": 1}))


@pytest.mark.parametrize("key", ["api_key", "API_KEY", "authorization", "AUTHORIZATION", "Headers"])
def test_credentials_in_model_kwargs_are_rejected(tmp_path, key):
    payload = {"audit_model": model(model_kwargs={key: "secret"})}
    with pytest.raises(ValidationError, match="environment variables"):
        ReviewConfig.load(write(tmp_path, payload))


def test_missing_audit_model_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        ReviewConfig.load(write(tmp_path, {"limits": {}}))


def test_top_level_list_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("- audit_model\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        ReviewConfig.load(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValidationError):
        ReviewConfig.load(path)


@pytest.mark.parametrize(
    "limits",
    [
        {"step_limit": 0},
        {"step_limit": -1},
        {"cost_limit": 0},
        {"cost_limit": -0.5},
        {"wall_time_limit_seconds": 0},
        {"wall_time_limit_seconds": -60},
    ],
)
def test_non_positive_limits_are_rejected(tmp_path, limits):
    with pytest.raises(ValidationError):
        ReviewConfig.load(write(tmp_path, {"audit_model": model(), "limits": limits}))


def test_unknown_limit_key_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        ReviewConfig.load(write(tmp_path, {"audit_model": model(), "limits": {"bogus": 1}}))
