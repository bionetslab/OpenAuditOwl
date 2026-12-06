from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_limit: int = Field(default=200, gt=0)
    cost_limit: float = Field(default=30, gt=0)
    wall_time_limit_seconds: int = Field(default=3600, gt=0)


class ModelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_name: str = Field(min_length=1)
    model_class: str = "litellm"
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    cost_tracking: Literal["default", "ignore_errors"] = "default"

    @field_validator("model_kwargs")
    @classmethod
    def credentials_in_environment(cls, value: dict) -> dict:
        if {key.lower() for key in value} & {"api_key", "authorization", "headers", "extra_headers"}:
            raise ValueError("Use environment variables for API credentials, not model_kwargs")
        return value


class ReviewConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audit_model: ModelSettings
    verifier_model: ModelSettings | None = None
    escalation_model: ModelSettings | None = None
    limits: Limits = Field(default_factory=Limits)
    command_timeout: int = Field(default=120, gt=0)
    vision: bool = True
    # Independent audit passes over the same paper, unioned and deduplicated by
    # the verifier. Each arm is its own agent, workspace and sandbox.
    audit_arms: int = Field(default=1, ge=1, le=8)

    @classmethod
    def load(cls, path: Path) -> "ReviewConfig":
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
