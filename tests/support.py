from minisweagent.exceptions import FormatError
from minisweagent.models.test_models import DeterministicModel, make_output

from openauditowl.config import ModelSettings

SUBMIT = "openauditowl submit"


def replay(*commands):
    return ModelSettings(
        model_name="fixture",
        model_class="tests.support.ReplayModel",
        model_kwargs={"commands": list(commands)},
    )


def write_file(name, contents):
    return f"python - <<'PY'\nfrom pathlib import Path\nPath({name!r}).write_text({contents!r})\nPY"


class ReplayModel(DeterministicModel):
    """Replay real bash actions through mini-swe-agent without paid API requests."""

    def __init__(self, *, model_kwargs, **kwargs):
        allowed = {
            key: value
            for key, value in kwargs.items()
            if key in {"model_name", "observation_template", "multimodal_regex"}
        }
        super().__init__(
            outputs=[make_output("fixture", [{"command": command}], cost=0.01) for command in model_kwargs["commands"]],
            **allowed,
        )


class ExhaustedFormatErrorModel(ReplayModel):
    """Replay commands, then fail like a model that never emits another tool call."""

    def query(self, messages, **kwargs):
        try:
            return super().query(messages, **kwargs)
        except IndexError:
            raise FormatError(
                {
                    "role": "user",
                    "content": "malformed reply",
                    "extra": {"interrupt_type": "FormatError", "cost": 0.0},
                }
            ) from None


#: One queue per process, refilled by :func:`queue_commands`.
_QUEUE: list[str] = []


def queue_commands(*commands: str) -> None:
    """Refill the shared replay queue used by :class:`QueuedReplayModel`."""
    _QUEUE.clear()
    _QUEUE.extend(commands)


class QueuedReplayModel(DeterministicModel):
    """Replay one shared queue of bash commands, across agent instances.

    A corrective turn is a *new* agent and therefore a new model instance; a
    per-instance list would restart the script and re-run the phase instead of
    continuing it. The queue is process-wide so the next instance picks up where
    the phase stopped, which is what a real server would do.
    """

    def __init__(self, *, model_kwargs, **kwargs):
        allowed = {
            key: value
            for key, value in kwargs.items()
            if key in {"model_name", "observation_template", "multimodal_regex"}
        }
        super().__init__(outputs=[], **allowed)

    def query(self, messages, **kwargs):
        if not _QUEUE:
            raise IndexError("no more replayed commands")
        self.config.outputs = [make_output("fixture", [{"command": _QUEUE.pop(0)}], cost=0.01)]
        self.current_index = -1
        return super().query(messages, **kwargs)
