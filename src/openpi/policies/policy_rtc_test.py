import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.policies import policy


class _SamplingModel(nnx.Module):
    action_dim = 2

    def __init__(self, horizon=32):
        self.action_horizon = horizon

    def sample_actions(self, rng, observation, *, noise=None):
        del rng
        if noise is not None:
            return noise
        return jnp.ones((observation.state.shape[0], self.action_horizon, self.action_dim))


class _RTCModel(_SamplingModel):
    def guided_inference(self, rng, prev_action, observation, *, s=15, d=15, noise=None):
        del rng, observation
        assert s == d == 15
        return prev_action + s + d + (noise if noise is not None else 0)


def _obs():
    return {"image": {}, "image_mask": {}, "state": np.zeros((2,), dtype=np.float32)}


def _robot_outputs(data):
    # Exercise both mutation and output transforms that discard unknown fields.
    actions = data["actions"].copy()
    actions += 100
    return {"actions": actions[:, :1]}


def test_rtc_keeps_full_model_actions_outside_output_transforms():
    instance = policy.Policy(_RTCModel(), output_transforms=[_robot_outputs])
    noise = np.full((32, 2), 2.0, dtype=np.float32)
    first = instance.infer(_obs(), None, True, noise=noise)  # noqa: FBT003 - RTC client's positional API
    np.testing.assert_array_equal(first["origin_actions"], noise)
    np.testing.assert_array_equal(first["actions"], 102)
    assert first["origin_actions"].shape == (32, 2)
    assert first["actions"].shape == (32, 1)
    assert first["state"].shape == (2,)

    previous = first["origin_actions"].copy()
    following = instance.infer(_obs(), previous, use_rtc=True, noise=noise)
    np.testing.assert_array_equal(following["origin_actions"], 34)
    np.testing.assert_array_equal(following["actions"], 134)
    np.testing.assert_array_equal(previous, 2)


def test_normal_inference_does_not_require_rtc_support():
    instance = policy.Policy(_SamplingModel(), output_transforms=[_robot_outputs])
    result = instance.infer(_obs())
    np.testing.assert_array_equal(result["actions"], 101)
    assert "origin_actions" not in result
    with pytest.raises(ValueError, match="guided_inference support"):
        instance.infer(_obs(), use_rtc=True)


def test_rtc_rejects_short_horizon_on_first_request():
    instance = policy.Policy(_RTCModel(10))
    with pytest.raises(ValueError, match="action_horizon >= 30"):
        instance.infer(_obs(), use_rtc=True)
    assert instance.infer(_obs())["actions"].shape == (10, 2)


@pytest.mark.parametrize("previous", [np.zeros((31, 2)), np.full((32, 2), np.nan)])
def test_rtc_rejects_invalid_client_actions(previous):
    with pytest.raises(ValueError, match="prev_action"):
        policy.Policy(_RTCModel()).infer(_obs(), previous, use_rtc=True)


def test_recorder_forwards_rtc_arguments(tmp_path):
    recorder = policy.PolicyRecorder(policy.Policy(_RTCModel()), str(tmp_path))
    previous = np.zeros((32, 2), dtype=np.float32)
    result = recorder.infer(_obs(), previous, use_rtc=True)
    np.testing.assert_array_equal(result["origin_actions"], 30)
    saved = np.load(tmp_path / "step_0.npy", allow_pickle=True).item()
    np.testing.assert_array_equal(saved["rtc/prev_action"], previous)
