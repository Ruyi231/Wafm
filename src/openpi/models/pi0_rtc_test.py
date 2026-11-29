"""RTC checks with the real wavelet head and a tiny substitute for the VLM."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as _model
from openpi.models import pi0
from openpi.models import wavelet_flow_head
from openpi.shared import nnx_utils


class _TinyLLM(nnx.Module):
    def __call__(self, tokens, **kwargs):
        del kwargs
        prefix, suffix = tokens
        if suffix is None:
            return (prefix, None), jnp.zeros(())
        return (None, jnp.tanh(suffix)), None


class _TinyPi0(pi0.Pi0):
    def __init__(self, horizon=32, *, wavelet=True):
        _model.BaseModel.__init__(self, action_dim=2, action_horizon=horizon, max_token_len=1)
        self.PaliGemma = nnx.Dict(llm=_TinyLLM())
        self.use_wavelet_flow_head = wavelet
        self.wavelet_flow_head = wavelet_flow_head.WaveletSubbandFlowHead(
            action_dim=2, token_dim=2, levels=2, bottleneck_dim=4, use_band_gate=False, rngs=nnx.Rngs(0)
        )
        self.action_out_proj = nnx.Linear(2, 2, rngs=nnx.Rngs(1))
        self.action_out_proj.kernel.value = jnp.zeros((2, 2))
        self.action_out_proj.bias.value = jnp.zeros((2,))

    def embed_prefix(self, obs):
        batch = obs.state.shape[0]
        return obs.state[:, None, :], jnp.ones((batch, 1), dtype=bool), jnp.zeros((1,), dtype=bool)

    def embed_suffix(self, obs, noisy_actions, timestep):
        del obs, timestep
        batch, horizon, _ = noisy_actions.shape
        return noisy_actions, jnp.ones((batch, horizon), dtype=bool), jnp.zeros((horizon,), dtype=bool), None


def _observation(batch=1):
    return _model.Observation(
        images={key: jnp.zeros((batch, 224, 224, 3)) for key in _model.IMAGE_KEYS},
        image_masks={key: jnp.ones((batch,), dtype=bool) for key in _model.IMAGE_KEYS},
        state=jnp.zeros((batch, 2)),
    )


@pytest.mark.parametrize("horizon", [30, 31, 32])
def test_wavelet_rtc_zero_guidance_matches_normal_sampling(horizon):
    model = _TinyPi0(horizon)
    obs = _observation(batch=2)
    noise = jax.random.normal(jax.random.key(1), (2, horizon, 2))
    previous = jnp.ones_like(noise)
    normal = nnx_utils.module_jit(model.sample_actions)(jax.random.key(2), obs, noise=noise)
    guided = nnx_utils.module_jit(model.guided_inference, static_argnames=("s", "d"))
    result = guided(jax.random.key(2), previous, obs, s=15, d=15, beta=0.0, noise=noise)
    np.testing.assert_allclose(result, normal, atol=1e-6)
    result = guided(jax.random.key(2), previous, obs, s=15, d=15, noise=noise)
    assert result.shape == noise.shape
    assert np.all(np.isfinite(result))


def test_rtc_aligns_at_s_and_masks_dimensions_and_new_tail():
    model = _TinyPi0(wavelet=False)
    obs = _observation()
    noise = jnp.zeros((1, 32, 2))
    previous = jnp.broadcast_to(jnp.arange(32)[None, :, None] / 32, noise.shape)
    result = nnx_utils.module_jit(model.guided_inference)(
        jax.random.key(0), previous, obs, noise=noise, action_mask=jnp.array([1.0, 0.0])
    )
    target = previous[:, 15:, :]
    baseline_error = np.mean(np.square(target[:, :15, 0]))
    guided_error = np.mean(np.square(result[:, :15, 0] - target[:, :15, 0]))
    assert guided_error < baseline_error * 0.1
    np.testing.assert_array_equal(result[:, :, 1], 0)
    np.testing.assert_array_equal(result[:, 17:, :], 0)


def test_wavelet_vjp_includes_synthesis():
    model = _TinyPi0(31)
    x = jax.random.normal(jax.random.key(1), (1, 31, 2))
    direction = jax.random.normal(jax.random.key(2), x.shape)
    cotangent = jax.random.normal(jax.random.key(3), x.shape)

    def estimate(actions):
        velocity, _ = model._predict_action_velocity(actions, jnp.tanh(actions))  # noqa: SLF001
        return actions - 0.5 * velocity

    _, pullback = jax.vjp(estimate, x)
    (gradient,) = pullback(cotangent)
    epsilon = 1e-3
    finite_difference = jnp.sum(cotangent * (estimate(x + epsilon * direction) - estimate(x - epsilon * direction)))
    finite_difference /= 2 * epsilon
    np.testing.assert_allclose(jnp.sum(gradient * direction), finite_difference, rtol=1e-2, atol=1e-2)


def test_rtc_rejects_short_horizon_without_changing_it():
    model = _TinyPi0(10)
    with pytest.raises(ValueError, match="compatible action horizon"):
        model.guided_inference(jax.random.key(0), jnp.zeros((1, 10, 2)), _observation())
    assert model.action_horizon == 10


@pytest.mark.parametrize("shape", [(1, 31, 2), (1, 32, 1), (2, 32, 2)])
def test_rtc_rejects_misaligned_previous_chunk(shape):
    with pytest.raises(ValueError, match="prev_action must have shape"):
        _TinyPi0().guided_inference(jax.random.key(0), jnp.zeros(shape), _observation())
