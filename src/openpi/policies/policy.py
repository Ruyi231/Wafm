from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._guided_inference = None

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            if (guided_inference := getattr(model, "guided_inference", None)) is not None:
                self._guided_inference = nnx_utils.module_jit(guided_inference, static_argnames=("s", "d"))
            self._rng = rng or jax.random.key(0)

    @override
    def infer(
        self,
        obs: dict,
        prev_action: np.ndarray | None = None,
        use_rtc: bool = False,
        *,
        noise: np.ndarray | None = None,
    ) -> dict:  # type: ignore[misc]
        """Infer actions; RTC previous actions must already be in model space."""
        if use_rtc:
            if self._guided_inference is None:
                raise ValueError("RTC requires a JAX model with guided_inference support.")
            if self._model.action_horizon < 30:
                raise ValueError(
                    f"RTC with s=15 and d=15 requires action_horizon >= 30; "
                    f"got {self._model.action_horizon}. Use a compatible checkpoint/config; "
                    "the trained action horizon is not changed automatically."
                )
            if prev_action is not None:
                prev_action = np.asarray(prev_action, dtype=np.float32)
                expected_shape = (self._model.action_horizon, self._model.action_dim)
                if prev_action.shape != expected_shape:
                    raise ValueError(f"prev_action must have shape {expected_shape}, got {prev_action.shape}")
                if not np.all(np.isfinite(prev_action)):
                    raise ValueError("prev_action must contain only finite values.")

        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        if use_rtc and prev_action is not None:
            actions = self._guided_inference(
                sample_rng_or_pytorch_device,
                jnp.asarray(prev_action)[None, ...],
                observation,
                s=15,
                d=15,
                **sample_kwargs,
            )
        else:
            # The first RTC request has no previous chunk and samples normally.
            actions = self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs)
        outputs = {
            "state": inputs["state"],
            "actions": actions,
        }
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        # Conversion above waits for JAX execution, making this timing include VJP.
        model_time = time.monotonic() - start_time

        if use_rtc:
            # Output transforms may mutate arrays or return only robot actions.
            # Preserve the full normalized chunk before those transforms run.
            origin_actions = outputs["actions"].copy()
            model_state = outputs["state"].copy()
        outputs = self._output_transform(outputs)
        if use_rtc:
            outputs["origin_actions"] = origin_actions
            outputs.setdefault("state", model_state)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(
        self,
        obs: dict,
        prev_action: np.ndarray | None = None,
        use_rtc: bool = False,
        *,
        noise: np.ndarray | None = None,
    ) -> dict:  # type: ignore[misc]
        kwargs = {}
        if use_rtc:
            kwargs.update(prev_action=prev_action, use_rtc=True)
        if noise is not None:
            kwargs["noise"] = noise
        results = self._policy.infer(obs, **kwargs)

        data = {"inputs": obs, "outputs": results}
        if use_rtc:
            data["rtc"] = {"prev_action": prev_action, "use_rtc": True}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
