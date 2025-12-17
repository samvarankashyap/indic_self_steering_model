"""Sequential Monte Carlo (SMC) inference engine."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, List, Tuple, Type

import numpy as np

if TYPE_CHECKING:
    from discipl.core.base_model import BaseInferenceModel
    from discipl.models.follower.gemma import GemmaFollowerBackend


class SMCInference:
    """Sequential Monte Carlo inference for DISCIPL programs.

    Runs SMC inference with N particles, resampling when the Effective
    Sample Size (ESS) drops below a threshold.

    Attributes:
        n_particles: Number of particles to use.
        ess_threshold: ESS threshold for triggering resampling (fraction of N).
        max_steps: Maximum number of steps before termination.
    """

    def __init__(
        self,
        n_particles: int = 16,
        ess_threshold: float = 0.5,
        max_steps: int = 100,
    ):
        """Initialize the SMC inference engine.

        Args:
            n_particles: Number of particles to run in parallel.
            ess_threshold: Fraction of n_particles below which to resample.
            max_steps: Maximum number of generation steps.
        """
        self.n_particles = n_particles
        self.ess_threshold = ess_threshold
        self.max_steps = max_steps

    async def run(
        self,
        model_class: Type[BaseInferenceModel],
        backend: GemmaFollowerBackend,
        prompt: str,
    ) -> Tuple[str, float, float]:
        """Run SMC inference.

        Args:
            model_class: The InferenceModel class to instantiate.
            backend: The follower model backend.
            prompt: The initial prompt.

        Returns:
            Tuple of (best_generation, weight, elapsed_time_seconds).
        """
        start_time = time.perf_counter()
        from discipl.models.follower.context import LMContext

        # Initialize particles
        particles: List[BaseInferenceModel] = []
        for _ in range(self.n_particles):
            ctx = LMContext(prompt=prompt, backend=backend)
            particles.append(model_class(ctx))

        weights = np.ones(self.n_particles)

        for step in range(self.max_steps):
            # Step all particles
            for p in particles:
                if not p._finished:
                    await p.step()

            # Update weights from particle weights
            for i, p in enumerate(particles):
                weights[i] *= p.weight
                p.weight = 1.0  # Reset for next step

            # Check if all finished
            if all(p._finished for p in particles):
                break

            # Normalize weights
            weight_sum = weights.sum()
            if weight_sum > 0:
                weights = weights / weight_sum
            else:
                # All weights zero, reset to uniform
                weights = np.ones(self.n_particles) / self.n_particles

            # Compute ESS and resample if needed
            ess = self._effective_sample_size(weights)
            if ess < self.n_particles * self.ess_threshold:
                particles, weights = self._resample(particles, weights, model_class)

        # Find valid results
        valid_results: List[Tuple[str, float]] = []
        for i, p in enumerate(particles):
            text = p.context.generated_text
            if p.check(text):
                valid_results.append((text, weights[i]))

        elapsed_time = time.perf_counter() - start_time

        if valid_results:
            # Sample from valid results weighted by their weights
            texts, ws = zip(*valid_results)
            ws_arr = np.array(ws)
            ws_arr = ws_arr / (ws_arr.sum() + 1e-10)
            idx = np.random.choice(len(texts), p=ws_arr)
            return texts[idx], ws_arr[idx], elapsed_time

        # Return highest weight even if invalid
        best_idx = int(np.argmax(weights))
        return particles[best_idx].context.generated_text, float(weights[best_idx]), elapsed_time

    def _effective_sample_size(self, weights: np.ndarray) -> float:
        """Compute the Effective Sample Size (ESS).

        ESS = 1 / sum(w_i^2) for normalized weights.

        Args:
            weights: Normalized weight array.

        Returns:
            The effective sample size.
        """
        return 1.0 / (np.sum(weights**2) + 1e-10)

    def _resample(
        self,
        particles: List[BaseInferenceModel],
        weights: np.ndarray,
        model_class: Type[BaseInferenceModel],
    ) -> Tuple[List[BaseInferenceModel], np.ndarray]:
        """Resample particles using multinomial resampling.

        Args:
            particles: Current list of particles.
            weights: Normalized weights.
            model_class: The InferenceModel class for creating new particles.

        Returns:
            Tuple of (new_particles, uniform_weights).
        """
        indices = np.random.choice(
            len(particles),
            size=len(particles),
            p=weights,
            replace=True,
        )

        new_particles: List[BaseInferenceModel] = []
        for idx in indices:
            # Fork the context to create a new particle
            new_ctx = particles[idx].context.fork()
            new_p = model_class(new_ctx)
            new_p._finished = particles[idx]._finished

            # Copy task-specific state (common attributes)
            for attr in ["word_count", "char_count", "line_count"]:
                if hasattr(particles[idx], attr):
                    setattr(new_p, attr, getattr(particles[idx], attr))

            new_particles.append(new_p)

        # Reset to uniform weights after resampling
        new_weights = np.ones(len(particles)) / len(particles)
        return new_particles, new_weights
