"""LMContext for managing generation state in SMC inference."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import numpy as np

if TYPE_CHECKING:
    from discipl.models.follower.gemma import GemmaFollowerBackend


class LMContext:
    """Context manager for generation state.

    Manages the prompt, generated tokens, and provides sampling/observation
    methods for SMC inference. Each particle in SMC has its own LMContext.

    Attributes:
        prompt: The initial prompt for generation.
        backend: The follower model backend for token sampling.
        generated_tokens: List of tokens generated so far.
    """

    def __init__(self, prompt: str, backend: GemmaFollowerBackend):
        """Initialize the LM context.

        Args:
            prompt: The initial prompt for generation.
            backend: The follower model backend.
        """
        self.prompt = prompt
        self.backend = backend
        self.generated_tokens: List[str] = []

    @property
    def generated_text(self) -> str:
        """Get the generated text (excluding prompt).

        Returns:
            Concatenation of all generated tokens.
        """
        return "".join(self.generated_tokens)

    @property
    def full_text(self) -> str:
        """Get the full text including prompt.

        Returns:
            Prompt concatenated with generated text.
        """
        return self.prompt + self.generated_text

    async def sample_token(self) -> Tuple[str, float]:
        """Sample next token from the model.

        Returns:
            Tuple of (token_string, probability).
        """
        logits = self.backend.get_logits(self.full_text)
        probs = self._softmax(logits)

        token_id = np.random.choice(len(probs), p=probs)
        token = self.backend.decode([token_id])
        prob = float(probs[token_id])

        self.generated_tokens.append(token)
        return token, prob

    async def observe_text(self, text: str) -> float:
        """Force text and return its probability.

        Forces the given text into the generation and computes
        the probability of that text under the model.

        Args:
            text: The text to force into generation.

        Returns:
            The probability of the observed text.
        """
        token_ids = self.backend.encode(text)
        total_prob = 1.0

        for tid in token_ids:
            logits = self.backend.get_logits(self.full_text)
            probs = self._softmax(logits)
            total_prob *= float(probs[tid])
            token = self.backend.decode([tid])
            self.generated_tokens.append(token)

        return total_prob

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Compute softmax of logits.

        Args:
            logits: Raw logits from the model.

        Returns:
            Probability distribution over tokens.
        """
        exp_logits = np.exp(logits - np.max(logits))
        return exp_logits / exp_logits.sum()

    def is_eos(self, token: str) -> bool:
        """Check if token is end-of-sequence.

        Args:
            token: The token string to check.

        Returns:
            True if token is EOS, False otherwise.
        """
        token_ids = self.backend.encode(token)
        return bool(token_ids) and token_ids[0] == self.backend.eos_token_id

    def fork(self) -> LMContext:
        """Create a copy for particle branching in SMC.

        This is used during resampling to duplicate particles.

        Returns:
            A new LMContext with copied state.
        """
        new_ctx = LMContext(self.prompt, self.backend)
        new_ctx.generated_tokens = self.generated_tokens.copy()
        return new_ctx
