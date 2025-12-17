"""Gemma follower model backend using HuggingFace Transformers."""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class GemmaFollowerBackend:
    """Gemma-3 backend for constrained generation.

    This backend loads a Gemma model using HuggingFace Transformers
    and provides methods for token sampling and log probability computation.

    Attributes:
        tokenizer: The HuggingFace tokenizer.
        model: The loaded Gemma model.
        device: The device the model is loaded on.
    """

    def __init__(
        self,
        model_name: str = "google/gemma-3-1b-it",
        device: str | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
    ):
        """Initialize the Gemma follower backend.

        Args:
            model_name: HuggingFace model identifier.
            device: Device to load model on. Auto-detects if None.
            torch_dtype: Torch dtype for model weights.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map="auto" if device == "cuda" else None,
        )

        if device != "cuda":
            self.model = self.model.to(device)

        self.device = next(self.model.parameters()).device
        print(f"Model loaded on {self.device}!")

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def get_logits(self, text: str) -> np.ndarray:
        """Get next-token logits for the given text.

        Args:
            text: The context text.

        Returns:
            Logits array of shape (vocab_size,).
        """
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0, -1, :].float().cpu().numpy()
        return logits

    def get_log_probs(self, text: str, num_tokens: int = 1) -> np.ndarray:
        """Get log probabilities for next tokens.

        Args:
            text: The context text.
            num_tokens: Number of top tokens to return (unused, returns all).

        Returns:
            Log probability array of shape (vocab_size,).
        """
        logits = self.get_logits(text)
        log_probs = logits - np.log(np.exp(logits).sum())
        return log_probs

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to string.

        Args:
            token_ids: List of token IDs.

        Returns:
            Decoded string.
        """
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs.

        Args:
            text: Text to encode.

        Returns:
            List of token IDs.
        """
        return self.tokenizer.encode(text, add_special_tokens=False)

    @property
    def eos_token_id(self) -> int:
        """Get the end-of-sequence token ID.

        Returns:
            EOS token ID.
        """
        return self.tokenizer.eos_token_id

    @property
    def vocab_size(self) -> int:
        """Get the vocabulary size.

        Returns:
            Vocabulary size.
        """
        return self.tokenizer.vocab_size
