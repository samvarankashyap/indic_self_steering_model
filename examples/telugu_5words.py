"""
DISCIPL Telugu Demo: Generate 5-word Telugu sentence
Gemini 2.5 Pro Planner + Gemma-3 Follower

This script demonstrates the DISCIPL framework for constrained text generation.
It uses Gemini 2.5 Pro to generate an inference program that is then executed
by a Gemma model via SMC inference to produce a Telugu sentence with exactly 5 words.

Usage:
    Set GOOGLE_API_KEY environment variable, then run:
    $ python examples/telugu_5words.py
"""

from __future__ import annotations

import asyncio
import traceback
from typing import Any, Dict, Tuple, Type

from discipl.core.base_model import BaseInferenceModel, is_telugu_text, is_telugu_word
from discipl.inference.smc import SMCInference
from discipl.models.follower.gemma import GemmaFollowerBackend
from discipl.models.planner.gemini import GeminiPlanner


class DISCIPLTelugu:
    """DISCIPL for Telugu text generation.

    Orchestrates the planner, follower, and SMC inference to solve
    constrained Telugu generation tasks.

    Attributes:
        planner: The Gemini planner for generating inference programs.
        follower: The Gemma follower backend.
        inference: The SMC inference engine.
        max_retries: Maximum number of retry attempts on error.
    """

    def __init__(
        self,
        planner: GeminiPlanner,
        follower: GemmaFollowerBackend,
        n_particles: int = 16,
        max_retries: int = 3,
    ):
        """Initialize the DISCIPL Telugu solver.

        Args:
            planner: The Gemini planner instance.
            follower: The Gemma follower backend.
            n_particles: Number of SMC particles.
            max_retries: Maximum retry attempts on error.
        """
        self.planner = planner
        self.follower = follower
        self.inference = SMCInference(n_particles=n_particles)
        self.max_retries = max_retries

    async def solve(self, task: str) -> Tuple[str, Dict[str, Any]]:
        """Solve a Telugu generation task.

        Args:
            task: Natural language description of the task.

        Returns:
            Tuple of (generated_text, metadata_dict).
        """
        error = None
        code = ""

        for retry in range(self.max_retries):
            # Generate inference program
            code = self.planner.generate_program(task, previous_error=error)
            print(f"\n{'='*50}")
            print(f"Attempt {retry + 1}: Generated Program")
            print(f"{'='*50}")
            print(code)

            try:
                # Compile the program
                model_class = self._compile(code)

                # Build Telugu prompt
                prompt = self._build_prompt(task)

                # Run SMC inference
                result, weight, inference_time = await self.inference.run(
                    model_class=model_class,
                    backend=self.follower,
                    prompt=prompt,
                )

                # Post-validation: check word count and sentence structure
                words = [w for w in result.strip().split() if w]
                word_count = len(words)

                # Validate all words are Telugu
                all_telugu = all(is_telugu_word(w) for w in words)

                # Check for single line (no fragments/lists)
                lines = [l for l in result.strip().split("\n") if l.strip()]
                is_single_sentence = len(lines) == 1

                if word_count == 5 and all_telugu and is_single_sentence:
                    return result, {
                        "success": True,
                        "retries": retry,
                        "weight": weight,
                        "inference_time": inference_time,
                        "code": code,
                    }
                else:
                    # Treat as error and retry
                    issues = []
                    if word_count != 5:
                        issues.append(f"word_count={word_count} (expected 5)")
                    if not all_telugu:
                        issues.append("contains non-Telugu words")
                    if not is_single_sentence:
                        issues.append(f"has {len(lines)} lines (expected 1 sentence)")
                    error = f"ValidationError: {', '.join(issues)}. Result: '{result}'"
                    print(f"Post-validation failed: {error}")
                    continue

            except Exception as e:
                error = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
                print(f"Error: {error}")
                continue

        return "", {"success": False, "error": error, "code": code}

    def _compile(self, code: str) -> Type[BaseInferenceModel]:
        """Compile generated code into an InferenceModel class.

        Args:
            code: Python code string.

        Returns:
            The compiled InferenceModel class.

        Raises:
            ValueError: If no valid InferenceModel class is found.
        """
        namespace: Dict[str, Any] = {
            "BaseInferenceModel": BaseInferenceModel,
            "is_telugu_text": is_telugu_text,
            "is_telugu_word": is_telugu_word,
        }
        exec(code, namespace)

        for name, obj in namespace.items():
            if (
                isinstance(obj, type)
                and issubclass(obj, BaseInferenceModel)
                and obj is not BaseInferenceModel
            ):
                return obj

        raise ValueError("No InferenceModel class found in generated code")

    def _build_prompt(self, task: str) -> str:
        """Build the Telugu generation prompt.

        Args:
            task: The task description (unused, but available for customization).

        Returns:
            The Telugu prompt string.
        """
        # Prompt explicitly asks for a single grammatical sentence
        # with subject-verb-object structure, no lists or fragments
        return """మీరు తెలుగులో సహజమైన వాక్యాలు వ్రాయగల సహాయకుడు.

నియమాలు:
- ఒకే వాక్యం వ్రాయండి
- సరిగ్గా ఐదు పదాలు ఉండాలి
- వ్యాకరణం సరిగ్గా ఉండాలి
- కర్త + క్రియ ఉండాలి
- జాబితాలు, వివరణలు వద్దు

ఉదాహరణ: నేను రోజూ పుస్తకాలు చదువుతాను అని.

వాక్యం:"""


async def main() -> None:
    """Run the Telugu 5-word demo."""
    print("=" * 60)
    print("DISCIPL Telugu: Gemma-3-27B-IT Planner + Gemma-3-1B Follower")
    print("=" * 60)

    # Initialize components
    planner = GeminiPlanner(model="gemma-3-27b-it")
    follower = GemmaFollowerBackend(model_name="google/gemma-3-1b-it")

    discipl = DISCIPLTelugu(
        planner=planner,
        follower=follower,
        n_particles=8,
        max_retries=3,
    )

    # Task: Generate 5-word Telugu sentence
    task = "Generate a grammatically correct Telugu sentence with exactly 5 words."

    print(f"\nTask: {task}")
    print("=" * 60)

    result, metadata = await discipl.solve(task)

    print("\n" + "=" * 60)
    print("RESULT")
    print("=" * 60)
    print(f"Telugu: {result}")
    print(f"Words: {result.split()}")
    print(f"Word count: {len(result.split())}")
    print(f"Success: {metadata.get('success')}")

    # Display inference time if available
    inference_time = metadata.get("inference_time")
    if inference_time is not None:
        print(f"Follower inference time: {inference_time:.2f}s")

    if result and len(result.split()) == 5:
        print("SUCCESS: Exactly 5 words!")
    else:
        print(f"Got {len(result.split()) if result else 0} words instead of 5")


if __name__ == "__main__":
    asyncio.run(main())
