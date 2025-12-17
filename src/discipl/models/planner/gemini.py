"""Gemini/Gemma planner for generating inference programs."""

from __future__ import annotations

import os
import re
from typing import Optional

from google import genai
from google.genai import types


class GeminiPlanner:
    """Gemini/Gemma-based planner for generating inference programs.

    The planner generates Python code that defines an InferenceModel class
    to solve constrained text generation tasks.

    Attributes:
        _client: The Google GenAI client.
        _model: The model identifier.
    """

    def __init__(
        self,
        model: str = "gemma-3-27b-it",
        temperature: float = 0.7,
        max_output_tokens: int = 8192,
    ):
        """Initialize the Gemini planner.

        Args:
            model: Model identifier (e.g., "gemma-3-27b", "gemini-2.5-pro").
            temperature: Sampling temperature for generation.
            max_output_tokens: Maximum tokens in generated program.
        """
        # Initialize client with API key from environment
        self._client = genai.Client(
            api_key=os.environ.get("GOOGLE_API_KEY"),
        )
        self._model = model
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        """Build the system prompt for the planner.

        Returns:
            The system prompt string.
        """
        return '''You are an expert Python programmer specializing in writing inference programs for constrained text generation using Sequential Monte Carlo (SMC).

## YOUR TASK
Generate a complete, syntactically correct Python class that inherits from `BaseInferenceModel` to solve constrained text generation tasks. The class will be executed by an SMC inference engine with multiple particles.

## OUTPUT FORMAT
- Output ONLY the Python class code
- Do NOT wrap in markdown code blocks (no ```)
- Do NOT include any explanations, comments outside code, or preamble
- The class MUST be named exactly `InferenceModel`
- The code must be complete and syntactically valid

## CLASS STRUCTURE

```python
class InferenceModel(BaseInferenceModel):
    def __init__(self, context, max_tokens=128):
        super().__init__(context, max_tokens)
        # Initialize your state variables here
        # e.g., self.word_count = 0, self.target = 5

    async def step(self):
        """Called repeatedly by SMC engine. Generate one unit (token/word) per call.
        Call `await self.end()` when generation is complete."""
        # Your generation logic here
        pass

    def check(self, text: str) -> bool:
        """Validate if the generated text satisfies all constraints.
        Returns True if valid, False otherwise."""
        return True
```

## AVAILABLE METHODS

### Token/Word Generation
- `await self.next_token()` -> str
  Samples a single token from the language model and returns it.

- `await self.next_telugu_word()` -> str
  Samples tokens until a word boundary (space, punctuation, or EOS).
  Returns the complete word (stripped of trailing whitespace).

### Constraints & Control
- `self.condition(predicate: bool)` -> None
  Hard constraint. Sets particle weight to 0 if predicate is False.
  Use for constraints that MUST be satisfied.

- `await self.observe(text: str)` -> None
  Forces specific text into generation and weights by its probability.
  Use for injecting required substrings.

- `await self.end()` -> None
  Signals that generation is complete. MUST be called when done.

### State Access
- `self.context.generated_text` -> str
  The text generated so far (not including the prompt).

- `self._finished` -> bool
  Whether end() has been called.

- `self.weight` -> float
  Current particle weight (modified by condition/observe).

## TELUGU LANGUAGE SPECIFICS
- Words are separated by spaces
- Sentence-ending punctuation: '।' (purna virama), '.', '?', '!'
- Count words by splitting on whitespace: `len(text.strip().split())`
- Each Telugu word consists of aksharams (syllabic units)
- Telugu Unicode range: U+0C00 to U+0C7F
- IMPORTANT: Output must be ONLY Telugu script. NO English words, NO translations, NO explanations.
- IMPORTANT: Output must be a SINGLE LINE sentence. NO newlines, NO multi-line output, NO lists or fragments.

## HELPER FUNCTIONS AVAILABLE
- `is_telugu_word(word: str) -> bool`: Returns True if word contains Telugu characters
- `is_telugu_text(text: str) -> bool`: Returns True if entire text is Telugu

## EXAMPLE: Generate exactly 5 Telugu words

class InferenceModel(BaseInferenceModel):
    def __init__(self, context, max_tokens=128):
        super().__init__(context, max_tokens)
        self.target_words = 5
        self.word_count = 0

    async def step(self):
        # Check if we've reached target - end generation
        if self.word_count >= self.target_words:
            await self.end()
            return

        # Generate one Telugu word
        word = await self.next_telugu_word()

        # Only count non-empty words
        if word.strip():
            self.word_count += 1

        # End after reaching target
        if self.word_count >= self.target_words:
            await self.end()

    def check(self, text: str) -> bool:
        # Must be a single line (no newlines = coherent sentence)
        lines = [l for l in text.strip().split('\\n') if l.strip()]
        if len(lines) != 1:
            return False

        # Split on whitespace and filter empty strings
        words = [w for w in text.strip().split() if w]

        # Must have EXACTLY target_words
        if len(words) != self.target_words:
            return False

        # Every word must contain at least one Telugu character (U+0C00-U+0C7F)
        for word in words:
            has_telugu = any('\\u0C00' <= c <= '\\u0C7F' for c in word)
            if not has_telugu:
                return False

        return True

## CRITICAL REMINDERS
1. Always call `await self.end()` when generation is complete
2. The `step()` method is async - use `await` for all async methods
3. Return early from `step()` if already finished to avoid extra generation
4. The `check()` method receives the final generated text for validation
5. Output raw Python code only - no markdown formatting
6. IMPORTANT: The check() method MUST verify that ALL words are Telugu (no English)'''

    def generate_program(
        self,
        task_description: str,
        previous_error: Optional[str] = None,
    ) -> str:
        """Generate an inference program for the given task.

        Args:
            task_description: Natural language description of the task.
            previous_error: Error from previous attempt (for retry logic).

        Returns:
            Python code string defining an InferenceModel class.
        """
        # Build the full prompt (system + user message)
        # Some models (like Gemma) don't support system_instruction,
        # so we prepend it to the user message
        user_message = f"{self._system_prompt}\n\n---\n\nTask: {task_description}"

        if previous_error:
            user_message += f"""

The previous program produced this error:
```
{previous_error}
```
Please fix the program."""

        # Try with system_instruction first, fall back to embedding in prompt
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_message,
                config=types.GenerateContentConfig(
                    temperature=self._temperature,
                    max_output_tokens=self._max_output_tokens,
                ),
            )
        except Exception as e:
            # If that fails, try without any special config
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_message,
            )

        return self._extract_code(response.text)

    def _extract_code(self, response: str) -> str:
        """Extract Python code from the response.

        Args:
            response: Raw response from the model.

        Returns:
            Extracted Python code string.
        """
        text = response.strip()

        # Try to extract from ```python ... ``` blocks (with or without closing)
        pattern = r"```python\s*\n(.*?)(?:```|$)"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return matches[0].strip()

        # Try to extract from ``` ... ``` blocks
        pattern = r"```\s*\n?(.*?)(?:```|$)"
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            return matches[0].strip()

        # Remove any leading ``` markers if present
        if text.startswith("```"):
            lines = text.split("\n")
            # Skip first line (```python or ```)
            text = "\n".join(lines[1:])
            # Remove trailing ``` if present
            if text.rstrip().endswith("```"):
                text = text.rstrip()[:-3]
            return text.strip()

        # Return as-is (already raw code)
        return text
