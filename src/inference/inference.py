"""
Model inference classes with support for batch processing.

This module provides inference wrappers around HuggingFace pipelines
for batch processing.
"""

from typing import List, Dict, Any
from transformers import pipeline
from tqdm import tqdm


class BatchModelInference:

    def __init__(
        self,
        model_name: str,
        device_map: str = "auto",
        dtype: str = "auto",
        batch_size: int = 8,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.generator = pipeline(
            "text-generation",
            model=model_name,
            device_map=device_map,
            torch_dtype=dtype,
            batch_size=batch_size,
        )
        self.generator.tokenizer.padding_side = "left"
        self.generator.tokenizer.pad_token = self.generator.tokenizer.eos_token

    def infer_batch(
        self,
        system_prompt: str,
        user_prompts: List[str],
        max_new_tokens: int = 16384,
        temperature: float = 0.7,
        show_progress: bool = True,
        **kwargs,
    ) -> List[List[Dict[str, Any]]]:
        # Build message lists for each sample
        input_messages_batch = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            for user_prompt in user_prompts
        ]

        # Run batch inference
        # Note: HuggingFace pipeline handles batching automatically
        if show_progress:
            print(f"Running batch inference on {len(user_prompts)} samples...")
            print(f"Batch size: {self.batch_size}")

        outputs = []
        for i in tqdm(
            range(0, len(input_messages_batch), self.batch_size),
            disable=not show_progress,
            desc="Inference",
        ):
            batch = input_messages_batch[i : i + self.batch_size]
            batch_outputs = self.generator(
                batch, max_new_tokens=max_new_tokens, temperature=temperature, **kwargs
            )
            outputs.extend(batch_outputs)

        return outputs
