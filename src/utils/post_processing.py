import re
from typing import List, Dict, Any, Union


def remove_thinking_blocks(text: str) -> str:
    # Remove <think>...</think> blocks (with opening tag)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Remove <thinking>...</thinking> blocks (with opening tag)
    text = re.sub(
        r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL | re.IGNORECASE
    )
    # Handle case where only closing tag exists (remove everything up to and including </think>)
    text = re.sub(r"^.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Handle case where only closing tag exists (remove everything up to and including </thinking>)
    text = re.sub(r"^.*?</thinking>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Clean up any extra whitespace
    text = text.strip()
    return text


def process_output(output: Union[List[Dict[str, Any]], str], model_name: str) -> str:
    # Handle string outputs directly
    if isinstance(output, str):
        return output

    # Handle list of messages (typical for chat models)
    if isinstance(output, list) and len(output) > 0:
        # Get the last message content
        if isinstance(output[-1], dict) and "content" in output[-1]:
            content = output[-1]["content"]
        else:
            content = str(output[-1])
    else:
        content = str(output)

    # Apply model-specific processing
    model_name_lower = model_name.lower()

    if "thinking" in model_name_lower or "qwen3-8b" in model_name_lower:
        # Remove thinking blocks for reasoning models
        return remove_thinking_blocks(content)
    elif "gpt-oss-20b" in model_name_lower:
        # Handle OpenAI-style output format
        if "assistantfinal" in content:
            return content.split("assistantfinal")[1].strip()
        return content
    else:
        # Default: return content as-is
        return content


def extract_batch_outputs(outputs: List[Any], model_name: str) -> List[str]:
    processed = []
    for output in outputs:
        # Handle pipeline output format
        if isinstance(output, list) and len(output) > 0:
            # Pipeline returns list of dicts with 'generated_text'
            if isinstance(output[0], dict) and "generated_text" in output[0]:
                generated_text = output[0]["generated_text"]
                # Extract the assistant's response (last message)
                if isinstance(generated_text, list):
                    processed.append(process_output(generated_text, model_name))
                else:
                    processed.append(process_output(generated_text, model_name))
            else:
                processed.append(process_output(output, model_name))
        else:
            processed.append(process_output(output, model_name))

    return processed
