from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType
from trl import GRPOConfig, GRPOTrainer
import time
import argparse
import yaml
from pathlib import Path
import sys
import re
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_loader import create_prompt_dataset, SUBSTANCE_NAMES

REASONING_START = "<reasoning>"
REASONING_END = "</reasoning>"

def extract_solution(text: str) -> str:
    match = re.search(f"{REASONING_START}(.*?){REASONING_END}", text, re.DOTALL)
    return match.group(1) if match else None

def extract_json_text(text: str) -> dict:
    match = re.search(r"```json\s*([\s\S]*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None

def format_reward(completions, **kwargs):
    """Check format: reasoning tags, JSON tags, and valid JSON structure (0-1)."""
    rewards = []
    
    for completion in completions:
        reward = 0.0
        content = completion[0]["content"]
        
        try:
            # Component 1: Check for reasoning tags (0.25 points)
            solution = extract_solution(content)
            if not solution:
                rewards.append(reward)
                continue
            reward += 0.25

            # Component 2: Check for JSON tags (0.25 points)
            json_text = extract_json_text(content)
            if not json_text:
                rewards.append(reward)
                continue
            reward += 0.25
            
            # Component 3: Validate JSON structure (0.5 points)
            json_obj = json.loads(json_text)
            
            if json_obj is not None and isinstance(json_obj, dict):
                # Check if all required substance keys are present
                if set(json_obj.keys()) == set(SUBSTANCE_NAMES):
                    # Check if all values are binary (0 or 1)
                    all_valid = all(
                        isinstance(val, int) and val in [0, 1] 
                        for val in json_obj.values()
                    )
                    if not all_valid:
                        rewards.append(reward)
                        continue
            reward += 0.5

        except Exception:
            rewards.append(reward)
            continue
        
        rewards.append(reward)
    
    return rewards


def f1_reward(completions, answer, **kwargs):
    """
    F1-based reward for standard (0/1) substance prediction.
    Computes micro-averaged F1 across all substances.
    
    Positive class is 1 (substance present).
    Returns reward in 0-1 range.
    """
    rewards = []
    
    for completion, ans in zip(completions, answer):
        try:
            content = completion[0]["content"]
            
            json_text = extract_json_text(content)
            if not json_text:
                rewards.append(0.0)
                continue
                
            pred_json = json.loads(json_text)
            
            if not (pred_json is not None and isinstance(pred_json, dict)):
                rewards.append(0.0)
                continue
            
            if set(pred_json.keys()) != set(SUBSTANCE_NAMES):
                rewards.append(0.0)
                continue
            
            gt_json = json.loads(extract_json_text(ans))
            
            # Count TP, FP, FN, TN across all substances
            tp = fp = fn = tn = 0
            
            for substance in SUBSTANCE_NAMES:
                gt_val = gt_json.get(substance)
                pred_val = pred_json.get(substance)
                
                gt_pos = gt_val == 1
                pred_pos = pred_val == 1
                
                if pred_pos and gt_pos:
                    tp += 1
                elif pred_pos and not gt_pos:
                    fp += 1
                elif not pred_pos and gt_pos:
                    fn += 1
                else:
                    tn += 1
            
            # Calculate F1 score
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                # No positives in GT and no positive predictions = perfect
                f1 = 1.0 if (tp + fn) == 0 and (tp + fp) == 0 else 0.0
            
            rewards.append(f1)
            
        except Exception:
            rewards.append(0.0)
    
    return rewards

def main():
    parser = argparse.ArgumentParser(
        description="Run GRPO on toxicology dataset"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model name or path"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default="train_split.xlsx",
        help="Path to training data file"
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default="val_split.xlsx",
        help="Path to validation data file"
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default="test_split.xlsx",
        help="Path to test data file"
    )

    args = parser.parse_args()
    
    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    system_prompt_file = "system_prompt_poly_thinking.md"
    user_prompt_template_file = "user_prompt_template_poly_thinking.md"
    print("Training in STANDARD mode (thinking)")

    # Load LoRA config from YAML
    lora_config_yaml = config.get('lora', {})
    lora_rank = lora_config_yaml.get('rank', 32)
    lora_alpha = lora_config_yaml.get('alpha', lora_rank * 2)
    lora_dropout = lora_config_yaml.get('dropout', 0.1)
    target_modules = lora_config_yaml.get('target_modules', ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    lora_bias = lora_config_yaml.get('bias', "none")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map = "auto",
        torch_dtype = "auto",
        trust_remote_code = False,
    )

    # Ensure we use the model's chat template/tokenization.
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    
    lora_config = LoraConfig(
        r = lora_rank,
        target_modules = target_modules,
        lora_alpha = lora_alpha,
        lora_dropout = lora_dropout,
        bias = lora_bias,
        task_type = TaskType.CAUSAL_LM,
    )

    dataset = create_prompt_dataset(
        system_prompt_file = system_prompt_file,
        user_prompt_template_file = user_prompt_template_file,
        train_file = args.train_file,
        val_file = args.val_file,
        test_file = args.test_file,
    )
    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]

    train_dataset = train_dataset.map(
        lambda x: {
            "prompt": [
                {"role": "system", "content": x["messages"][0]["content"]},
                {"role": "user", "content": x["messages"][1]["content"]},
            ],
            "answer": x["messages"][2]["content"]
        },
        remove_columns=["messages"],
    )
    val_dataset = val_dataset.map(
        lambda x: {
            "prompt": [
                {"role": "system", "content": x["messages"][0]["content"]},
                {"role": "user", "content": x["messages"][1]["content"]},
            ],
            "answer": x["messages"][2]["content"]
        },
        remove_columns=["messages"],
    )

    timestamp = time.time()
    output_dir = f"models/grpo/{args.model}_grpo_{timestamp}"

    # Load training config from YAML
    training_config = config.get('training', {})
    
    training_args = GRPOConfig(
        output_dir=output_dir,
        **training_config,
    )

    reward_funcs = [format_reward, f1_reward]
    
    trainer_kwargs = dict(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=lora_config,
    )
    
    try:
        # Newer TRL
        trainer = GRPOTrainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        # Older TRL
        trainer = GRPOTrainer(tokenizer=tokenizer, **trainer_kwargs)

    trainer.train()

if __name__ == "__main__":
    main()
