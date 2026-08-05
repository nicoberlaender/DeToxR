import argparse
import json
import time
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_toxicology_dataset
from src.inference import BatchModelInference
from src.utils import load_prompt, build_prompts_from_dataset
from src.utils.post_processing import extract_batch_outputs


def main():
    parser = argparse.ArgumentParser(
        description="Run batch inference on toxicology dataset"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model name or path"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="Dataset split to use (default: test)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing dataset splits"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for inference (default: 8)"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=16384,
        help="Maximum number of tokens to generate (default: 16384)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of samples to process (for testing)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save results (default: results)"
    )
    args = parser.parse_args()
    
    train_file = "train_split.xlsx"
    val_file = "val_split.xlsx"
    test_file = "test_split.xlsx"
    system_prompt_file = "system_prompt_poly_thinking.md"
    user_prompt_template = "user_prompt_template_poly_thinking.md"
    
    print("="*80)
    print("TOXICOLOGY SUBSTANCE DETECTION - BATCH INFERENCE")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Model: {args.model}")
    print(f"  Split: {args.split}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Max new tokens: {args.max_new_tokens}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Mode: poly (thinking)")
    if args.limit:
        print(f"  Sample limit: {args.limit}")
    print()
    
    # Load dataset
    print("Loading dataset...")
    dataset_dict = load_toxicology_dataset(
        data_dir=args.data_dir,
        train_file=train_file,
        val_file=val_file,
        test_file=test_file,
    )
    dataset = dataset_dict[args.split]
    
    # Limit samples if requested
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
        print(f"\nLimited to {len(dataset)} samples")
    
    # Load prompts
    print("\nLoading prompts...")
    system_prompt = load_prompt(system_prompt_file)
    user_prompts = build_prompts_from_dataset(
        dataset,
        user_prompt_template,
    )
    print(f"Built {len(user_prompts)} prompts")
    
    # Initialize model
    print(f"\nInitializing model: {args.model}")
    model = BatchModelInference(
        model_name=args.model,
        batch_size=args.batch_size,
    )
    
    # Run inference
    print("\nRunning batch inference...")
    start_time = time.time()
    
    outputs = model.infer_batch(
        system_prompt=system_prompt,
        user_prompts=user_prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        show_progress=True,
    )
    
    inference_time = time.time() - start_time
    samples_per_second = len(outputs) / inference_time if inference_time > 0 else 0
    avg_time_per_sample = inference_time / len(outputs) if len(outputs) > 0 else 0
    
    print(f"\nInference completed in {inference_time:.2f} seconds")
    print(f"Average time per sample: {avg_time_per_sample:.2f} seconds")
    print(f"Throughput: {samples_per_second:.2f} samples/second")
    
    # Extract and process outputs
    print("\nProcessing outputs...")
    final_outputs = extract_batch_outputs(outputs, args.model)
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_name = args.model.split('/')[-1]
    timestamp = time.time()
    
    output_file = output_dir / f"{model_name}_poly_{args.split}_{timestamp}.json"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_outputs, f, indent=4)
    
    print(f"\nResults saved to: {output_file}")
    
    # Save metadata
    metadata = {
        "model": args.model,
        "mode": "poly",
        "split": args.split,
        "num_samples": len(dataset),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "inference_time": inference_time,
        "avg_time_per_sample": avg_time_per_sample,
        "samples_per_second": samples_per_second,
        "timestamp": timestamp,
    }
    
    metadata_file = output_dir / f"{model_name}_poly_{args.split}_{timestamp}_metadata.json"
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"Metadata saved to: {metadata_file}")
    
    print("\n" + "="*80)
    print("INFERENCE COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
