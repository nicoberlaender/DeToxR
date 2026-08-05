import argparse
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_toxicology_dataset
from src.evaluation import evaluate_results
from src.evaluation.evaluator import HISTORY_MAPPING


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate model predictions on toxicology dataset"
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to predictions JSON file"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "validation", "test"],
        help="Dataset split to evaluate against (default: test)"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing dataset splits"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation",
        help="Directory to save evaluation results (default: evaluation)"
    )
    args = parser.parse_args()
    
    train_file = "train_split.xlsx"
    val_file = "val_split.xlsx"
    test_file = "test_split.xlsx"
    
    print("="*80)
    print("TOXICOLOGY SUBSTANCE DETECTION - EVALUATION")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Predictions: {args.predictions}")
    print(f"  Mode: poly")
    print(f"  Split: {args.split}")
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
    
    # Extract ground truth (set of substance names per sample)
    print("\nExtracting ground truth labels...")
    ground_truth = [set(sample['substances']) for sample in dataset]
    
    # Extract history data for divergence metrics
    history = []
    for sample in dataset:
        history_set = set()
        for hist_col, substance_name in HISTORY_MAPPING.items():
            if hist_col in sample and sample[hist_col] == 1:
                history_set.add(substance_name)
        history.append(history_set)
    print(f"Loaded {len(history)} history records")
    print(f"Loaded {len(ground_truth)} ground truth labels")
    
    # Determine output path
    predictions_path = Path(args.predictions)
    output_dir = Path(args.output_dir)
    output_file = output_dir / f"{predictions_path.stem}_evaluation.json"
    
    # Run evaluation
    print("\nRunning evaluation...")
    evaluate_results(
        predictions_path=args.predictions,
        ground_truth_substances=ground_truth,
        save_path=output_file,
        history_substances=history,
    )
    
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
