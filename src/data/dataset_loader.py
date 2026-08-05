"""
Dataset loader for toxicological patient data.

This module provides utilities for loading and processing toxicological patient data
from Excel files into HuggingFace Dataset format, suitable for batch inference and evaluation.
"""

from pathlib import Path
from typing import Union, List
import pandas as pd
import numpy as np
import json
from datasets import Dataset, DatasetDict
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.prompts import load_prompt, build_prompt_from_sample

LABEL_COLUMNS = [
    "AnalyticsOpiates",
    "AnalyticsMethadone",
    "AnalyticsBuprenorphine",
    "AnalyticsOpioidsFentanylTramadol",
    "AnalyticsBenzodiazepinesZSubstances",
    "AnalyticsGBLGHB",
    "AnalyticsTHC",
    "AnalyticsCocaine",
    "AnalyticsNPSCathinones",
    "AnalyticssyntheticCannabinoids",
    "AnalyticsKetamin",
    "AnalyticsPregabalin",
    "AnalyticsAmphetaminesMDMA",
    "AnalyticsLSD",
]

SUBSTANCE_NAMES = [
    "Opiates",
    "Methadone",
    "Buprenorphine",
    "Fentanyl/Tramadol",
    "Benzodiazepines/Z-Substances",
    "GBL/GHB",
    "THC",
    "Cocaine",
    "Synthetic Cathinones",
    "Synthetic Cannabinoids",
    "Ketamine",
    "Pregabalin",
    "Amphetamines/MDMA",
    "LSD",
]

# Mapping from label columns to substance names
ANALYTICS_TO_SUBSTANCE = {
    col: name for col, name in zip(LABEL_COLUMNS, SUBSTANCE_NAMES)
}


def get_substance_names_from_labels(label_vector: Union[List[int], np.ndarray]) -> List[str]:
    """
    Convert binary label vector to sorted list of substance names.
    
    Args:
        label_vector: Binary vector of shape (14,) where 1 indicates presence of substance
        
    Returns:
        Alphabetically sorted list of substance names where label is 1
        
    Example:
        >>> labels = [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
        >>> get_substance_names_from_labels(labels)
        ['Opiates', 'THC']
    """
    if isinstance(label_vector, np.ndarray):
        label_vector = label_vector.tolist()
    
    substances = [
        SUBSTANCE_NAMES[i] 
        for i, label in enumerate(label_vector) 
        if label == 1
    ]
    
    # Sort alphabetically for consistency
    # Note: During evaluation, these should be compared as sets (order-independent)
    return sorted(substances)


def get_labels_from_substance_names(substance_names: List[str]) -> List[int]:
    """
    Convert list of substance names to binary label vector.
    
    Args:
        substance_names: List of substance names
        
    Returns:
        Binary vector of shape (14,) where 1 indicates presence of substance
        
    Example:
        >>> substances = ['Opiates', 'THC']
        >>> get_labels_from_substance_names(substances)
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    """
    labels = [0] * len(SUBSTANCE_NAMES)
    
    for substance in substance_names:
        if substance in SUBSTANCE_NAMES:
            idx = SUBSTANCE_NAMES.index(substance)
            labels[idx] = 1
        else:
            raise ValueError(
                f"Unknown substance: {substance}. "
                f"Valid substances are: {SUBSTANCE_NAMES}"
            )
    
    return labels


def _load_split_from_excel(
    filepath: Union[str, Path],
    split_name: str
) -> Dataset:
    """
    Load a single split from an Excel file and convert to HuggingFace Dataset.
    
    Args:
        filepath: Path to the Excel file
        split_name: Name of the split (train/val/test) for logging
        
    Returns:
        HuggingFace Dataset with features and labels
    """
    print(f"Loading {split_name} split from {filepath}...")
    df = pd.read_excel(filepath)
    print(f"  Loaded {len(df)} samples")
    
    # Verify that all label columns exist
    missing_columns = [col for col in LABEL_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing label columns in {split_name} split: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )
    
    # Extract label vectors
    label_matrix = df[LABEL_COLUMNS].values
    
    # Verify labels are binary (0 or 1)
    unique_values = np.unique(label_matrix)
    if not np.all(np.isin(unique_values, [0, 1, np.nan])):
        raise ValueError(
            f"Label values in {split_name} split must be 0 or 1. "
            f"Found: {unique_values}"
        )
    
    # Replace NaN with 0
    label_matrix = np.nan_to_num(label_matrix, nan=0.0).astype(int)
    
    # Convert labels to substance names
    substances_list = [
        get_substance_names_from_labels(labels) 
        for labels in label_matrix
    ]
    
    # Get feature columns (everything except labels)
    feature_columns = [col for col in df.columns if col not in LABEL_COLUMNS]
    
    # Create dataset dictionary with proper type handling
    dataset_dict = {}
    for col in feature_columns:
        # Convert column to list and handle NaN values
        col_data = df[col].tolist()
        
        # Check if column contains string data
        if df[col].dtype == 'object':
            # Replace NaN with empty string for string columns
            col_data = ['' if pd.isna(val) else str(val) for val in col_data]
        else:
            # For numeric columns, replace NaN with None
            col_data = [None if pd.isna(val) else val for val in col_data]
        
        dataset_dict[col] = col_data
    
    # Add labels and substances
    dataset_dict["labels"] = label_matrix.tolist()
    dataset_dict["substances"] = substances_list
    
    # Create HuggingFace Dataset
    dataset = Dataset.from_dict(dataset_dict)
    
    return dataset


def load_toxicology_dataset(
    data_dir: Union[str, Path] = "data",
    train_file: str = "train_split.xlsx",
    val_file: str = "val_split.xlsx",
    test_file: str = "test_split.xlsx",
) -> DatasetDict:
    data_dir = Path(data_dir)
    
    # Verify directory exists
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    # Load each split
    train_path = data_dir / train_file
    val_path = data_dir / val_file
    test_path = data_dir / test_file
    
    # Check if files exist
    for path, name in [(train_path, "train"), (val_path, "validation"), (test_path, "test")]:
        if not path.exists():
            raise FileNotFoundError(f"{name} split file not found: {path}")
    
    train_dataset = _load_split_from_excel(train_path, "train")
    val_dataset = _load_split_from_excel(val_path, "validation")
    test_dataset = _load_split_from_excel(test_path, "test")
    
    # Create DatasetDict
    dataset_dict = DatasetDict({
        "train": train_dataset,
        "validation": val_dataset,
        "test": test_dataset,
    })
    
    print("\n" + "="*60)
    print("Dataset loading complete!")
    print("="*60)
    
    return dataset_dict

def create_prompt_dataset(
    data_dir: Union[str, Path] = "data",
    train_file: str = "train_split.xlsx",
    val_file: str = "val_split.xlsx",
    test_file: str = "test_split.xlsx",
    system_prompt_file: str = "system_prompt_poly_thinking.md",
    user_prompt_template_file: str = "user_prompt_template_poly_thinking.md",
) -> DatasetDict:
    """
    Create a prompt-based dataset for SFT/GRPO training.
    
    Args:
        data_dir: Directory containing the data files
        train_file: Name of the training data file
        val_file: Name of the validation data file
        test_file: Name of the test data file
        system_prompt_file: Name of the system prompt file
        user_prompt_template_file: Name of the user prompt template file
    
    Returns:
        DatasetDict with train, validation, and test splits
    """
    # Load the toxicology dataset
    dataset_dict = load_toxicology_dataset(
        data_dir=data_dir,
        train_file=train_file,
        val_file=val_file,
        test_file=test_file,
    )
    
    # Load the system prompt
    system_prompt = load_prompt(system_prompt_file)
    
    # Process each split
    prompt_datasets = {}
    for split_name, dataset in dataset_dict.items():
        print(f"\nProcessing {split_name} split...")
        
        messages_list = []
        
        for i in range(len(dataset)):
            sample = dataset[i]
            
            substances = sample["substances"]
            
            user_prompt = build_prompt_from_sample(sample, user_prompt_template_file)
            
            # Create ground truth JSON (0/1 for each substance)
            ground_truth = {}
            for substance_name in SUBSTANCE_NAMES:
                ground_truth[substance_name] = 1 if substance_name in substances else 0
            
            # Convert ground truth to JSON string
            ground_truth_json = "```json\n" + json.dumps(ground_truth, indent=2) + "\n```"
            
            # Create messages structure
            messages = [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                },
                {
                    "role": "assistant",
                    "content": ground_truth_json
                }
            ]
            
            messages_list.append({"messages": messages})
        
        # Create dataset from messages
        prompt_dataset = Dataset.from_list(messages_list)
        prompt_datasets[split_name] = prompt_dataset
        
        print(f"  {split_name}: {len(prompt_dataset)} samples")
    
    # Create DatasetDict
    prompt_dataset_dict = DatasetDict(prompt_datasets)
    
    return prompt_dataset_dict


def get_dataset_statistics(dataset_dict: DatasetDict) -> dict:
    """
    Compute statistics about the dataset.
    
    Args:
        dataset_dict: DatasetDict with train/validation/test splits
        
    Returns:
        Dictionary with statistics
    """
    stats = {
        "splits": {},
        "substances": {},
    }
    
    for split_name, dataset in dataset_dict.items():
        # Basic stats
        stats["splits"][split_name] = {
            "num_samples": len(dataset),
            "num_features": len(dataset.column_names) - 2,  # -2 for labels and substances
        }
        
        # Substance distribution
        label_matrix = np.array(dataset["labels"])
        for i, substance in enumerate(SUBSTANCE_NAMES):
            if substance not in stats["substances"]:
                stats["substances"][substance] = {}
            
            count = int(label_matrix[:, i].sum())
            percentage = (count / len(dataset)) * 100
            stats["substances"][substance][split_name] = {
                "count": count,
                "percentage": percentage,
            }
    
    return stats


if __name__ == "__main__":
    # Example usage
    print("Loading toxicology dataset...")
    print()
    
    # Load dataset
    dataset = load_toxicology_dataset()
    
    print("\n" + "="*60)
    print("Example: First training sample")
    print("="*60)
    
    # Show example
    sample = dataset["train"][0]
    print(f"\nPatient Age: {sample.get('Ageyears', 'N/A')}")
    print(f"Sex: {sample.get('Sex', 'N/A')}")
    print(f"\nLabels (binary vector): {sample['labels']}")
    print(f"Substances (sorted list): {sample['substances']}")
    
    # Show statistics
    print("\n" + "="*60)
    print("Dataset Statistics")
    print("="*60)
    stats = get_dataset_statistics(dataset)
    
    print("\nSplit sizes:")
    for split_name, split_stats in stats["splits"].items():
        print(f"  {split_name}: {split_stats['num_samples']} samples")
    
    print("\nSubstance distribution across splits:")
    for substance, split_data in stats["substances"].items():
        print(f"\n  {substance}:")
        for split_name, data in split_data.items():
            print(f"    {split_name}: {data['count']} ({data['percentage']:.1f}%)")
    
    # Create prompt-based dataset
    print("\n\n" + "="*60)
    print("Creating prompt-based dataset...")
    print("="*60)
    
    prompt_dataset = create_prompt_dataset()
    
    print("\n" + "="*60)
    print("Example: First training prompt")
    print("="*60)
    
    # Show example prompt
    first_prompt = prompt_dataset["train"][0]
    print("\nSystem message:")
    print(first_prompt["messages"][0]["content"][:200] + "...")
    print("\nUser message (first 500 chars):")
    print(first_prompt["messages"][1]["content"][:500] + "...")
    print("\nAssistant message (ground truth):")
    print(first_prompt["messages"][2]["content"])

