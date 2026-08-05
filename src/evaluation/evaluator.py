import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Set, Union, Any
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    hamming_loss,
)
import re


# Mapping from Analytics column names to substance names
SUBSTANCE_MAPPING = {
    "AnalyticsOpiates": "Opiates",
    "AnalyticsMethadone": "Methadone",
    "AnalyticsBuprenorphine": "Buprenorphine",
    "AnalyticsOpioidsFentanylTramadol": "Fentanyl/Tramadol",
    "AnalyticsBenzodiazepinesZSubstances": "Benzodiazepines/Z-Substances",
    "AnalyticsGBLGHB": "GBL/GHB",
    "AnalyticsTHC": "THC",
    "AnalyticsCocaine": "Cocaine",
    "AnalyticsNPSCathinones": "Synthetic Cathinones",
    "AnalyticssyntheticCannabinoids": "Synthetic Cannabinoids",
    "AnalyticsKetamin": "Ketamine",
    "AnalyticsPregabalin": "Pregabalin",
    "AnalyticsAmphetaminesMDMA": "Amphetamines/MDMA",
    "AnalyticsLSD": "LSD",
}

# Mapping from History column names to substance names
HISTORY_MAPPING = {
    "HistoryOpiates": "Opiates",
    "HistoryMethadone": "Methadone",
    "HistoryBuprenorphine": "Buprenorphine",
    "HistoryOpioidsFentanylTramadol": "Fentanyl/Tramadol",
    "HistoryBenzodiazepinesZSubstances": "Benzodiazepines/Z-Substances",
    "HistoryGBLGHB": "GBL/GHB",
    "HistoryTHC": "THC",
    "HistoryCocaine": "Cocaine",
    "HistoryNPSCathinones": "Synthetic Cathinones",
    "HistorysyntheticCannabinoids": "Synthetic Cannabinoids",
    "HistoryKetamin": "Ketamine",
    "HistoryPregabalin": "Pregabalin",
    "HistoryAmphetaminesMDMA": "Amphetamines/MDMA",
    "HistoryLSD": "LSD",
}

# Reverse mapping for normalization
SUBSTANCE_TO_CANONICAL = {}
for canonical_name in SUBSTANCE_MAPPING.values():
    SUBSTANCE_TO_CANONICAL[canonical_name.lower()] = canonical_name


class PolyIntoxicationEvaluator:
    
    def __init__(self):
        self.substance_names = sorted(list(SUBSTANCE_MAPPING.values()))
    
    def normalize_substance_name(self, prediction: str) -> str:
        """Normalize a predicted substance name."""
        pred_lower = prediction.strip().lower()
        
        if pred_lower in SUBSTANCE_TO_CANONICAL:
            return SUBSTANCE_TO_CANONICAL[pred_lower]
        
        # Try partial matching
        for key, canonical in SUBSTANCE_TO_CANONICAL.items():
            if key in pred_lower or pred_lower in key:
                return canonical
        
        return prediction
    
    def parse_prediction_string(self, pred_str: str) -> Set[str]:
        """
        Parse a prediction string to extract the set of substances.
        
        Handles both JSON and list formats.
        """
        pred_str = pred_str.strip()
        
        # Try to parse as JSON first
        try:
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', pred_str, re.DOTALL)
            if json_match:
                pred_str = json_match.group(1)
            
            pred_dict = json.loads(pred_str)
            
            if isinstance(pred_dict, dict):
                normalized = set()
                for substance, value in pred_dict.items():
                    if value == 1 or value == "1":
                        normalized_name = self.normalize_substance_name(substance)
                        if normalized_name:
                            normalized.add(normalized_name)
                return normalized
        except (json.JSONDecodeError, ValueError):
            pass
        
        # Old list format parsing
        pred_str = re.sub(r'^\[|\]$', '', pred_str)
        pred_str = re.sub(r'^"(.*)"$', r'\1', pred_str)
        pred_str = re.sub(r"^'(.*)'$", r'\1', pred_str)
        
        substances = [s.strip() for s in pred_str.split(',')]
        
        normalized = set()
        for substance in substances:
            if substance:
                normalized_name = self.normalize_substance_name(substance)
                if normalized_name:
                    normalized.add(normalized_name)
        
        return normalized
    
    def sets_to_binary_matrix(
        self,
        label_sets: List[Set[str]],
        all_labels: List[str]
    ) -> np.ndarray:
        """Convert list of label sets to binary matrix."""
        n_samples = len(label_sets)
        n_labels = len(all_labels)
        
        matrix = np.zeros((n_samples, n_labels), dtype=int)
        
        for i, label_set in enumerate(label_sets):
            for j, label in enumerate(all_labels):
                if label in label_set:
                    matrix[i, j] = 1
        
        return matrix
    
    def evaluate(
        self,
        y_true_sets: List[Set[str]],
        y_pred_strings: List[str],
        history_sets: List[Set[str]] = None
    ) -> Dict[str, Any]:
        """
        Calculate evaluation metrics for polyintoxication predictions.
        
        Args:
            y_true_sets: Ground truth label sets
            y_pred_strings: Predicted label strings (to be parsed)
            history_sets: Optional history label sets for divergence metrics
            
        Returns:
            Dictionary containing evaluation metrics
        """
        # Parse predictions
        y_pred_sets = [self.parse_prediction_string(pred) for pred in y_pred_strings]
        
        # Collect all labels
        pred_labels = set()
        for pred_set in y_pred_sets:
            pred_labels.update(pred_set)
        
        unknown_labels = pred_labels - set(self.substance_names)
        if unknown_labels:
            print(f"\nWarning: Found {len(unknown_labels)} unknown substances: {unknown_labels}")
            all_labels = self.substance_names + sorted(list(unknown_labels))
        else:
            all_labels = self.substance_names
        
        # Convert to binary matrices
        y_true_matrix = self.sets_to_binary_matrix(y_true_sets, all_labels)
        y_pred_matrix = self.sets_to_binary_matrix(y_pred_sets, all_labels)
        
        # Calculate metrics
        hamming = hamming_loss(y_true_matrix, y_pred_matrix)
        
        # Exact match ratio
        exact_matches = sum(1 for i in range(len(y_true_sets)) if y_true_sets[i] == y_pred_sets[i])
        exact_match = exact_matches / len(y_true_sets)
        
        # Precision, recall, F1
        precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
            y_true_matrix, y_pred_matrix, average='micro', zero_division=0
        )
        
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true_matrix, y_pred_matrix, average='macro', zero_division=0
        )
        
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true_matrix, y_pred_matrix, average='weighted', zero_division=0
        )
        
        precision_per_label, recall_per_label, f1_per_label, support_per_label = (
            precision_recall_fscore_support(
                y_true_matrix, y_pred_matrix, average=None, zero_division=0
            )
        )
        
        # Per-label statistics
        true_positives = (y_true_matrix * y_pred_matrix).sum(axis=0)
        false_positives = ((1 - y_true_matrix) * y_pred_matrix).sum(axis=0)
        false_negatives = (y_true_matrix * (1 - y_pred_matrix)).sum(axis=0)
        true_negatives = ((1 - y_true_matrix) * (1 - y_pred_matrix)).sum(axis=0)
        
        # Calculate specificity per label: Specificity = TN / (TN + FP)
        specificity_per_label = np.divide(
            true_negatives,
            true_negatives + false_positives,
            out=np.zeros_like(true_negatives, dtype=float),
            where=(true_negatives + false_positives) != 0
        )
        
        # Calculate FPR and FNR using their relationships to Specificity and Recall
        # FPR = 1 - Specificity, FNR = 1 - Recall
        fpr_per_label = 1.0 - specificity_per_label
        fnr_per_label = 1.0 - recall_per_label
        
        # Calculate macro-averaged metrics
        specificity_macro = float(np.mean(specificity_per_label))
        fpr_macro = 1.0 - specificity_macro  # FPR = 1 - Specificity
        fnr_macro = 1.0 - recall_macro  # FNR = 1 - Recall
        
        # Calculate micro-averaged metrics (aggregate counts across labels)
        tp_micro = int(true_positives.sum())
        fp_micro = int(false_positives.sum())
        fn_micro = int(false_negatives.sum())
        tn_micro = int(true_negatives.sum())
        
        specificity_micro = (
            tn_micro / (tn_micro + fp_micro) if (tn_micro + fp_micro) > 0 else 0.0
        )
        fpr_micro = 1.0 - specificity_micro
        fnr_micro = fn_micro / (tp_micro + fn_micro) if (tp_micro + fn_micro) > 0 else 0.0
        
        results = {
            'hamming_loss': float(hamming),
            'exact_match_ratio': float(exact_match),
            'precision_micro': float(precision_micro),
            'recall_micro': float(recall_micro),
            'f1_micro': float(f1_micro),
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'f1_macro': float(f1_macro),
            'precision_weighted': float(precision_weighted),
            'recall_weighted': float(recall_weighted),
            'f1_weighted': float(f1_weighted),
            'specificity_macro': specificity_macro,
            'fpr_macro': fpr_macro,
            'fnr_macro': fnr_macro,
            'specificity_micro': float(specificity_micro),
            'fpr_micro': float(fpr_micro),
            'fnr_micro': float(fnr_micro),
            'labels': all_labels,
            'precision_per_label': precision_per_label.tolist(),
            'recall_per_label': recall_per_label.tolist(),
            'f1_per_label': f1_per_label.tolist(),
            'support_per_label': support_per_label.tolist(),
            'specificity_per_label': specificity_per_label.tolist(),
            'fpr_per_label': fpr_per_label.tolist(),
            'fnr_per_label': fnr_per_label.tolist(),
            'true_positives': true_positives.tolist(),
            'false_positives': false_positives.tolist(),
            'false_negatives': false_negatives.tolist(),
            'true_negatives': true_negatives.tolist(),
        }
        
        # Calculate divergence metrics if history is provided
        if history_sets is not None:
            history_matrix = self.sets_to_binary_matrix(history_sets, all_labels)
            
            # Deviation Rate (how often model deviates from history in general)
            deviation_rate = (y_pred_matrix != history_matrix).mean()
            
            # Identify the subset where ground truth diverges from history
            # mask shape: (n_samples, n_labels)
            dev_mask = (y_true_matrix != history_matrix)
            
            if dev_mask.sum() > 0:
                # Flatten the arrays for the deviation subset
                y_true_dev = y_true_matrix[dev_mask]
                y_pred_dev = y_pred_matrix[dev_mask]
                
                # Calculate micro metrics on this subset
                accuracy_dev = accuracy_score(y_true_dev, y_pred_dev)
                
                precision_dev, recall_dev, f1_dev, _ = precision_recall_fscore_support(
                    y_true_dev, y_pred_dev, average='binary', zero_division=0
                )
                
                # Specificity on deviations
                # TN in deviation subset: ground truth=0 (and history=1), predicted=0
                tn_dev = ((y_true_dev == 0) & (y_pred_dev == 0)).sum()
                fp_dev = ((y_true_dev == 0) & (y_pred_dev == 1)).sum()
                specificity_dev = tn_dev / (tn_dev + fp_dev) if (tn_dev + fp_dev) > 0 else 0.0
                
                # FPR and FNR
                fpr_dev = 1.0 - specificity_dev
                fnr_dev = 1.0 - recall_dev
                
                # Detailed counts for per-label analysis
                # True Positives where history=0 (discovering new substances not in history)
                tp_novel = ((y_true_matrix == 1) & (y_pred_matrix == 1) & (history_matrix == 0)).sum(axis=0)
                
                # True Negatives where history=1 (correctly rejecting historical substances)
                tn_corrective = ((y_true_matrix == 0) & (y_pred_matrix == 0) & (history_matrix == 1)).sum(axis=0)
                
                # Novel opportunities (true positives not in history)
                novel_opportunities = ((y_true_matrix == 1) & (history_matrix == 0)).sum()
                
                # Correction opportunities (substances in history but not in ground truth)
                correction_opportunities = ((y_true_matrix == 0) & (history_matrix == 1)).sum()
                
                # Store metrics
                results['deviation_rate'] = float(deviation_rate)
                results['accuracy_deviations'] = float(accuracy_dev)
                results['precision_deviations'] = float(precision_dev)
                results['recall_deviations'] = float(recall_dev)  # Formerly novel_discovery_rate
                results['f1_deviations'] = float(f1_dev)
                results['specificity_deviations'] = float(specificity_dev)  # Formerly history_correction_rate
                results['fpr_deviations'] = float(fpr_dev)
                results['fnr_deviations'] = float(fnr_dev)
                
                results['tp_novel'] = tp_novel.tolist()
                results['tp_novel_total'] = int(tp_novel.sum())
                results['tn_corrective'] = tn_corrective.tolist()
                results['tn_corrective_total'] = int(tn_corrective.sum())
                results['novel_opportunities'] = int(novel_opportunities)
                results['correction_opportunities'] = int(correction_opportunities)
        
        return results
    
    def print_results(self, metrics: Dict[str, Any]):
        """Print evaluation results in a formatted way."""
        print("\n" + "="*80)
        print("EVALUATION RESULTS - Polyintoxication Classification (Multilabel)")
        print("="*80)
        
        print(f"\nOverall Metrics:")
        print(f"  Hamming Loss:       {metrics['hamming_loss']:.4f} (lower is better)")
        print(f"  Exact Match Ratio:  {metrics['exact_match_ratio']:.4f} ({metrics['exact_match_ratio']*100:.2f}%)")
        
        print(f"\nMicro-averaged Metrics:")
        print(f"  Precision: {metrics['precision_micro']:.4f}")
        print(f"  Recall:    {metrics['recall_micro']:.4f}")
        print(f"  F1 Score:  {metrics['f1_micro']:.4f}")
        print(f"  Specificity: {metrics['specificity_micro']:.4f}")
        print(f"  FPR:         {metrics['fpr_micro']:.4f}")
        print(f"  FNR:         {metrics['fnr_micro']:.4f}")
        
        print(f"\nMacro-averaged Metrics:")
        print(f"  Precision:   {metrics['precision_macro']:.4f}")
        print(f"  Recall:      {metrics['recall_macro']:.4f}")
        print(f"  F1 Score:    {metrics['f1_macro']:.4f}")
        print(f"  Specificity: {metrics['specificity_macro']:.4f}")
        print(f"  FPR:         {metrics['fpr_macro']:.4f}")
        print(f"  FNR:         {metrics['fnr_macro']:.4f}")
        
        print(f"\nWeighted-averaged Metrics:")
        print(f"  Precision: {metrics['precision_weighted']:.4f}")
        print(f"  Recall:    {metrics['recall_weighted']:.4f}")
        print(f"  F1 Score:  {metrics['f1_weighted']:.4f}")
        
        # Print divergence metrics if available
        if 'recall_deviations' in metrics:
            print(f"\nDeviation Subset Metrics (Ground Truth != History):")
            print(f"  Deviation Rate: {metrics['deviation_rate']:.4f} ({metrics['deviation_rate']*100:.2f}% of all values)")
            print(f"  Accuracy:       {metrics['accuracy_deviations']:.4f}")
            print(f"  Precision:      {metrics['precision_deviations']:.4f}")
            print(f"  Recall:         {metrics['recall_deviations']:.4f}")
            print(f"  F1 Score:       {metrics['f1_deviations']:.4f}")
            print(f"  Specificity:    {metrics['specificity_deviations']:.4f}")
            print(f"  FPR:            {metrics['fpr_deviations']:.4f}")
            print(f"  FNR:            {metrics['fnr_deviations']:.4f}")
            
            print(f"\n  Detailed Counts:")
            print(f"    - Novel TPs found:                {metrics['tp_novel_total']} / {metrics['novel_opportunities']} opportunities")
            print(f"    - Historical substances filtered: {metrics['tn_corrective_total']} / {metrics['correction_opportunities']} opportunities")
        
        print(f"\nPer-Label Metrics:")
        
        # Adjust header if divergence metrics are present
        if 'tp_novel' in metrics:
            print(f"{'Substance':<35} {'Prec':<8} {'Rec':<8} {'F1':<8} {'Spec':<8} {'FPR':<8} {'FNR':<8} {'Supp':<8} {'TP':<6} {'FP':<6} {'FN':<6} {'TP_N':<6} {'TN_C':<6}")
            print("-" * 150)
        else:
            print(f"{'Substance':<35} {'Prec':<8} {'Rec':<8} {'F1':<8} {'Spec':<8} {'FPR':<8} {'FNR':<8} {'Supp':<8} {'TP':<6} {'FP':<6} {'FN':<6}")
            print("-" * 120)
        
        for i, label in enumerate(metrics['labels']):
            precision = metrics['precision_per_label'][i]
            recall = metrics['recall_per_label'][i]
            f1 = metrics['f1_per_label'][i]
            specificity = metrics['specificity_per_label'][i]
            fpr = metrics['fpr_per_label'][i]
            fnr = metrics['fnr_per_label'][i]
            support = metrics['support_per_label'][i]
            tp = metrics['true_positives'][i]
            fp = metrics['false_positives'][i]
            fn = metrics['false_negatives'][i]
            
            if 'tp_novel' in metrics:
                tp_n = metrics['tp_novel'][i]
                tn_c = metrics['tn_corrective'][i]
                print(f"{label:<35} {precision:<8.4f} {recall:<8.4f} {f1:<8.4f} {specificity:<8.4f} {fpr:<8.4f} {fnr:<8.4f} "
                      f"{support:<8.0f} {tp:<6.0f} {fp:<6.0f} {fn:<6.0f} {tp_n:<6.0f} {tn_c:<6.0f}")
            else:
                print(f"{label:<35} {precision:<8.4f} {recall:<8.4f} {f1:<8.4f} {specificity:<8.4f} {fpr:<8.4f} {fnr:<8.4f} "
                      f"{support:<8.0f} {tp:<6.0f} {fp:<6.0f} {fn:<6.0f}")
        
        print("\n" + "="*80)


def evaluate_results(
    predictions_path: Union[str, Path],
    ground_truth_substances: List[Set[str]],
    save_path: Union[str, Path] = None,
    history_substances: List[Set[str]] = None
) -> Dict[str, Any]:
    # Load predictions
    with open(predictions_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
    
    # Check lengths match
    if len(predictions) != len(ground_truth_substances):
        raise ValueError(
            f"Mismatch: {len(ground_truth_substances)} ground truth samples, "
            f"{len(predictions)} predictions"
        )
    
    evaluator = PolyIntoxicationEvaluator()
    metrics = evaluator.evaluate(ground_truth_substances, predictions, history_substances)
    evaluator.print_results(metrics)
    
    # Save results if requested
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump({'evaluation_results': metrics}, f, indent=4)
        print(f"\nEvaluation results saved to: {save_path}")
    
    return metrics

