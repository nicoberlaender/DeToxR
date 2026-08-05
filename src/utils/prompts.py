"""
Prompts loader and builder for toxicological assessment.

This module provides utilities for loading prompt templates and building
formatted prompts from patient data samples or datasets. Supports both single
sample and batch processing.
"""

from pathlib import Path
from typing import List, Dict, Any, Union
from datasets import Dataset

PROMPTS_DIR = Path(__file__).parent.parent.parent / "prompts"

# History columns mapping to substance names
HISTORY_COLUMNS = {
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

# All substance names in order
SUBSTANCE_NAMES = list(HISTORY_COLUMNS.values())

SUBSTANCE_HISTORY_TEXT = """
### Substance Indications:
There are indications that the patient consumed the following substances.
This means it was mentioned that the patient took these substances, or that they are currently used for substitution:
{history_substances}
"""


def load_prompt(filename: str) -> str:
    """
    Load a prompt from a markdown file.
    
    Args:
        filename: Name of the prompt file in the prompts directory
        
    Returns:
        Contents of the prompt file
    """
    filepath = PROMPTS_DIR / filename
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_prompt_from_sample(
    sample: Dict[str, Any],
    template_filename: str = "user_prompt_template_poly_thinking.md",
) -> str:
    """
    Build a formatted prompt from a single patient data sample.
    
    Args:
        sample: Dictionary containing patient data (from dataset or dataframe row)
        template_filename: Name of the prompt template file to use
        
    Returns:
        Formatted prompt string
    """
    template = load_prompt(template_filename)
    
    # Build history as text list
    history_substances = []
    for col, subst_name in HISTORY_COLUMNS.items():
        if col in sample and sample[col] == 1:
            history_substances.append(f"- {subst_name}")
    
    history_substances_text = "\n".join(history_substances)
    substance_history = SUBSTANCE_HISTORY_TEXT.format(
        history_substances=history_substances_text
    )
    
    format_kwargs = dict(
        age=sample.get("Ageyears", "N/A"),
        sex=("Male" if sample.get("Sex") == 0 else "Female"),
        patient_history=sample.get("History", ""),
        physical_examination=sample.get("Physical", ""),
        ekg_findings=sample.get("EKG findings", ""),
        ambulance_to_hospital=(True if sample.get("AmbulancetoHospital") == 1 else False),
        ethanol_coingested=(True if sample.get("Ethanolcoingested") == 1 else False),
        cardiac_arrest=(True if sample.get("Incardiacarrest") == 1 else False),
        first_lactate=sample.get("FirstLactate", "N/A"),
        temperature=sample.get("Temperature", "N/A"),
        gsc=sample.get("ConsciouslevelGCS", "N/A"),
        coma_admission=(True if sample.get("Comaadmission") == 1 else False),
        heart_rate=sample.get("Heartrate", "N/A"),
        systolic_bp=sample.get("SystolicBP", "N/A"),
        diastolic_bp=sample.get("DiastolicBP", "N/A"),
        respiratory_rate=sample.get("Respiratoryrate", "N/A"),
        preclinical_incubation=(True if sample.get("Intubatedlocation") in [1, 3] else False),
        preclinical_sedation=(True if sample.get("Sedationlocation") in [1, 3] else False),
        preclinical_naloxone=(True if sample.get("Naloxonlocation") in [1, 3] else False),
        vomiting=(True if sample.get("Vomiting") == 1 else False),
        hyperthermia=(True if sample.get("Hyperthermia") == 1 else False),
        headache=(True if sample.get("Headache") == 1 else False),
        anxiety=(True if sample.get("Anxiety") == 1 else False),
        hallucinations=(True if sample.get("Hallucinations") == 1 else False),
        agitation_aggression=(True if sample.get("AgitationAggression") == 1 else False),
        psychosis=(True if sample.get("Psychosis") == 1 else False),
        seizures=(True if sample.get("Suizures") == 1 else False),
        palpitations=(True if sample.get("Palpitations") == 1 else False),
        chest_pain=(True if sample.get("Chestpain") == 1 else False),
        hypertension=(True if sample.get("Hypertension") == 1 else False),
        hypotension=(True if sample.get("Hypotension") == 1 else False),
        arrythmia=(True if sample.get("Arrhythmia") == 1 else False),
        substance_history=substance_history,
    )
    
    return template.format(**format_kwargs)


def build_prompts_from_dataset(
    dataset: Union[Dataset, List[Dict[str, Any]]],
    template_filename: str = "user_prompt_template_poly_thinking.md",
) -> List[str]:
    """
    Build formatted prompts from a dataset or list of samples.
    
    Args:
        dataset: HuggingFace Dataset or list of dictionaries containing patient data
        template_filename: Name of the prompt template file to use
        
    Returns:
        List of formatted prompt strings
    """
    if isinstance(dataset, Dataset):
        samples = [dataset[i] for i in range(len(dataset))]
    else:
        samples = dataset
    
    return [
        build_prompt_from_sample(sample, template_filename)
        for sample in samples
    ]
