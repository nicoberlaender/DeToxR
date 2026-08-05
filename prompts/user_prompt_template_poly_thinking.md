A patient has been admitted to the toxicological unit of a hospital.
Analyze the data and make a detailed toxicological assessment to identify the intoxication substances based on the provided information.
{substance_history}
### Patient Data:
- Age: {age}
- Sex: {sex}

### Patient History (German):
{patient_history}

### Physical Examination Report (German):
{physical_examination}

### ECG Data (German):
{ekg_findings}

### Examination Data:
- Ambulance to hospital: {ambulance_to_hospital}
- Ethanon coingested: {ethanol_coingested}
- Cardiac arrest: {cardiac_arrest}
- First lactate: {first_lactate}
- Temperature: {temperature}
- Glasgow Coma Scale: {gsc}
- Coma admission: {coma_admission}
- Heart rate: {heart_rate}
- Systolic blood pressure: {systolic_bp}
- Diastolic blood pressure: {diastolic_bp}
- Respiratory rate: {respiratory_rate}
- Preclinical incubation: {preclinical_incubation}
- Preclinical sedation: {preclinical_sedation}
- Preclinical naloxone: {preclinical_naloxone}

### Symptoms:
- Vomiting: {vomiting}
- Hyperthermia: {hyperthermia}
- Headache: {headache}
- Anxiety: {anxiety}
- Hallucinations: {hallucinations}
- Agitation/Aggression: {agitation_aggression}
- Psychosis: {psychosis}
- Seizures: {seizures}
- Palpitations: {palpitations}
- Chest pain: {chest_pain}
- Hypertension: {hypertension}
- Hypotension: {hypotension}
- Arrythmia: {arrythmia}

### Substance List:
The patient is intoxicated with none, one or multiple of the following substances:
- Opiates
- Methadone
- Buprenorphine
- Fentanyl/Tramadol
- Benzodiazepines/Z-Substances
- GBL/GHB
- THC
- Cocaine
- Synthetic Cathinones
- Synthetic Cannabinoids
- Ketamine
- Pregabalin
- Amphetamines/MDMA
- LSD

Think exhaustively in your mind before making your final diagnosis, enclosing your reasoning between <reasoning> and </reasoning> tags.
For each substance listed above, determine whether the patient is intoxicated with it (1) or not (0).
Only use the substance names provided above.
**Only output a valid JSON object**, nothing else.

### Output Format
```json
{{
  "Opiates": 0,
  "Methadone": 0,
  "Buprenorphine": 0,
  "Fentanyl/Tramadol": 0,
  "Benzodiazepines/Z-Substances": 0,
  "GBL/GHB": 0,
  "THC": 0,
  "Cocaine": 0,
  "Synthetic Cathinones": 0,
  "Synthetic Cannabinoids": 0,
  "Ketamine": 0,
  "Pregabalin": 0,
  "Amphetamines/MDMA": 0,
  "LSD": 0
}}
```
