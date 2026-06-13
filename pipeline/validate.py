import os
import json
import pandas as pd
from tqdm import tqdm

ENRICHED_DIR = "data/enriched"
VALIDATED_DIR = "data/validated"

os.makedirs(VALIDATED_DIR, exist_ok=True)

# ── Counters ─────────────────────────────────────────────────
total = 0
passed = 0
failed = 0
issues_log = []

# ── Clinical coherence rules ──────────────────────────────────
PEDIATRIC_EXCLUDED = [
    "type 2 diabetes", "coronary heart disease", "myocardial infarction",
    "chronic obstructive pulmonary disease", "alzheimer", "osteoporosis"
]

CONDITION_DRUG_MAP = {
    "diabetes":        ["metformin", "insulin", "glipizide", "sitagliptin", 
                        "jardiance", "ozempic", "trulicity", "januvia",
                        "victoza", "farxiga", "invokana", "rybelsus"],
    "hypertension":    ["lisinopril", "amlodipine", "losartan", "hydrochlorothiazide"],
    "asthma":          ["albuterol", "budesonide", "fluticasone", "montelukast"],
    "hypothyroidism":  ["levothyroxine"],
    "depression":      ["sertraline", "fluoxetine", "escitalopram", "bupropion"],
}

def check_pediatric_coherence(age, diagnoses):
    issues = []
    if age < 18:
        for d in diagnoses:
            desc = d.get("description", "").lower()
            for condition in PEDIATRIC_EXCLUDED:
                if condition in desc:
                    issues.append(f"Pediatric patient ({age}y) has adult condition: {desc}")
    return issues

def check_medication_coherence(diagnoses, medications):
    issues = []
    diag_text = " ".join([d.get("description", "").lower() for d in diagnoses])
    med_text  = " ".join([m.get("name", "").lower() for m in medications])
    for condition, expected_drugs in CONDITION_DRUG_MAP.items():
        if condition in diag_text:
            if not any(drug in med_text for drug in expected_drugs):
                issues.append(f"Condition '{condition}' present but no expected medication found")
    return issues

def check_vitals(vitals):
    issues = []
    checks = {
        "blood_pressure_systolic":  (50,  250),
        "blood_pressure_diastolic": (30,  150),
        "heart_rate":               (30,  220),
        "spo2_percent":             (70,  100),
        "temperature_c":            (35,  42),
        "bmi":                      (10,  70),
    }
    for field, (low, high) in checks.items():
        val = vitals.get(field)
        if val is not None and val != "":
            try:
                v = float(val)
                if not (low <= v <= high):
                    issues.append(f"Vital out of range: {field}={v} (expected {low}–{high})")
            except:
                pass
    return issues

def check_clinical_notes(clinical_notes):
    issues = []
    expected_mix_types = {"hin-eng", "tel-eng", "en-only", "hi-only", "te-only"}
    found_mix_types = {n.get("mix_type") for n in clinical_notes}

    missing = expected_mix_types - found_mix_types
    if missing:
        issues.append(f"Missing note types: {missing}")

    for note in clinical_notes:
        text = note.get("text", "")
        if text.startswith("ERROR"):
            issues.append(f"Failed note generation for mix_type: {note.get('mix_type')}")
        if len(text) < 20:
            issues.append(f"Note too short for mix_type: {note.get('mix_type')}")

    return issues

def check_dates(diagnoses, encounters):
    issues = []
    for d in diagnoses:
        onset = d.get("onset_date", "")
        if onset and str(onset) > "2026-12-31":
            issues.append(f"Future onset date: {onset}")
    return issues

# ── Main validation loop ──────────────────────────────────────
print("Starting validation...\n")

files = [f for f in os.listdir(ENRICHED_DIR) if f.endswith(".json")]

for filename in tqdm(files, desc="Validating"):
    filepath = os.path.join(ENRICHED_DIR, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        record = json.load(f)

    pid    = record.get("patient", {}).get("patient_id", filename)
    age    = record.get("patient", {}).get("age", 0)
    issues = []

    # Run all checks
    issues += check_pediatric_coherence(age, record.get("diagnoses", []))
    #issues += check_medication_coherence(record.get("diagnoses", []), record.get("medications", []))
    issues += check_vitals(record.get("vitals", {}))
    issues += check_clinical_notes(record.get("clinical_notes", []))
    issues += check_dates(record.get("diagnoses", []), record.get("encounters", []))

    total += 1

    if issues:
        failed += 1
        issues_log.append({"patient_id": pid, "age": age, "issues": issues})
    else:
        passed += 1
        # Copy to validated/
        out_path = os.path.join(VALIDATED_DIR, filename)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

# ── Summary ───────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"Validation Summary")
print(f"{'='*50}")
print(f"Total records  : {total}")
print(f"Passed         : {passed}")
print(f"Failed         : {failed}")
print(f"Pass rate      : {round(passed/total*100, 2)}%")

# Save issues log
issues_df = pd.DataFrame(issues_log)
if not issues_df.empty:
    issues_df.to_csv("data/validated/issues_log.csv", index=False)
    print(f"\nIssues log saved to data/validated/issues_log.csv")
    print("\nTop issues:")
    for entry in issues_log[:10]:
        print(f"  Patient {entry['patient_id'][:8]}... Age {entry['age']}: {entry['issues'][0]}")
print(len(issues_log))
print("\nDone!")