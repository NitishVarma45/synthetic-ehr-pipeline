import os
import json
import random
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

VALIDATED_DIR = "data/validated"
FINAL_DIR     = "data/final"

os.makedirs(FINAL_DIR, exist_ok=True)

# ── Indian cities and states ──────────────────────────────────
INDIAN_LOCATIONS = [
    ("Mumbai", "Maharashtra"), ("Delhi", "Delhi"), ("Bangalore", "Karnataka"),
    ("Hyderabad", "Telangana"), ("Chennai", "Tamil Nadu"), ("Kolkata", "West Bengal"),
    ("Pune", "Maharashtra"), ("Ahmedabad", "Gujarat"), ("Jaipur", "Rajasthan"),
    ("Lucknow", "Uttar Pradesh"), ("Bhopal", "Madhya Pradesh"), ("Patna", "Bihar"),
    ("Kochi", "Kerala"), ("Visakhapatnam", "Andhra Pradesh"), ("Nagpur", "Maharashtra"),
    ("Indore", "Madhya Pradesh"), ("Coimbatore", "Tamil Nadu"), ("Vadodara", "Gujarat"),
    ("Surat", "Gujarat"), ("Chandigarh", "Punjab"), ("Bhubaneswar", "Odisha"),
    ("Thiruvananthapuram", "Kerala"), ("Guwahati", "Assam"), ("Ranchi", "Jharkhand"),
    ("Warangal", "Telangana"), ("Vijayawada", "Andhra Pradesh"), ("Mysuru", "Karnataka"),
    ("Tiruchirappalli", "Tamil Nadu"), ("Amritsar", "Punjab"), ("Dehradun", "Uttarakhand")
]

# ── Indian names (to replace US names) ───────────────────────
INDIAN_FIRST_NAMES_M = [
    "Arjun", "Rahul", "Vikram", "Suresh", "Rajesh", "Amit", "Rohit", "Nikhil",
    "Karthik", "Sanjay", "Manoj", "Deepak", "Anil", "Pradeep", "Venkat",
    "Ramesh", "Sunil", "Ajay", "Vijay", "Ravi"
]
INDIAN_FIRST_NAMES_F = [
    "Priya", "Anjali", "Pooja", "Sunita", "Kavya", "Divya", "Sneha", "Meera",
    "Lakshmi", "Radha", "Ananya", "Nisha", "Sana", "Rekha", "Usha",
    "Padma", "Swathi", "Deepa", "Asha", "Geetha"
]
INDIAN_LAST_NAMES = [
    "Sharma", "Patel", "Reddy", "Nair", "Iyer", "Verma", "Gupta", "Singh",
    "Kumar", "Joshi", "Rao", "Mehta", "Shah", "Pillai", "Mishra",
    "Desai", "Chowdhury", "Naidu", "Bhat", "Hegde"
]

def indian_name(gender):
    last = random.choice(INDIAN_LAST_NAMES)
    if str(gender).upper() == "M":
        return f"{random.choice(INDIAN_FIRST_NAMES_M)} {last}"
    else:
        return f"{random.choice(INDIAN_FIRST_NAMES_F)} {last}"

# ── Load validated records ────────────────────────────────────
print("Loading validated records...")
files = [f for f in os.listdir(VALIDATED_DIR) if f.endswith(".json")]

# ── Flat tables ───────────────────────────────────────────────
patients_rows        = []
encounters_rows      = []
diagnoses_rows       = []
medications_rows     = []
lab_results_rows     = []
vitals_rows          = []
clinical_notes_rows  = []

print("Exporting records...\n")

for filename in tqdm(files, desc="Exporting"):
    filepath = os.path.join(VALIDATED_DIR, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        record = json.load(f)

    pid = record["patient"]["patient_id"]

    # Replace US location with Indian
    city, state = random.choice(INDIAN_LOCATIONS)
    name        = indian_name(record["patient"].get("gender", "F"))

    # ── Patient row ───────────────────────────────────────────
    p = record["patient"]
    patients_rows.append({
        "patient_id":     pid,
        "name":           name,
        "gender":         p.get("gender", ""),
        "date_of_birth":  p.get("date_of_birth", ""),
        "age":            p.get("age", 0),
        "race":           p.get("race", ""),
        "ethnicity":      p.get("ethnicity", ""),
        "marital_status": p.get("marital_status", ""),
        "language":       p.get("language", ""),
        "city":           city,
        "state":          state,
        "country":        "India",
        "zip":            p.get("address", {}).get("zip", "")
    })

    # ── Encounters rows ───────────────────────────────────────
    for enc in record.get("encounters", []):
        encounters_rows.append({
            "encounter_id":       enc.get("encounter_id", ""),
            "patient_id":         pid,
            "date":               enc.get("date", ""),
            "type":               enc.get("type", ""),
            "reason_code":        enc.get("reason_code", ""),
            "reason_description": enc.get("reason_description", ""),
            "duration_minutes":   enc.get("duration_minutes", 0)
        })

    # ── Diagnoses rows ────────────────────────────────────────
    for d in record.get("diagnoses", []):
        diagnoses_rows.append({
            "patient_id":  pid,
            "icd10_code":  d.get("icd10_code", ""),
            "description": d.get("description", ""),
            "onset_date":  d.get("onset_date", ""),
            "status":      d.get("status", "")
        })

    # ── Medications rows ──────────────────────────────────────
    for m in record.get("medications", []):
        medications_rows.append({
            "patient_id":  pid,
            "rxnorm_code": m.get("rxnorm_code", ""),
            "name":        m.get("name", ""),
            "dosage":      m.get("dosage", ""),
            "frequency":   m.get("frequency", ""),
            "start_date":  m.get("start_date", ""),
            "end_date":    m.get("end_date", "")
        })

    # ── Lab results rows ──────────────────────────────────────
    for l in record.get("lab_results", []):
        lab_results_rows.append({
            "patient_id":      pid,
            "loinc_code":      l.get("loinc_code", ""),
            "test_name":       l.get("test_name", ""),
            "value":           l.get("value", ""),
            "unit":            l.get("unit", ""),
            "reference_range": l.get("reference_range", ""),
            "flag":            l.get("flag", ""),
            "date":            l.get("date", "")
        })

    # ── Vitals row ────────────────────────────────────────────
    v = record.get("vitals", {})
    vitals_rows.append({
        "patient_id":               pid,
        "height_cm":                v.get("height_cm", ""),
        "weight_kg":                v.get("weight_kg", ""),
        "bmi":                      v.get("bmi", ""),
        "blood_pressure_systolic":  v.get("blood_pressure_systolic", ""),
        "blood_pressure_diastolic": v.get("blood_pressure_diastolic", ""),
        "heart_rate":               v.get("heart_rate", ""),
        "temperature_c":            v.get("temperature_c", ""),
        "spo2_percent":             v.get("spo2_percent", "")
    })

    # ── Clinical notes rows ───────────────────────────────────
    for note in record.get("clinical_notes", []):
        clinical_notes_rows.append({
            "patient_id":         pid,
            "encounter_id":       note.get("encounter_id", ""),
            "text":               note.get("text", ""),
            "language_primary":   note.get("language_primary", ""),
            "language_secondary": note.get("language_secondary", ""),
            "mix_type":           note.get("mix_type", ""),
            "script":             note.get("script", ""),
            "code_mixing_index":  note.get("code_mixing_index", 0.0),
            "note_type":          note.get("note_type", ""),
            "generated_by":       note.get("generated_by", "")
        })

# ── Convert to DataFrames ─────────────────────────────────────
print("\nBuilding DataFrames...")
dfs = {
    "patients":       pd.DataFrame(patients_rows),
    "encounters":     pd.DataFrame(encounters_rows),
    "diagnoses":      pd.DataFrame(diagnoses_rows),
    "medications":    pd.DataFrame(medications_rows),
    "lab_results":    pd.DataFrame(lab_results_rows),
    "vitals":         pd.DataFrame(vitals_rows),
    "clinical_notes": pd.DataFrame(clinical_notes_rows)
}

# ── Save as CSV ───────────────────────────────────────────────
print("Saving CSVs...")
csv_dir = os.path.join(FINAL_DIR, "csv")
os.makedirs(csv_dir, exist_ok=True)
for name, df in dfs.items():
    df.to_csv(os.path.join(csv_dir, f"{name}.csv"), index=False)
    print(f"  {name}.csv — {len(df)} rows")

# ── Save as Parquet ───────────────────────────────────────────
print("\nSaving Parquet files...")
parquet_dir = os.path.join(FINAL_DIR, "parquet")
os.makedirs(parquet_dir, exist_ok=True)
for name, df in dfs.items():
    df.to_parquet(os.path.join(parquet_dir, f"{name}.parquet"), index=False)
    print(f"  {name}.parquet — {len(df)} rows")
# ── Save schema-shaped JSON ───────────────────────────────────
print("\nSaving schema-shaped JSON records...")
schema_dir = os.path.join(FINAL_DIR, "schema_json")
os.makedirs(schema_dir, exist_ok=True)

for filename in tqdm(files, desc="Schema JSON"):
    filepath = os.path.join(VALIDATED_DIR, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        record = json.load(f)

    # Apply Indian location + name
    city, state = random.choice(INDIAN_LOCATIONS)
    record["patient"]["address"]["city"]    = city
    record["patient"]["address"]["state"]   = state
    record["patient"]["address"]["country"] = "India"
    record["patient"]["name"] = indian_name(record["patient"].get("gender", "F"))

    out_path = os.path.join(schema_dir, filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

print(f"  Schema JSON — {len(files)} records")
print(f"\nExport complete! Files saved to {FINAL_DIR}/")