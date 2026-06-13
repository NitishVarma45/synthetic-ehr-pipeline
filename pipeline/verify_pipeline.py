import os
import json
import pandas as pd
from tqdm import tqdm
from collections import Counter

RAW_DIR        = "data/raw/csv"
ENRICHED_DIR   = "data/enriched"
VALIDATED_DIR  = "data/validated"
FINAL_DIR      = "data/final"
SCHEMA_JSON    = "data/final/schema_json"
FINAL_CSV      = "data/final/csv"

INDIAN_CITIES  = {
    "Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Kolkata",
    "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Bhopal", "Patna",
    "Kochi", "Visakhapatnam", "Nagpur", "Indore", "Coimbatore", "Vadodara",
    "Surat", "Chandigarh", "Bhubaneswar", "Thiruvananthapuram", "Guwahati",
    "Ranchi", "Warangal", "Vijayawada", "Mysuru", "Tiruchirappalli",
    "Amritsar", "Dehradun"
}

EXPECTED_KEYS      = {"patient", "encounters", "diagnoses", "medications", "lab_results", "vitals", "clinical_notes"}
EXPECTED_MIX_TYPES = {"hin-eng", "tel-eng", "en-only", "hi-only", "te-only"}

passed = []
failed = []

def ok(msg):
    passed.append(msg)
    print(f"  ✓ {msg}")

def fail(msg):
    failed.append(msg)
    print(f"  ✗ {msg}")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print(" CHECK 1 — Pipeline Integrity")
print("="*55)

raw_ids       = set(pd.read_csv(f"{RAW_DIR}/patients.csv")["Id"].astype(str))
enriched_ids  = set(f.replace(".json","") for f in os.listdir(ENRICHED_DIR) if f.endswith(".json"))
validated_ids = set(f.replace(".json","") for f in os.listdir(VALIDATED_DIR) if f.endswith(".json"))
schema_ids    = set(f.replace(".json","") for f in os.listdir(SCHEMA_JSON) if f.endswith(".json"))

missing_enriched  = raw_ids - enriched_ids
missing_validated = enriched_ids - validated_ids
missing_final     = validated_ids - schema_ids

if not missing_enriched:
    ok(f"All {len(raw_ids)} raw patients exist in enriched/")
else:
    fail(f"{len(missing_enriched)} patients missing from enriched/")

if not missing_validated:
    ok(f"All {len(enriched_ids)} enriched patients exist in validated/")
else:
    fail(f"{len(missing_validated)} patients missing from validated/ (expected — failed validation)")

if not missing_final:
    ok(f"All {len(validated_ids)} validated patients exist in final/schema_json/")
else:
    fail(f"{len(missing_final)} patients missing from final/schema_json/")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print(" CHECK 2 — Schema Completeness")
print("="*55)

files = [f for f in os.listdir(SCHEMA_JSON) if f.endswith(".json")]
missing_keys_count    = 0
wrong_note_count      = 0
missing_note_fields   = 0

for filename in tqdm(files, desc="  Checking schema", ncols=70):
    with open(os.path.join(SCHEMA_JSON, filename), "r", encoding="utf-8") as f:
        record = json.load(f)

    missing = EXPECTED_KEYS - set(record.keys())
    if missing:
        missing_keys_count += 1

    notes = record.get("clinical_notes", [])
    if len(notes) != 5:
        wrong_note_count += 1

    for note in notes:
        required = {"encounter_id","text","language_primary","mix_type","script","code_mixing_index","note_type","generated_by"}
        if required - set(note.keys()):
            missing_note_fields += 1

if missing_keys_count == 0:
    ok("All records have all 7 required schema keys")
else:
    fail(f"{missing_keys_count} records missing schema keys")

if wrong_note_count == 0:
    ok("All records have exactly 5 clinical notes")
else:
    fail(f"{wrong_note_count} records don't have exactly 5 notes")

if missing_note_fields == 0:
    ok("All clinical note fields are present")
else:
    fail(f"{missing_note_fields} notes have missing fields")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print(" CHECK 3 — Data Quality")
print("="*55)

empty_notes   = 0
error_notes   = 0
mix_type_set  = Counter()

for filename in tqdm(files, desc="  Checking quality", ncols=70):
    with open(os.path.join(SCHEMA_JSON, filename), "r", encoding="utf-8") as f:
        record = json.load(f)

    for note in record.get("clinical_notes", []):
        text = note.get("text", "")
        mix_type_set[note.get("mix_type")] += 1
        if not text or len(text.strip()) < 20:
            empty_notes += 1
        if text.startswith("ERROR"):
            error_notes += 1

if empty_notes == 0:
    ok("No empty or too-short clinical notes")
else:
    fail(f"{empty_notes} empty or too-short clinical notes")

if error_notes == 0:
    ok("No ERROR strings in clinical notes")
else:
    fail(f"{error_notes} notes contain ERROR strings")

missing_mix = EXPECTED_MIX_TYPES - set(mix_type_set.keys())
if not missing_mix:
    ok(f"All 5 mix_types present across dataset")
else:
    fail(f"Missing mix_types: {missing_mix}")

print(f"\n  Mix type distribution:")
for mt, count in sorted(mix_type_set.items()):
    print(f"    {mt}: {count} notes")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print(" CHECK 4 — Indian Demographics")
print("="*55)

non_india   = 0
non_indian_city = 0

for filename in tqdm(files, desc="  Checking demographics", ncols=70):
    with open(os.path.join(SCHEMA_JSON, filename), "r", encoding="utf-8") as f:
        record = json.load(f)

    address = record.get("patient", {}).get("address", {})
    if address.get("country") != "India":
        non_india += 1
    if address.get("city") not in INDIAN_CITIES:
        non_indian_city += 1

if non_india == 0:
    ok("All records have country = India")
else:
    fail(f"{non_india} records have non-India country")

if non_indian_city == 0:
    ok("All records have valid Indian cities")
else:
    fail(f"{non_indian_city} records have non-Indian cities")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print(" CHECK 5 — Statistics")
print("="*55)

patients_csv = pd.read_csv(f"{FINAL_CSV}/patients.csv")
notes_csv    = pd.read_csv(f"{FINAL_CSV}/clinical_notes.csv")

# Gender distribution
gender_counts = patients_csv["gender"].value_counts()
print(f"\n  Gender distribution:")
for g, c in gender_counts.items():
    print(f"    {g}: {c} ({round(c/len(patients_csv)*100, 1)}%)")
ok("Gender distribution printed")

# Age distribution
print(f"\n  Age distribution:")
bins = [0, 18, 35, 50, 65, 80, 150]
labels = ["0-18", "19-35", "36-50", "51-65", "66-80", "80+"]
patients_csv["age_group"] = pd.cut(patients_csv["age"], bins=bins, labels=labels)
age_dist = patients_csv["age_group"].value_counts().sort_index()
for group, count in age_dist.items():
    print(f"    {group}: {count} ({round(count/len(patients_csv)*100, 1)}%)")
ok("Age distribution printed")

# CMI distribution for mixed notes
mixed = notes_csv[notes_csv["mix_type"].isin(["hin-eng", "tel-eng"])]
avg_cmi = mixed["code_mixing_index"].mean()
print(f"\n  Average CMI for mixed notes: {round(avg_cmi, 3)}")
if 0.20 <= avg_cmi <= 0.50:
    ok(f"CMI in realistic range (0.20–0.50): {round(avg_cmi, 3)}")
else:
    fail(f"CMI out of expected range: {round(avg_cmi, 3)}")

# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print(" FINAL REPORT")
print("="*55)
print(f"  Total checks passed : {len(passed)}")
print(f"  Total checks failed : {len(failed)}")
if failed:
    print(f"\n  Failed checks:")
    for f in failed:
        print(f"    ✗ {f}")
else:
    print("\n  All checks passed! Dataset is solid.")
print("="*55 + "\n")