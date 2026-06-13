import os
import json
import pandas as pd
import requests
import time
from datetime import date
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_NIM_API_KEY")
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "meta/llama-3.1-8b-instruct"
RAW_DIR = "data/raw/csv"
OUT_DIR = "data/enriched"
TEST_MODE = False
TEST_COUNT = 10

os.makedirs(OUT_DIR, exist_ok=True)

# ── Load CSVs ────────────────────────────────────────────────
print("Loading Synthea CSVs...")
patients     = pd.read_csv(f"{RAW_DIR}/patients.csv")
encounters   = pd.read_csv(f"{RAW_DIR}/encounters.csv")
conditions   = pd.read_csv(f"{RAW_DIR}/conditions.csv")
medications  = pd.read_csv(f"{RAW_DIR}/medications.csv")
observations = pd.read_csv(f"{RAW_DIR}/observations.csv")

# Calculate age from BIRTHDATE
patients["AGE"] = patients["BIRTHDATE"].apply(
    lambda b: (date.today() - pd.to_datetime(b).date()).days // 365 if pd.notna(b) else 0
)

if TEST_MODE:
    patients = patients.head(TEST_COUNT)
    print(f"TEST MODE: running on {TEST_COUNT} patients only")

# ── Pick most significant encounter per patient ───────────────
def pick_best_encounter(pat_encounters):
    if pat_encounters.empty:
        return None
    priority = {"inpatient": 0, "emergency": 1, "urgentcare": 2, "outpatient": 3, "ambulatory": 4, "wellness": 5}
    pat_encounters = pat_encounters.copy()
    pat_encounters["priority"] = pat_encounters["ENCOUNTERCLASS"].str.lower().map(priority).fillna(99)
    pat_encounters = pat_encounters.sort_values(["priority", "START"], ascending=[True, False])
    return pat_encounters.iloc[0]

# ── NIM API call ─────────────────────────────────────────────
def call_nim(prompt: str) -> str:
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 500,
        "temperature": 0.7
    }
    try:
        r = requests.post(NVIDIA_API_URL, headers=headers, json=payload, timeout=30)
        r.raise_for_status()
        time.sleep(1)
        return r.json()["choices"][0]["message"]["content"].strip()
    except requests.exceptions.HTTPError as e:
        if r.status_code == 429:
            print("\nRate limited, waiting 10 seconds...")
            time.sleep(10)
            return call_nim(prompt)
        return f"ERROR: {e}"
    except Exception as e:
        return f"ERROR: {e}"

# ── Prompt builder ───────────────────────────────────────────
def build_prompts(patient_row, encounter_row, diag_text, med_text, obs_text):
    context = f"""
Patient: {int(patient_row['AGE'])} year old {patient_row['GENDER']},
Encounter type: {encounter_row['ENCOUNTERCLASS']},
Reason: {encounter_row['REASONDESCRIPTION'] if pd.notna(encounter_row['REASONDESCRIPTION']) else 'General visit'},
Diagnoses: {diag_text},
Medications: {med_text},
Key observations: {obs_text}
""".strip()

    prompts = {
        "hin-eng": f"""You are a doctor in India writing a clinical note in Hinglish (Hindi + English mixed, Romanized script).
Write a realistic 3-4 sentence clinical note for this patient. Mix Hindi and English naturally, like Indian doctors actually write.
Medical terms should stay in English. Connecting words and descriptions in Hindi (Romanized).
Patient context: {context}
Write only the clinical note, nothing else.""",

        "tel-eng": f"""You are a doctor in Hyderabad, India writing a short clinical note.
Write EXACTLY 3 sentences in Tenglish - Telugu and English mixed, written in Roman script only (no Telugu characters).
Rules:
- Use Roman script only. No Telugu script characters.
- Medical terms in English. Connecting words in Romanized Telugu.
- No headers, no patient ID, no clinic name. Just the note.
- Example: "Patient ki fever 3 rojulu nundi undi. Blood tests lo WBC count high ga undi, infection confirm ayindi. Antibiotics start chesamu, rendu weeks lo follow-up randi."
Patient context: {context}
Write only the 3 sentence clinical note:""",

        "en-only": f"""You are a doctor writing a clinical note in formal English.
Write a realistic 3-4 sentence clinical note for this patient.
Patient context: {context}
Write only the clinical note, nothing else.""",

        "hi-only": f"""You are a doctor in India writing a clinical note in pure Hindi using Devanagari script.
Write a realistic 3-4 sentence clinical note for this patient entirely in Hindi.
Patient context: {context}
Write only the clinical note, nothing else.""",

        "te-only": f"""You are a doctor in India writing a clinical note in pure Telugu using Telugu script.
Write a realistic 3-4 sentence clinical note for this patient entirely in Telugu.
Patient context: {context}
Write only the clinical note, nothing else."""
    }
    return prompts

# ── Note type from encounter class ───────────────────────────
def get_note_type(encounter_class: str) -> str:
    mapping = {
        "inpatient":   "admission",
        "emergency":   "admission",
        "outpatient":  "consultation",
        "ambulatory":  "consultation",
        "wellness":    "progress",
        "urgentcare":  "consultation"
    }
    return mapping.get(str(encounter_class).lower(), "consultation")

# ── Main pipeline ─────────────────────────────────────────────
print("Starting enrichment pipeline...\n")

for _, pat in tqdm(patients.iterrows(), total=len(patients), desc="Patients"):
    pid = pat["Id"]

    # Skip already processed patients
    out_path = os.path.join(OUT_DIR, f"{pid}.json")
    if os.path.exists(out_path):
        continue

    # Filter related records
    pat_encounters   = encounters[encounters["PATIENT"] == pid]
    pat_conditions   = conditions[conditions["PATIENT"] == pid]
    pat_medications  = medications[medications["PATIENT"] == pid]
    pat_observations = observations[observations["PATIENT"] == pid]

    # Build patient block
    patient_block = {
        "patient_id":     pid,
        "gender":         pat.get("GENDER", ""),
        "date_of_birth":  pat.get("BIRTHDATE", ""),
        "age":            int(pat.get("AGE", 0)),
        "race":           pat.get("RACE", ""),
        "ethnicity":      pat.get("ETHNICITY", ""),
        "marital_status": pat.get("MARITAL", ""),
        "language":       pat.get("LANGUAGE", ""),
        "address": {
            "city":    pat.get("CITY", ""),
            "state":   pat.get("STATE", ""),
            "country": "India",
            "zip":     pat.get("ZIP", "")
        }
    }

    # Build diagnoses block
    diagnoses_block = []
    for _, row in pat_conditions.iterrows():
        diagnoses_block.append({
            "icd10_code":  row.get("CODE", ""),
            "description": row.get("DESCRIPTION", ""),
            "onset_date":  row.get("START", ""),
            "status":      "resolved" if pd.notna(row.get("STOP")) else "active"
        })

    # Build medications block
    medications_block = []
    for _, row in pat_medications.iterrows():
        medications_block.append({
            "rxnorm_code": row.get("CODE", ""),
            "name":        row.get("DESCRIPTION", ""),
            "dosage":      str(row.get("DISPENSES", "")),
            "frequency":   "",
            "start_date":  row.get("START", ""),
            "end_date":    row.get("STOP", None)
        })

    # Build lab results + vitals
    lab_results_block = []
    vitals_block = {}
    vital_map = {
        "Body Height":              "height_cm",
        "Body Weight":              "weight_kg",
        "Body Mass Index":          "bmi",
        "Systolic Blood Pressure":  "blood_pressure_systolic",
        "Diastolic Blood Pressure": "blood_pressure_diastolic",
        "Heart rate":               "heart_rate",
        "Body temperature":         "temperature_c",
        "Oxygen saturation":        "spo2_percent"
    }
    for _, row in pat_observations.iterrows():
        desc = row.get("DESCRIPTION", "")
        if desc in vital_map:
            vitals_block[vital_map[desc]] = row.get("VALUE", "")
        else:
            lab_results_block.append({
                "loinc_code":      row.get("CODE", ""),
                "test_name":       desc,
                "value":           row.get("VALUE", ""),
                "unit":            row.get("UNITS", ""),
                "reference_range": "",
                "flag":            "normal",
                "date":            str(row.get("DATE", ""))[:10]
            })

    # Build all encounters block
    encounters_block = []
    for _, enc in pat_encounters.iterrows():
        duration = 30
        if pd.notna(enc.get("START")) and pd.notna(enc.get("STOP")):
            try:
                start = pd.to_datetime(enc["START"])
                stop  = pd.to_datetime(enc["STOP"])
                duration = max(10, int((stop - start).total_seconds() / 60))
            except:
                duration = 30
        encounters_block.append({
            "encounter_id":       enc["Id"],
            "date":               str(enc.get("START", ""))[:10],
            "type":               enc.get("ENCOUNTERCLASS", ""),
            "reason_code":        enc.get("REASONCODE", ""),
            "reason_description": enc.get("REASONDESCRIPTION", ""),
            "duration_minutes":   duration
        })

    # Pick best encounter for clinical note generation
    best_enc = pick_best_encounter(pat_encounters)
    clinical_notes_block = []

    if best_enc is not None:
        eid = best_enc["Id"]

        enc_conditions  = pat_conditions[pat_conditions["ENCOUNTER"] == eid] if "ENCOUNTER" in pat_conditions.columns else pd.DataFrame()
        enc_medications = pat_medications[pat_medications["ENCOUNTER"] == eid] if "ENCOUNTER" in pat_medications.columns else pd.DataFrame()
        enc_obs         = pat_observations[pat_observations["ENCOUNTER"] == eid] if "ENCOUNTER" in pat_observations.columns else pd.DataFrame()

        diag_text = ", ".join(enc_conditions["DESCRIPTION"].dropna().tolist()) if not enc_conditions.empty else (
                    ", ".join(pat_conditions["DESCRIPTION"].dropna().head(3).tolist()) if not pat_conditions.empty else "None")
        med_text  = ", ".join(enc_medications["DESCRIPTION"].dropna().tolist()) if not enc_medications.empty else (
                    ", ".join(pat_medications["DESCRIPTION"].dropna().head(3).tolist()) if not pat_medications.empty else "None")
        obs_text  = ", ".join([f"{r['DESCRIPTION']}={r['VALUE']}{r.get('UNITS','')}" for _, r in enc_obs.head(5).iterrows()]) if not enc_obs.empty else "None"

        note_type = get_note_type(best_enc.get("ENCOUNTERCLASS", ""))
        prompts   = build_prompts(pat, best_enc, diag_text, med_text, obs_text)

        note_configs = [
            ("hin-eng", "hi", "en",  "roman",      True),
            ("tel-eng", "te", "en",  "roman",      True),
            ("en-only", "en", "en",  "roman",      False),
            ("hi-only", "hi", None,  "devanagari", False),
            ("te-only", "te", None,  "telugu",     False),
        ]

        for mix_type, lang_primary, lang_secondary, script, is_mixed in note_configs:
            text = call_nim(prompts[mix_type])
            cmi  = 0.30 if is_mixed else 0.0

            clinical_notes_block.append({
                "encounter_id":       eid,
                "text":               text,
                "language_primary":   lang_primary,
                "language_secondary": lang_secondary,
                "mix_type":           mix_type,
                "script":             script,
                "code_mixing_index":  cmi,
                "note_type":          note_type,
                "generated_by":       "llm-nim"
            })

    # Assemble full patient record
    record = {
        "patient":        patient_block,
        "encounters":     encounters_block,
        "diagnoses":      diagnoses_block,
        "medications":    medications_block,
        "lab_results":    lab_results_block,
        "vitals":         vitals_block,
        "clinical_notes": clinical_notes_block
    }

    # Save to enriched/
    out_path = os.path.join(OUT_DIR, f"{pid}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

print(f"\nDone! Enriched records saved to {OUT_DIR}/")