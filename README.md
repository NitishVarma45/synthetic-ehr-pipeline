# SynthEHR-India

Synthetic Multilingual EHR Dataset with Code-Mixed Clinical Notes for Indian Healthcare NLP Research.

## What is this?

SynthEHR-India is a pipeline that generates clinically realistic synthetic Electronic Health Records (EHRs) paired with multilingual clinical notes in five language styles — Hinglish, Tenglish, Pure Hindi, Pure Telugu, and English — reflecting how Indian doctors actually communicate.

## Dataset Stats

| Metric | Value |
|---|---|
| Total patients | 1091 |
| Total encounters | 59,205 |
| Total diagnoses | 38,332 |
| Total medications | 43,321 |
| Total lab results | 675,306 |
| Total clinical notes | 5,455 |
| Languages | hin-eng, tel-eng, en-only, hi-only, te-only |

## Pipeline

```
Synthea (base generation)
    ↓
enrich.py (LLM clinical note generation via NVIDIA NIM)
    ↓
validate.py (quality checks)
    ↓
export.py (Indian demographics + multi-format export)
    ↓
verify_pipeline.py (end-to-end integrity check)
```

## Quickstart

### Requirements
- Python 3.10+
- Java 17+

### Install dependencies

```bash
pip install -r requirements.txt
```

### Set up API key

Create a `.env` file in the project root:

```
NVIDIA_NIM_API_KEY=your_key_here
```

### Run the pipeline

```bash
# Phase 2 — Generate base patients
cd synthea
java -jar synthea-with-dependencies.jar -c ../config/synthea_config.properties -p 1000

# Phase 3 — Enrich with clinical notes
python pipeline/enrich.py

# Phase 4 — Validate
python pipeline/validate.py

# Phase 5 — Export
python pipeline/export.py

# Verify everything
python pipeline/verify_pipeline.py
```

## Output Formats

| Format | Location | Use |
|---|---|---|
| Schema JSON | data/final/schema_json/ | Per-patient nested records |
| CSV | data/final/csv/ | Analysis and querying |
| Parquet | data/final/parquet/ | ML training |

## Clinical Note Languages

| Style | Language | Script | CMI |
|---|---|---|---|
| hin-eng | Hindi + English | Romanized | ~0.30 |
| tel-eng | Telugu + English | Romanized | ~0.30 |
| en-only | English only | Roman | 0.0 |
| hi-only | Pure Hindi | Devanagari | 0.0 |
| te-only | Pure Telugu | Telugu script | 0.0 |

## Tech Stack

| Tool | Purpose |
|---|---|
| Synthea (MITRE) | Synthetic patient generation |
| NVIDIA NIM API | LLM clinical note generation |
| Python 3.13 | Pipeline scripting |
| pandas + pyarrow | Data processing and export |

## Project Structure

```
synthetic-ehr-pipeline/
├── config/                        schema.json, synthea_config.properties
├── synthea/                       Synthea JAR file
├── data/
│   ├── raw/                       Synthea output (CSV + FHIR JSON)
│   ├── enriched/                  LLM-enriched records
│   ├── validated/                 Quality-checked records
│   └── final/
│       ├── schema_json/           Schema-shaped JSON per patient
│       ├── csv/                   7 flat relational CSVs
│       └── parquet/               Parquet files for ML
├── pipeline/
│   ├── enrich.py
│   ├── validate.py
│   ├── export.py
│   └── verify_pipeline.py
├── notebooks/
│   └── exploration.ipynb
├── dataset_card.md
├── requirements.txt
└── README.md
```

## Use Cases

- Training multilingual clinical NLP models for Indian languages
- Benchmarking code-mixed text processing pipelines
- Developing medical chatbots and triage systems for Indian markets
- Teaching healthcare data engineering without privacy constraints
- Research into low-resource Telugu-English NLP

## Limitations

- Disease distribution based on US epidemiology (Synthea)
- tel-eng notes have higher variance due to lower Telugu representation in LLaMA 3.1
- CMI is approximated at 0.30 for mixed notes, not computed per-note

## License

This dataset is intended for research and development purposes only.
