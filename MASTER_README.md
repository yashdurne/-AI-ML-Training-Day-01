# 20-Day AI/ML Engineering Training Portfolio

A structured, hands-on **20-Day AI/ML Internship Training Program** progressing from Python engineering fundamentals and tabular Machine Learning to Computer Vision, Object Detection, FastAPI deployment, testing, Responsible AI, and a Capstone Project.

## Repository Structure

```text
AI-ML-Engineering-Training/
│
├── Day_01/                         # CSV Row Counter CLI (Python, pathlib, unittest)
│   ├── data/
│   ├── src/
│   ├── tests/
│   ├── README.md
│   └── requirements.txt
│
├── Day_02/                         # NumPy, Pandas & Data Quality Report Generator
│   ├── data/
│   ├── output/
│   ├── src/
│   ├── tests/
│   ├── README.md
│   ├── notes.md
│   └── requirements.txt
│
├── Day_03/                         # Exploratory Data Analysis (EDA) & Matplotlib
│   ├── data/
│   ├── output/
│   ├── src/
│   ├── tests/
│   ├── README.md
│   ├── notes.md
│   └── requirements.txt
│
├── Day_04/                         # Statistics, Data Splits & Data Leakage Audit
│   ├── output/
│   ├── src/
│   ├── tests/
│   ├── README.md
│   ├── notes.md
│   └── requirements.txt
│
├── .gitignore                      # Shared root-level ignore rules
└── MASTER_README.md                # Training overview, progress & roadmap
```

*(GitHub repository: `https://github.com/yashdurne/-AI-ML-Training.git`)*

## Day-Wise Progress

| Day | Topic | Project / Deliverable | Documentation | Status |
| :---: | :--- | :--- | :--- | :---: |
| 01 | Python Project Setup & Git | CSV Row Counter CLI | [Day_01/README.md](Day_01/README.md) | Completed |
| 02 | NumPy & Pandas Foundations | Data Quality Report Generator + 5 Exercises | [Day_02/README.md](Day_02/README.md) · [Notes](Day_02/notes.md) | Completed (Pushed) |
| 03 | Exploratory Data Analysis (EDA) | 5 Matplotlib charts, report & 5 insights | [Day_03/README.md](Day_03/README.md) · [Notes](Day_03/notes.md) · [Report](Day_03/output/eda_report.md) | Completed (Pushed) |
| 04 | Statistics, Data Splits & Leakage | Dataset audit, stratified splits & leakage check | [Day_04/README.md](Day_04/README.md) · [Notes](Day_04/notes.md) · [Audit](Day_04/output/dataset_audit.md) | In Progress (Awaiting Review) |
| 05–20 | Baseline ML → CV/YOLO → FastAPI → Capstone | See roadmap below | — | Pending |

## Technologies & Skills

- **Core Engineering:** Python 3.11+, virtual environments (`venv`), `pathlib`, type hints, exception handling, `argparse`, Git & GitHub
- **Data & Statistics:** NumPy, Pandas, Matplotlib, EDA, descriptive stats, probability, leakage auditing, Markdown/JSON reporting
- **ML & Testing:** Scikit-learn (`train_test_split`), `unittest` (Day 01), `pytest` (Day 02+)
- **Upcoming Stack (Days 05–20):** Scikit-learn Pipelines & Models, OpenCV, Ultralytics YOLO, FastAPI, Model Evaluation & Responsible AI

## Quick Start (From Repository Root)

### Run Day 01 — CSV Row Counter CLI

```powershell
cd Day_01
python -m src.main
python -m unittest discover -s tests -v
```

### Run Day 02 — NumPy, Pandas & Data Quality Report Generator

```powershell
cd Day_02
python -m src.numpy_pandas_basics
python -m src.exercises
python -m src.data_quality_report data/employees_raw.csv --key-column emp_id
python -m pytest -v
```

### Run Day 03 — Exploratory Data Analysis (EDA)

```powershell
cd Day_03
python -m src.eda_analysis
python -m pytest -v
```

### Run Day 04 — Statistics, Data Splits & Data Leakage Audit

```powershell
cd Day_04
python -m src.stats_and_splits
python -m src.leakage_audit
python -m pytest -v
```

*(Return to the repository root with `cd ..` before switching to another day folder.)*

## Days 05–20 Roadmap

| Day | Focus Area | Planned Deliverable |
| :---: | :--- | :--- |
| 05 | First Baseline ML Model | `DummyClassifier` baseline & evaluation |
| 06 | Preprocessing & Feature Engineering | `ColumnTransformer` + Scikit-learn `Pipeline` |
| 07 | Classification Models | Logistic Regression, Decision Tree, Random Forest & CV |
| 08 | Metrics & Imbalanced Data | Precision/Recall/F1, ROC-AUC, PR-AUC, thresholding |
| 09 | Error Analysis & Explainability | FP/FN analysis, feature & permutation importance |
| 10 | Tabular ML Mini-Project | End-to-end reproducible tabular ML project |
| 11 | Computer Vision Foundations | Image inspection & annotation verification |
| 12 | YOLO Inference | Pretrained inference CLI with annotated outputs |
| 13 | Dataset Quality & Annotation QA | Automated YOLO dataset validator |
| 14 | YOLO Fine-Tuning | Controlled transfer-learning experiment |
| 15 | Detection Evaluation & Thresholding | mAP, PR, confusion matrix & error analysis |
| 16 | Serve Inference with FastAPI | REST endpoint returning JSON detections |
| 17 | Testing & Performance | `pytest` API tests & latency benchmark report |
| 18 | Capstone Integration | End-to-end image-to-API workflow |
| 19 | Robustness, Ethics & Documentation | Model Card & Responsible AI docs |
| 20 | Final Demo & Technical Review | Complete portfolio & capstone demo bundle |

## Capstone Project (Planned)

- **Working Title:** Smart Hygiene Monitoring and Risk Detection System
- **Scope:** Object detection, dataset QA, YOLO inference, evaluation, FastAPI serving, JSON predictions, error analysis, and Responsible AI documentation.
- **Integrity Policy:** All metrics, datasets, and test results documented in this repository reflect real executed runs only.
