# Student Dropout Predictive Pipeline 🎓

### End-to-End Data Engineering & Explainable AI Case Study

Transitioning university administration from reactive damage-control to **proactive intervention** using an intellectually honest, milestone-based machine learning pipeline.

---

## 📖 Table of Contents

1. [Business Context & Objective](#-business-context--objective)
2. [Key Results](#-key-results)
3. [Tech Stack](#-tech-stack)
4. [Project Structure](#-project-structure)
5. [Installation & Usage](#-installation--usage)
6. [Pipeline Architecture](#-pipeline-architecture)
7. [Methodological Rigor (The "Why")](#-methodological-rigor-the-why)
8. [Data Engineering Deep Dive](#-data-engineering-deep-dive)
9. [Machine Learning Optimization](#-machine-learning-optimization)
10. [Explainable AI (XAI)](#-explainable-ai-xai)
11. [Key Learnings & Best Practices](#-key-learnings--best-practices)
12. [Future Enhancements](#-future-enhancements)

---

## 🎯 Business Context & Objective

Student attrition results in lost university revenue and derailed academic careers. Historically, interventions occur **after** a student has already failed multiple classes or defaulted on tuition — when it's often too late.

**The Objective:** Engineer an **Early Warning System** optimized for high Recall (catching at-risk students). This pipeline processes student demographic, financial, and academic data to predict dropout risk. 

**The Constraint:** The system uses **only Semester 1 data**, buying academic counselors a **six-month lead time** to intervene before Semester 2 begins. This temporal constraint ensures predictions are actionable, not just accurate.

---

## 📊 Key Results

| Metric | Value | Explanation |
|--------|-------|-------------|
| **Dropout Recall** | **0.87** | Catches 87% of at-risk students using only Semester 1 data |
| **Data Used** | Semester 1 only | 6-month intervention window preserved |
| **Data Leakage** | **Eliminated** | All Semester 2 features purged to prevent lookahead bias |
| **Class Distribution** | 60/40 split | Naturally balanced — no synthetic oversampling needed |
| **Champion Model** | XGBoost | Outperformed Random Forest baseline by +2% Recall |

**Business Impact:** Academic counselors can now identify and intervene with high-risk students **during** Semester 1, not after they've already dropped out.

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| **Data Engineering** | Python, Pandas, SQLite |
| **Machine Learning** | Scikit-Learn (Random Forest), XGBoost |
| **Interpretability** | SHAP (SHapley Additive exPlanations) |
| **Visualization** | Matplotlib, Seaborn |
| **Architecture** | Modular pipeline (ETL → Features → Modeling) |

---

## 📁 Project Structure

```
Student_Dropout_Pipeline/
│
├── data/
│   └── raw/
│       └── data.csv                      # Raw source (UCI ML Repository)
│
├── outputs/                              # Auto-generated artifacts
│   ├── dropout_prediction.db             # Normalized SQLite database
│   └── master_modeling_table.csv         # Merged feature table
│
├── pipeline/
│   ├── __init__.py
│   ├── etl.py                            # Stage 1: Extract, Transform, Load
│   ├── features.py                       # Stage 2: Feature Engineering
│   └── modeling.py                       # Stage 3: ML Training & SHAP
│
├── main.py                               # Master orchestrator (run all stages)
├── README.md
└── requirements.txt                      # (create this for dependencies)
```

---

## 🚀 Installation & Usage

### Prerequisites
- Python 3.8 or higher
- pip package manager

### 2. Install Dependencies

```bash
pip install pandas scikit-learn xgboost shap matplotlib seaborn
```

Or use `requirements.txt`:

Then install:
```bash
pip install -r requirements.txt
```

### 3. Run the Full Pipeline

Execute all three stages sequentially with a single command:

```bash
python main.py
```

This will:
1. **ETL Stage** → Extract raw data → Normalize to 3NF → Load to SQLite (`outputs/dropout_prediction.db`)
2. **Feature Engineering Stage** → Join tables → Pivot academic records → Compute deltas (`outputs/master_modeling_table.csv`)
3. **Modeling Stage** → Train baseline RF → Remove leakage → Train XGBoost → Generate SHAP plots

### 4. Run Individual Stages (for debugging)

```bash
# Run only ETL
python pipeline/etl.py

# Run only Feature Engineering (requires ETL output)
python pipeline/features.py

# Run only Modeling (requires Feature Engineering output)
python pipeline/modeling.py
```

---

## 🏗 Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         main.py (Orchestrator)                  │
└─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
        ┌─────────────────────────────────────────────┐
        │  Stage 1: ETL (pipeline/etl.py)             │
        │  ────────────────────────────────           │
        │  Input:  data/raw/data.csv                  │
        │  Output: outputs/dropout_prediction.db      │
        │                                             │
        │  • Extract raw CSV                          │
        │  • Transform: Clean, normalize to 3NF       │
        │  • Load to SQLite (3 tables)                │
        │    - students (dimension)                   │
        │    - financial_records (fact)               │
        │    - academic_records (fact, stacked)       │
        └─────────────────────────────────────────────┘
                                  │
                                  ▼
        ┌─────────────────────────────────────────────┐
        │  Stage 2: Feature Eng (pipeline/features.py)│
        │  ────────────────────────────────────────── │
        │  Input:  outputs/dropout_prediction.db      │
        │  Output: outputs/master_modeling_table.csv  │
        │                                             │
        │  • Query and join normalized tables         │
        │  • Pivot academic_records (long → wide)     │
        │  • Engineer deltas:                         │
        │    - grade_delta (sem2 - sem1)              │
        │    - approved_units_delta                   │
        └─────────────────────────────────────────────┘
                                  │
                                  ▼
        ┌─────────────────────────────────────────────┐
        │  Stage 3: Modeling (pipeline/modeling.py)   │
        │  ────────────────────────────────────────── │
        │  Input:  outputs/master_modeling_table.csv  │
        │  Output: Classification reports, SHAP plots │
        │                                             │
        │  • Filter out "Enrolled" (incomplete data)  │
        │  • Baseline: Random Forest (93% recall)     │
        │  • Detect data leakage (sem_2 features)     │
        │  • Purge leaking features                   │
        │  • Honest RF: 85% recall                    │
        │  • XGBoost: 87% recall (Champion)           │
        │  • SHAP: Global + Local interpretability    │
        └─────────────────────────────────────────────┘
```

---

## 🧠 Methodological Rigor (The "Why")

To ensure algorithmic integrity and prevent confirmation bias, strict intellectual honesty checks were applied prior to model training.

### 1. Target Variable Purity

**The Problem:** The raw dataset included three outcomes: `Graduate`, `Dropout`, and `"Enrolled"`. Training on "Enrolled" students introduces severe noise via **right-censored data** (an incomplete event — we don't yet know if they'll graduate or drop out).

| Approach | Issue |
|----------|-------|
| Include "Enrolled" | Model learns patterns from incomplete observations |
| Exclude "Enrolled" | Clean binary classification with completed outcomes |

**Action:** `"Enrolled"` records were purged from the training set, framing the problem as a strict **Binary Classification**.

**Result:** A mathematically healthy **~60/40** (Graduate/Dropout) split, proving complex synthetic oversampling (e.g., SMOTE) was unnecessary. The model learns from pure, completed student journeys.

---

### 2. Purging Data Leakage

**The Discovery:** An initial Random Forest baseline achieved an anomalous **93% accuracy** — a red flag, not a success.

**Root Cause Analysis:** A feature importance check revealed severe **Data Leakage**. The feature `approved_sem_2` was dominating the model because dropouts naturally had **zero approved units in Semester 2** (they weren't enrolled to earn any). The model was predicting the outcome using the *aftermath* of the event — circular logic.

**Example:**
```
Student drops out during Semester 1
  → They earn 0 credits in Semester 2 (they're gone)
  → Model sees "approved_sem_2 = 0" and says: "This student will drop out!"
  → Model is 100% correct... but completely useless for early intervention
```

**Action:** All Semester 2 data and cross-semester calculated deltas (`grade_delta`, `approved_units_delta`) were aggressively purged.

**The Trade-off:** We accepted a drop in raw accuracy (93% → 87%) to guarantee:
- ✅ **100% intellectual honesty** (no lookahead bias)
- ✅ **Valid six-month intervention window** (predictions made using only Semester 1 data)
- ✅ **Actionable predictions** (counselors can intervene *before* it's too late)

**Final Performance:** The optimized XGBoost engine achieved a **0.87 Recall** on the minority Dropout class using only Semester 1 data.

---

## 📚 Data Engineering Deep Dive

### ETL Pipeline Design

A predictive model is only as reliable as the data plumbing beneath it. The project began by transforming a flat, messy CSV (36 columns, 4,424 rows) into a robust, normalized relational database.

#### Extract
- Raw CSV ingested from UCI ML Repository
- Programmatic cleaning: strip whitespace, standardize column nomenclature
- Synthetic primary key generation: `student_id` (e.g., `STU_0001`)

#### Transform — Normalization to 3NF

| Table | Type | Purpose | Key Columns |
|-------|------|---------|-------------|
| `students` | Dimension | Static demographics & admission data | `student_id`, `course`, `age_at_enrollment`, `admission_grade`, `current_status` |
| `financial_records` | Fact | Tuition & scholarship snapshots | `student_id`, `debtor`, `tuition_fees_up_to_date`, `scholarship_holder` |
| `academic_records` | Fact | Semester-by-semester performance | `student_id`, `semester_index`, `credited`, `approved`, `grade` |

**Key Transformation:** Academic data was converted from **wide format** (separate columns for sem_1 and sem_2) to **long format** (stacked rows with `semester_index`), enabling scalable queries for multi-semester analysis.

#### Load
- Clean DataFrames loaded into SQLite (`outputs/dropout_prediction.db`)
- Relational integrity validated via SQL joins
- Database enables future scalability (multi-year data, real-time updates)

### Feature Engineering Strategy

To prepare data for machine learning, the normalized tables were queried and merged back into a **Master Modeling Table**.

**Challenge:** SQL joins on 1-to-Many relationships (e.g., 1 student → 2 semester records) can create duplicate rows.

**Solution:** Academic records were **pivoted back to wide format** before merging:
```
semester_index | credited | approved | grade
      1        |    10    |    8     | 12.5
      2        |    12    |   10     | 13.2

↓ Pivot ↓

credited_sem_1 | approved_sem_1 | grade_sem_1 | credited_sem_2 | approved_sem_2 | grade_sem_2
      10       |       8        |    12.5     |      12        |      10        |    13.2
```

**Engineered Features:**
- `grade_delta` = `grade_sem_2` - `grade_sem_1` (performance trajectory)
- `approved_units_delta` = `approved_sem_2` - `approved_sem_1` (academic momentum)

**Note:** These delta features were **later removed** during leakage purging.

---

## 🤖 Machine Learning Optimization

### Model Selection Rationale

Because missing a high-risk student (**False Negative**) is vastly more costly than an unnecessary check-in (**False Positive**), the model was optimized strictly for **Recall** on the Dropout class.

### Baseline Model — Random Forest

A Random Forest Classifier established the baseline to justify algorithmic complexity.

| Model Version | Dropout Recall | Issue |
|---------------|----------------|-------|
| RF with all features | 0.93 | Data leakage detected |
| RF with Sem 1 only | 0.85 | Honest baseline |

### Champion Engine — XGBoost

**Why XGBoost?**
- Builds decision trees **sequentially**, each targeting the residual errors of previous trees
- Better at capturing **non-linear interactions** (e.g., "low grades + unpaid tuition = extreme risk")
- Handles **imbalanced classes** more effectively than vanilla Random Forest

**Implementation Note:** Fixed a common bug in the code — `n_estimator` should be `n_estimators` (correct parameter name).

**Final Performance:**

| Metric | Random Forest | XGBoost | Improvement |
|--------|--------------|---------|-------------|
| **Dropout Recall** | 0.85 | **0.87** | +2% |
| **Precision** | ~0.75 | ~0.77 | +2% |
| **Data Used** | Sem 1 only | Sem 1 only | Same |

**Business Impact:** +2% Recall means catching **~10 additional at-risk students** per 500-student cohort.

---

## 🔍 Explainable AI (XAI)

A black-box model is unacceptable in educational administration. SHAP (SHapley Additive exPlanations) was integrated to translate XGBoost's mathematical weights into **transparent, actionable human logic**.

### Global Interpretability — The University-Level Rules

A **SHAP Summary Plot** revealed the macro-behavioral drivers across the entire student body:

#### Key Findings:

1. **Academic Failure is the Ultimate Driver**
   - Low `approved_sem_1` → Massive increase in dropout risk
   - Even strong financial backing can't overcome failing grades

2. **Asymmetric Financial Risk**
   - Having tuition paid (`tuition_fees_up_to_date = 1`) → Minor protective effect
   - Having **unpaid** tuition (`tuition_fees_up_to_date = 0`) → **Disproportionate spike** in dropout risk
   - **Interpretation:** Financial distress is a much stronger dropout predictor than financial stability is a retention predictor

3. **Course-Specific Risk Profiles**
   - Categorical features like `course` were One-Hot Encoded before training
   - SHAP revealed certain programs have structurally higher attrition (e.g., rigorous STEM tracks)

### Local Interpretability — Operational Application

**SHAP Waterfall Plots** were generated for **individual students**. This is where the system becomes operationally useful.

**Example Use Case:**
```
Counselor inputs: Student #0037 (currently enrolled in Semester 1)

SHAP Waterfall Output:
  Base risk:                     0.35 (population average)
  + Low approved units (4/10):  +0.25 ← Major risk factor
  + Unpaid tuition:             +0.18 ← Compounding risk
  - Scholarship holder:         -0.12 ← Protective buffer
  - Age 23 (mature student):    -0.08 ← Slight protection
  ────────────────────────────────────
  Final predicted risk:          0.58 ← HIGH RISK: Trigger intervention
```

**Actionable Intelligence:**
- Counselor sees the **exact drivers** (low grades + financial distress)
- Can tailor intervention (academic tutoring + emergency financial aid)
- Resource allocation optimized (bypass safe students, focus on high-risk)

---

## 🎓 Key Learnings & Best Practices

### What Worked
✅ **Temporal Constraints as Design Principle** — Forcing "Semester 1 only" prevented data leakage by design  
✅ **Aggressive Feature Importance Audits** — Caught the 93% accuracy red flag early  
✅ **SHAP for Stakeholder Buy-In** — Administrators trust what they can understand  
✅ **Modular Architecture** — Each pipeline stage is independently testable  

### Common Pitfalls to Avoid
❌ **Accepting High Accuracy Without Auditing** — 93% was leakage, not performance  
❌ **Training on Right-Censored Data** — "Enrolled" students are incomplete observations  
❌ **Optimizing for Accuracy Instead of Recall** — Missing at-risk students is the costly error  
❌ **Flat Script Architecture** — Makes debugging and iteration painful  

---

## 🚀 Future Enhancements

Potential next steps to move from research prototype to production system:

1. **Model Serialization**
   - Save trained XGBoost model as `.pkl` or `.joblib`
   - Create `predict_risk.py` for live inference on new student cohorts

2. **Real-Time Dashboard**
   - Build a Streamlit/Flask app for counselors
   - Input: Student ID → Output: SHAP waterfall + risk score

3. **Multi-Semester Forecasting**
   - Extend to predict Semester 3, 4, etc.
   - Re-train model quarterly as new data arrives

4. **Intervention Tracking**
   - Log which students received interventions
   - Measure intervention effectiveness (A/B testing)

5. **APIs & Integration**
   - Expose predictions via REST API
   - Integrate with university's Student Information System (SIS)

---

## 📖 Data Source

Dataset: **Predict Students' Dropout and Academic Success**  
Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/)  
Institution: Polytechnic Institute of Portalegre, Portugal  
Size: 4,424 students, 36 features

---

## 📝 License & Citation

This is an educational case study. If you use this methodology in research or production, please cite appropriately.

---

## 👤 Author

Project developed as part of a data engineering and machine learning portfolio.

---

**⚠️ Disclaimer:** This system is designed to *assist* academic counselors, not replace human judgment. All predictions should be reviewed by qualified educational professionals before intervention.