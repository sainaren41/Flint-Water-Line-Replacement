
## 📦 Project contents
- `Flint Water Line Replacement.ipynb` — end-to-end EDA → train → evaluate.
- `data/` — place the CSV here (e.g., `flint_service_line_pre_March_2019.csv`).
- `README.md` — this file.

> If your CSV is elsewhere, update the path in the notebook or script.

---

## 🚀 Quickstart

### 1) Environment
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install pandas scikit-learn numpy matplotlib jupyter
```

### 2) Run the notebook
```bash
jupyter notebook "Flint Water Line Replacement.ipynb"
```

> Python ≥ 3.9 and scikit-learn ≥ 1.2 recommended.

---

## 🔧 How it works

### Preprocessing
We use a `ColumnTransformer`:
- **Numeric**: `SimpleImputer(strategy="median")`
- **Categorical**: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`

### Model
`GradientBoostingClassifier` (GBDT). Example parameters used:
```python
GradientBoostingClassifier(
    n_estimators=300, learning_rate=0.05, max_depth=3,
    subsample=0.8, random_state=42
)
```

### Leakage guards
Columns that explicitly encode *post-inspection* outcomes or service-line material can leak the label.  
Typical leakers to **drop** when training a predictive model (adjust to your schema):
```
sl_private_type, sl_public_type, SL_Lead, SL_Type, SL_Type2,
Max_Lead, Med_Lead, Num_Tests
```
Keep features that would be known **before** a dig/inspection.


## 🔍 What to try next
- Hyper-parameter tuning (`GridSearchCV` / `RandomizedSearchCV`).
- Decision-threshold tuning via ROC/PR curves (optimize for recall or precision).
- Group-wise CV (e.g., by address/parcel) if multiple rows share an entity.
- Calibration (`CalibratedClassifierCV`) if you need well-calibrated probabilities.
- Permutation or SHAP importances for interpretability.

