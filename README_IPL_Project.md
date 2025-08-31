
# IPL Match Winner Prediction — Project Guide

This repo contains everything you need to build, evaluate, and present an IPL match-winner prediction model.

## Deliverables
- **Code/Script**: `ipl_winner_prediction.py`
- **Final Model**: `final_model.pkl` (generated after training)
- **EDA Figures**: Saved under `outputs/` when you run without `--skip_eda`
- **Baseline Metrics**: `baseline_results.csv`
- **Presentation**: `IPL_Winner_Prediction_Template.pptx` (if library available) or `Presentation_Content.md`

## 1) Data Loading & Understanding
1. Put your dataset CSV somewhere accessible (e.g., `data/matches.csv`).
2. Quick sanity check of columns (expected):
   - `season, city, date, team1, team2, toss_winner, toss_decision, result, dl_applied, winner, win_by_runs, win_by_wickets, player_of_match, venue`
3. Run:
   ```bash
   python ipl_winner_prediction.py --csv_path data/matches.csv
   ```
   This prints head/dtypes/missing counts.

## 2) Data Cleaning
- Standardizes column names.
- Parses `date` and drops rows with missing `winner`.
- Fills numeric NAs for margins and removes obvious duplicates.
- Caps outliers (e.g., extremely large `win_by_runs`).
- **Document** any changes shown in the console (e.g., rows dropped).

## 3) EDA
- Auto-saves:
  - `outputs/wins_by_team.png`
  - `outputs/toss_decisions.png`
  - `outputs/toss_vs_match_winner.png`
- Add your own plots as needed and paste screenshots into your documentation/PPT.

## 4) Preprocessing
- Uses a `ColumnTransformer`:
  - **Numeric**: `StandardScaler`
  - **Categorical**: `OneHotEncoder` (handle_unknown='ignore')
- Removes likely leakage (`result`) from features.

## 5) Modeling
- Trains: Logistic Regression, SVM, KNN, Decision Tree, Random Forest, **XGBoost (optional)**.
- Evaluates with Accuracy, Precision, Recall, F1 (weighted) + Confusion Matrix.

## 6) Model Evaluation & 7) Hyperparameter Tuning
- Ranks baseline models by F1 (see console + `baseline_results.csv`).
- Runs GridSearchCV on the best baseline with a sensible param grid.
- Prints best hyperparameters and re-evaluates on test data.

## 8) Model Comparison & Final Model
- Compare `baseline_results.csv` plus final tuned results from console.
- The tuned model is saved to `final_model.pkl` (use this for deployment/demos).

## 9) Conclusion (Suggestions)
- Try additional features:
  - Recent head-to-head stats, form (last N matches), venue home/away, day/night, pitch type if available.
  - Encode season as ordinal and add month/day-of-week from `date`.
- Try class balancing if target is skewed (e.g., `class_weight='balanced'`).
- Consider more advanced models (CatBoost/LightGBM) and calibration.

## 10) Documentation
- Keep a running log of changes, assumptions, and decisions.
- Paste key console outputs and EDA images.

## 11) Presentation
- Fill the PPT template with your screenshots and metrics.
- Include a confusion matrix image and the baseline comparison table.

---

### Re-run with options
```bash
python ipl_winner_prediction.py --csv_path data/matches.csv --test_size 0.2 --random_state 42
python ipl_winner_prediction.py --csv_path data/matches.csv --skip_eda
```

### Predict with the saved model (example)
```python
import joblib, pandas as pd
model = joblib.load("final_model.pkl")
# Build a one-row DataFrame with the same columns used in training (except 'winner')
sample = pd.DataFrame([{
    "season": 2019,
    "city": "Mumbai",
    "date": "2019-04-10",
    "team1": "Mumbai Indians",
    "team2": "Chennai Super Kings",
    "toss_winner": "Mumbai Indians",
    "toss_decision": "bat",
    "dl_applied": 0,
    "win_by_runs": 0,
    "win_by_wickets": 0,
    "player_of_match": "NA",
    "venue": "Wankhede Stadium"
}])
pred = model.predict(sample)[0]
print("Predicted winner:", pred)
```
