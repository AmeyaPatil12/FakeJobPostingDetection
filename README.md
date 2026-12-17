# Fake Job Posting Detection

A machine-learning system that detects fraudulent job postings from their textual content,
built on the EMSCAD dataset (17,880 real job postings, 4.84% fraudulent).

## What's in this folder

| File | What it is |
|---|---|
| `Fake_Job_Posting_Detection.ipynb` | **Main deliverable.** The full, executed analysis: EDA, cleaning, an ablation study on preprocessing/feature choices, four trained models, hyperparameter tuning, multi-metric evaluation, interpretability, and the final prediction system — with every plot and table already run and embedded. Open it and read top to bottom, or re-run it end-to-end (~4 minutes). |
| `Fake_Job_Posting_Detection_Report.docx` | A 16-page written report of the same project in prose/report form (executive summary, methodology, results, comparative analysis, limitations) — suitable for printing or submitting on its own. |
| `fraud_detector_demo.html` | An **interactive, in-browser demo** of the trained model. Open it in any browser (no install, no server, no internet connection required after the page loads) — paste a job posting and get an instant fraud score with the exact words that drove the decision highlighted in place. Double-click the file to open it. |
| `predict.py` | A **command-line / library version** of the same production model, for scripting or integration. See usage below. |
| `fraud_detection_pipeline.joblib` | The trained model itself (TF-IDF vectorizer + Logistic Regression), fit on all 17,880 labelled postings. Loaded automatically by `predict.py`. |
| `fake_job_postings.csv` | The raw EMSCAD dataset, included so the notebook is fully self-contained and reproducible. |

## Quick start

**Just want to try the model?** Open `fraud_detector_demo.html` in any web browser — that's it.

**Want to see the full analysis?** Open `Fake_Job_Posting_Detection.ipynb` in Jupyter:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn wordcloud joblib
jupyter notebook Fake_Job_Posting_Detection.ipynb
```

**Want to score postings from the command line or your own code?**
```bash
# Built-in demo on 3 example postings
python3 predict.py

# Score your own text
python3 predict.py --text "Earn $5000/week from home, no experience needed..."

# Score a posting from a JSON file: {"title": "...", "description": "...", ...}
python3 predict.py --file my_posting.json
```
```python
# As a library
from predict import predict_job_posting
result = predict_job_posting(title="...", description="...")
print(result["prediction"], result["fraud_probability"])
```

## Headline results

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.756 | **0.861** | 0.805 | **0.985** |
| Multinomial Naive Bayes | 0.860 | 0.567 | 0.683 | 0.967 |
| Random Forest | 0.709 | 0.647 | 0.677 | 0.979 |
| **Linear SVM** | **0.934** | 0.734 | **0.822** | 0.985 |

Linear SVM gives the best overall F1; Logistic Regression gives the best recall and is fully
interpretable. See §8 of the notebook/report for the full reasoning behind this trade-off, and
§11 for a candid discussion of the system's real-world limitations.

## Notes

- All scripts assume they're run from this folder (paths are relative). If you move files
  around, use `--model /path/to/fraud_detection_pipeline.joblib` with `predict.py`.
- The HTML demo re-implements the exact trained model (same TF-IDF weights and Logistic
  Regression coefficients) in vanilla JavaScript — it was numerically validated against the
  Python pipeline (max deviation < 1e-15 across a random sample of real postings), so it is not
  an approximation.
- This is a decision-support tool, not a sole gatekeeper — see the Limitations section of the
  report before using it on real, live postings.
