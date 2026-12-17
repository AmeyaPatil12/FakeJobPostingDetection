#!/usr/bin/env python3
"""
predict.py — Functional Prediction System for Fake Job Posting Detection
===========================================================================

Loads the trained production pipeline (TF-IDF -> Logistic Regression, fit on
all 17,880 EMSCAD postings) and scores new, unseen job postings as
FRAUDULENT or LEGITIMATE, together with a calibrated probability and the
specific words/phrases that most influenced the decision.

USAGE
-----
1) Run the built-in demo (no arguments):

       python3 predict.py

2) Score a posting described in a JSON file:

       python3 predict.py --file my_posting.json

   where my_posting.json looks like:
       {
         "title": "...",
         "company_profile": "...",
         "description": "...",
         "requirements": "...",
         "benefits": "..."
       }
   (any missing field is treated as empty)

3) Score raw pasted text directly:

       python3 predict.py --text "Earn $5000/week from home, no experience needed..."

4) Use it as a library from your own code:

       from predict import predict_job_posting
       result = predict_job_posting(title="...", description="...")
       print(result["prediction"], result["fraud_probability"])

Requires: scikit-learn, joblib, numpy (see the notebook / report for the
full training pipeline). The model file `fraud_detection_pipeline.joblib`
must be in the same directory as this script (or pass --model to point
elsewhere).
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOPWORDS = ENGLISH_STOP_WORDS


def clean_text(text: str) -> str:
    """Reproduces the exact cleaning used during training. Keep this in
    sync with the notebook if the training pipeline ever changes."""
    text = str(text).lower()
    text = re.sub(r'#url_\w+#', ' ', text)          # dataset-specific redaction placeholder
    text = re.sub(r'http\S+|www\.\S+', ' ', text)     # URLs
    text = re.sub(r'<.*?>', ' ', text)                # HTML tags
    text = re.sub(r'\S+@\S+', ' ', text)              # emails
    text = re.sub(r'[^a-z\s]', ' ', text)             # punctuation / digits
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return ' '.join(tokens)


class FraudDetector:
    """Thin, reusable wrapper around the saved production pipeline."""

    def __init__(self, model_path: str = 'fraud_detection_pipeline.joblib'):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Could not find '{model_path}'. Run the notebook first (Section 15) "
                "to train and save the pipeline, or pass --model /path/to/pipeline.joblib."
            )
        self.pipeline = joblib.load(model_path)
        self.vectorizer = self.pipeline.named_steps['tfidf']
        self.classifier = self.pipeline.named_steps['clf']
        self.terms = np.array(self.vectorizer.get_feature_names_out())

    def predict(self, title='', company_profile='', description='', requirements='', benefits='', raw_text=None):
        """Score a single posting. Either pass the individual fields, or a
        single pre-combined `raw_text` string."""
        raw = raw_text if raw_text is not None else \
            f'{title} {company_profile} {description} {requirements} {benefits}'
        cleaned = clean_text(raw)

        proba = float(self.pipeline.predict_proba([cleaned])[0, 1])
        label = 'FRAUDULENT' if proba >= 0.5 else 'LEGITIMATE'

        vec = self.vectorizer.transform([cleaned])
        contrib = vec.multiply(self.classifier.coef_[0]).toarray()[0]

        if label == 'FRAUDULENT':
            top_idx = np.argsort(contrib)[-8:][::-1]
            top_terms = [(self.terms[i], round(float(contrib[i]), 3)) for i in top_idx if contrib[i] > 0]
        else:
            top_idx = np.argsort(contrib)[:8]
            top_terms = [(self.terms[i], round(float(contrib[i]), 3)) for i in top_idx if contrib[i] < 0]

        return {
            'prediction': label,
            'fraud_probability': round(proba, 4),
            'top_contributing_terms': top_terms,
        }


# Module-level convenience function + lazily-initialized singleton, so
# `from predict import predict_job_posting` works without any setup.
_detector = None


def predict_job_posting(title='', company_profile='', description='', requirements='', benefits='',
                         model_path='fraud_detection_pipeline.joblib'):
    global _detector
    if _detector is None:
        _detector = FraudDetector(model_path)
    return _detector.predict(title, company_profile, description, requirements, benefits)


DEMO_EXAMPLES = [
    {
        'title': 'Data Entry Clerk - Work From Home',
        'company_profile': '',
        'description': 'Earn $5000 per week working from home! No experience needed. Immediate start. '
                        'We will send you a check, you cash it and wire back the processing fee to begin training.',
        'requirements': 'Must have a bank account. Must be 18+. No interview required.',
        'benefits': 'Flexible hours, unlimited earning potential, be your own boss!',
    },
    {
        'title': 'Senior Backend Software Engineer',
        'company_profile': 'Acme Analytics is a Series B fintech startup based in Austin, TX, backed by '
                            'top-tier VCs, building risk-scoring infrastructure for regional banks.',
        'description': 'We are hiring a senior backend engineer to design and scale our Python/Go '
                        'microservices, mentor junior engineers, and collaborate with product on our core '
                        'risk engine roadmap.',
        'requirements': '5+ years of backend experience, strong knowledge of distributed systems, '
                         'proficiency in Python or Go, experience with PostgreSQL and Kafka. BS in Computer '
                         'Science or related field.',
        'benefits': 'Competitive salary, equity, full health/dental/vision coverage, 401k match, unlimited PTO.',
    },
    {
        'title': 'Mystery Shopper Needed Urgently',
        'company_profile': '',
        'description': 'We need mystery shoppers nationwide. Get paid $300 per assignment plus keep the '
                        'merchandise. Contact us immediately by email, positions filling fast, no fees, no '
                        'gimmicks, guaranteed payment.',
        'requirements': 'No experience. No resume needed. Must respond within 24 hours.',
        'benefits': 'Weekly payments via money order.',
    },
]


def _print_result(title, result):
    print(f"\nTITLE: {title}")
    print(f"  -> Prediction:  {result['prediction']}")
    print(f"  -> Fraud probability: {result['fraud_probability']:.2%}")
    terms = ', '.join(t for t, _ in result['top_contributing_terms']) or '(no strong vocabulary signal)'
    print(f"  -> Top contributing terms: {terms}")


def main():
    parser = argparse.ArgumentParser(description='Score a job posting as FRAUDULENT or LEGITIMATE.')
    parser.add_argument('--model', default='fraud_detection_pipeline.joblib', help='Path to the saved pipeline (.joblib)')
    parser.add_argument('--file', help='Path to a JSON file with posting fields (title, company_profile, description, requirements, benefits)')
    parser.add_argument('--text', help='Raw posting text to score directly (skips the JSON field structure)')
    args = parser.parse_args()

    try:
        detector = FraudDetector(args.model)
    except FileNotFoundError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        sys.exit(1)

    if args.file:
        with open(args.file, 'r', encoding='utf-8') as f:
            fields = json.load(f)
        result = detector.predict(**{k: fields.get(k, '') for k in
                                      ['title', 'company_profile', 'description', 'requirements', 'benefits']})
        _print_result(fields.get('title', args.file), result)

    elif args.text:
        result = detector.predict(raw_text=args.text)
        _print_result('(raw text input)', result)

    else:
        print('No --file or --text given — running the built-in demo on 3 example postings:')
        print('=' * 78)
        for ex in DEMO_EXAMPLES:
            result = detector.predict(**ex)
            _print_result(ex['title'], result)
        print('\n' + '=' * 78)
        print('Try it on your own posting:')
        print('  python3 predict.py --text "paste a job posting here..."')
        print('  python3 predict.py --file my_posting.json')


if __name__ == '__main__':
    main()
