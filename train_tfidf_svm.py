#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TF-IDF + LinearSVC  (والبديل: LogisticRegression)  -- بدون class_weight
الهدف: التنبؤ بالإعلانات الوظيفية الاحتيالية (fraudulent)

التشغيل:
    python train_tfidf_svm.py --data cleaned_jobs.csv --out outputs
"""
import argparse
import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score,
    average_precision_score, classification_report, f1_score,
    precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
TARGET = "fraudulent"

# ----------------------------------------------------------------------
# 1) ما قبل المعالجة
# ----------------------------------------------------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\S+@\S+")
HTML_RE = re.compile(r"<[^>]+>")
# إزالة الإيموجي والرموز غير الـ ASCII (النص إنجليزي)
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")
# إبقاء الحروف فقط (الأرقام تُستبدل بوسم موحّد)
DIGITS_RE = re.compile(r"\d+")
NON_ALPHA_RE = re.compile(r"[^a-z_\s]")
SPACES_RE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = s.lower()                       # توحيد حالة الأحرف
    s = HTML_RE.sub(" ", s)             # إزالة وسوم HTML
    s = URL_RE.sub(" urltoken ", s)     # الروابط -> وسم موحّد (قد تكون إشارة مفيدة)
    s = EMAIL_RE.sub(" emailtoken ", s) # البريد -> وسم موحّد
    s = NON_ASCII_RE.sub(" ", s)        # إزالة الإيموجي والرموز الخاصة
    s = DIGITS_RE.sub(" numtoken ", s)  # الأرقام -> وسم موحّد
    s = NON_ALPHA_RE.sub(" ", s)        # إزالة علامات الترقيم
    return SPACES_RE.sub(" ", s).strip()
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report

# ---------- load ----------
df = pd.read_csv("cleaned_jobs.csv").drop_duplicates()
cols = ["title", "company_profile", "description", "requirements", "benefits"]
df["text"] = df[cols].fillna("").agg(" ".join, axis=1)

# ---------- basic cleaning ----------
def clean(s):
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)                # html tags
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)  # urls
    s = re.sub(r"[^\x00-\x7F]+", " ", s)          # emojis / non-ascii
    s = re.sub(r"[^a-z\s]", " ", s)               # digits + punctuation
    return re.sub(r"\s+", " ", s).strip()

df["text"] = df["text"].map(clean)
X, y = df["text"], df["fraudulent"]

# ---------- split 80/20 ----------
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# ---------- model: TF-IDF + LinearSVC (no class_weight) ----------
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 1),
                              min_df=3, max_df=0.9, sublinear_tf=True,
                              dtype=np.float32)),
    ("svm", LinearSVC(C=1.0, random_state=42)),
])

# ---------- 5-fold cross-validation (single process: low memory) ----------
cv = StratifiedKFold(5, shuffle=True, random_state=42)
res = cross_validate(model, X_tr, y_tr, cv=cv, n_jobs=1,
                     scoring=["accuracy", "precision", "recall", "f1"])
print("CV (5-fold):")
for m in ["accuracy", "precision", "recall", "f1"]:
    v = res[f"test_{m}"]
    print(f"  {m:9s} {v.mean():.3f} +- {v.std():.3f}")

# ---------- final fit + test ----------
model.fit(X_tr, y_tr)
print("\nTest set:")
print(classification_report(y_te, model.predict(X_te),
                            target_names=["real", "fraud"], digits=3))

# ---------- top words per class ----------
names = np.array(model["tfidf"].get_feature_names_out())
coef = model["svm"].coef_.ravel()
order = np.argsort(coef)
print("Top words -> FRAUD :", ", ".join(names[order[-15:]][::-1]))
print("Top words -> REAL  :", ", ".join(names[order[:15]]))