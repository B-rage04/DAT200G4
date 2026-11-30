"""
CA5 by Lasse Lindholm and Brage Bestvold, Group 4 on Kaggle

The best estimator found by the pipelines in the jupyter notebook was a randomforest classifier with the parameters:
class weight: 20 bins, max depth: 20, min samples leaf: 1
"""



import numpy as np
import pandas as pd



# sklearn stuff

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer


from sklearn.model_selection import KFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import Pipeline


from sklearn.base import clone


# Models
from sklearn.ensemble import RandomForestClassifier

def binned_scores(num_bins):

    y_bin = pd.cut(y, num_bins, labels=False)
    bin_mean = y.groupby(y_bin).mean()

    def scorer(est, X, y_true): # se, en funksjon inni en funksjon, er det ikke magisk og litt merkelig?
        pred_score = bin_mean.loc[est.predict(X)].values
        return -mean_absolute_error(y.loc[y_true.index], pred_score)

    gs = GridSearchCV(pipe_rf, grid_rf, scoring=scorer, cv=cv, n_jobs=-1).fit(X, y_bin)
    return gs, bin_mean


train = pd.read_csv("CA5_Dat200/trainCA5.csv")
test = pd.read_csv("CA5_Dat200/testCA5.csv")


ranges ={
    "age": (18, 90),
    "sleep_duration_hrs": (0, 24),
    "sleep_quality_score": (1, 10),
    "cardio_mins_wk": (0, np.inf),
    "water_intake_liters": (0, np.inf),
    "screen_time_recreational_hrs": (0, 24),
    "social_media_hrs": (0, 24),
    "blood_pressure_sys": (60, 280),
    "diet_ultra_processed_pct": (0, 100),
    "diet_omega3_freq": (0, 7),
    "alcohol_drinks_wk": (0, np.inf),
    "novel_learning_hrs_wk": (0, np.inf),
    "social_connection_score": (1, 10),
    "chronic_stress_score": (1, 10)
}

# the ids are never duplicate, but some rows are exact duplicates, drop those
train = train.drop_duplicates(subset=train.columns.drop("id"))

# Instead of dropping rows with NaNs, keep
# convert values out of range to NaNs as well
train_clean = train.copy()
for col, (lo, hi) in ranges.items():
    train_clean[col] = train_clean[col].where(train_clean[col].between(lo, hi))
# drop columns where target is NaN
train = train_clean.dropna(subset=["target"])


test_clean = test.copy()
for col, (lo,hi) in ranges.items():
    # Instead of dropping an entire row
    test_clean[col] = test_clean[col].where(test_clean[col].between(lo, hi))



categorical_data = ["smoking_status"]


X = train.drop(columns=["target", "id", 
                        "water_intake_liters", 
                        "alcohol_drinks_wk", 
                        "screen_time_recreational_hrs", 
                        "social_media_hrs"]
                        )
y = train["target"]


n_cols = X.drop(columns=categorical_data).columns.values

preprocessor = ColumnTransformer([
    ("categorical", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("ohe", OneHotEncoder(handle_unknown="ignore"))]), categorical_data),
    ("numerical", Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("sc", StandardScaler())]), n_cols)])


cv = KFold(5, shuffle=True, random_state=1)

pipe_rf = make_pipeline(preprocessor,
                      RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42))     

grid_rf = {"randomforestclassifier__max_depth": [5, 10, 20, None],
            "randomforestclassifier__min_samples_leaf": [1, 5]}

nb = 20 # Use 20 bins since that gave the best results in notebook


results_B, _ = binned_scores(nb)



y_bin_full = pd.cut(y, nb, labels=False)
bin_mean_full = y.groupby(y_bin_full).mean()

best_rf = clone(results_B.best_estimator_).fit(X, y_bin_full)
pred_bins = best_rf.predict(test_clean[X.columns])
pred = np.clip(bin_mean_full.loc[pred_bins].values, 5, 30)

submission = pd.DataFrame({"id": test["id"], "target": pred})
submission.to_csv("CA5_Dat200/submission.csv", index=False)

submission.head()

