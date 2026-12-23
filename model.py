import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# column: label shown on screen
CHOICES = {"Transaction_Type": "Transaction type", "Payment_Gateway": "Payment gateway",
    "Transaction_State": "State", "Transaction_Status": "Transaction status", "Device_OS": "Device operating system",
    "Merchant_Category": "Merchant category", "Transaction_Channel": "Transaction channel"}
NUMBERS = {"amount": "Amount", "hour": "Hour of day (0–23)", "Transaction_Frequency": "Transaction frequency",
    "Days_Since_Last_Transaction": "Days since last transaction", "Transaction_Amount_Deviation": "Amount deviation (%)"}
COLS = [*CHOICES, *NUMBERS]

df = pd.read_excel("data.xlsx")
df["hour"] = [int(str(t).split(":")[0][-2:]) for t in df["Time"]]
df = df.dropna(subset=COLS + ["fraud"])
X, y = df[COLS], df["fraud"].astype(int)
options = {c: sorted(X[c].astype(str).unique()) for c in CHOICES}

def build(clf):
    return make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown="ignore"), list(CHOICES)),
                                                 (StandardScaler(), list(NUMBERS))), clf)

candidates = {"Logistic regression": LogisticRegression(class_weight="balanced", max_iter=2000),
              "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=1)}
cv = StratifiedKFold(5, shuffle=True, random_state=1)
scores = {n: float(cross_val_score(build(c), X, y, cv=cv, scoring="roc_auc").mean()) for n, c in candidates.items()}
best = max(scores, key=scores.get)
model = build(candidates[best]).fit(X, y)

def predict(values):
    return float(model.predict_proba(pd.DataFrame([values]))[0, 1])
