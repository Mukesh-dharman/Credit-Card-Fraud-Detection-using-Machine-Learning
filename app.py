import os, math, secrets
from functools import wraps
import pandas as pd
from sklearn.model_selection import cross_val_predict
from flask import Flask, render_template, request, session, redirect, url_for, abort
from werkzeug.security import generate_password_hash, check_password_hash
import model as m

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
USER = os.getenv("FRAUD_USER", "admin")
HASH = generate_password_hash(os.getenv("FRAUD_PASSWORD", "admin123"))

@app.before_request
def csrf():
    session.setdefault("token", secrets.token_hex(16))
    if request.method == "POST" and request.form.get("token") != session["token"]:
        abort(400)

def login_required(f):
    @wraps(f)
    def inner(*a, **k):
        return f(*a, **k) if session.get("user") else redirect(url_for("login"))
    return inner

@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        if request.form.get("user") == USER and check_password_hash(HASH, request.form.get("password", "")):
            session["user"] = USER
            return redirect(url_for("prediction"))
        error = "Username or password is incorrect."
    return render_template("login.html", error=error)

@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/", methods=["GET", "POST"])
@login_required
def prediction():
    result = error = None
    values = {}
    kind = request.args.get("example")
    if kind in ("fraud", "genuine"):
        values = m.X[m.y == (kind == "fraud")].sample(1).iloc[0].to_dict()
    if request.method == "POST":
        values = {c: request.form.get(c, "") for c in m.COLS}
        try:
            clean = dict(values)
            for c in m.NUMBERS:
                clean[c] = float(values[c])
                if not math.isfinite(clean[c]):
                    raise ValueError
            if not 0 <= clean["hour"] <= 23 or clean["amount"] < 0:
                raise ValueError
            result = m.predict(clean)
        except ValueError:
            error = "Fill every number. Hour must be 0–23 and amount cannot be negative."
    return render_template("predict.html", m=m, values=values, result=result, error=error)

@app.get("/graphs")
@login_required
def graphs():
    d = m.df
    groups = {m.CHOICES[c]: d[c] for c in ["Transaction_Type", "Payment_Gateway", "Transaction_Channel", "Device_OS", "Merchant_Category"]}
    groups["Amount range"] = pd.cut(d["amount"], [-1, 100, 250, 500, 1000, float("inf")], labels=["0–100", "100–250", "250–500", "500–1000", "Over 1000"])
    charts = {}
    for title, col in groups.items():
        g = d.groupby(col, observed=True)["fraud"].agg(["mean", "count"])
        charts[title] = [(str(i), r["mean"] * 100, int(r["count"])) for i, r in g.iterrows()]
    def pie(series):
        colors = ["#5b4bdb", "#e0568a", "#f0a500", "#0d8a66", "#3a9bd5", "#8a8798"]
        share = series.value_counts(normalize=True) * 100
        parts, stops, at = [], [], 0
        for (name, pct), col in zip(share.items(), colors):
            stops.append(f"{col} {at}% {at + pct}%")
            parts.append((name, pct, col))
            at += pct
        return ",".join(stops), parts
    fraud = d[m.y == 1]
    pies = {"Fraud and genuine": pie(m.y.map({1: "Fraud", 0: "Genuine"})),
            "Fraud cases by channel": pie(fraud["Transaction_Channel"]),
            "Fraud cases by device": pie(fraud["Device_OS"])}
    t = pd.crosstab(groups["Amount range"], m.y).reindex(columns=[0, 1], fill_value=0)
    columns = [(str(i), int(r[0]), int(r[1])) for i, r in t.iterrows()]
    return render_template("graphs.html", pies=pies, columns=columns, peak=max(max(c[1:]) for c in columns), charts=charts, total=len(d), frauds=int(m.y.sum()))

@app.get("/about")
@login_required
def about():
    pred = cross_val_predict(m.build(m.candidates[m.best]), m.X, m.y, cv=m.cv)
    tp = int(((pred == 1) & (m.y == 1)).sum())
    fp = int(((pred == 1) & (m.y == 0)).sum())
    frauds = int(m.y.sum())
    return render_template("about.html", m=m, tp=tp, fp=fp, frauds=frauds,
                           recall=tp / frauds * 100, precision=tp / max(tp + fp, 1) * 100)

if __name__ == "__main__":
    app.run()
