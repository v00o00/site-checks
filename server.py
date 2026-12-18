
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
MODEL_PATH = ROOT / "business_viability_model.joblib"
HOST, PORT = "127.0.0.1", 8000


# ---------------------------------------------------------------------------
# Feature engineering - must be identical to add_features() in the training notebook
# ---------------------------------------------------------------------------
def add_features(d):
    d = d.copy()

    # --- Financial features (exact formulas of the input columns) ---
    npf = d.Expected_Daily_Sales - d.Daily_Rent - d.Daily_Operating_Expense
    d["Net_Daily_Profit"] = npf
    d["Profit_Margin"]    = np.clip(npf / d.Expected_Daily_Sales * 100, -100, 90)
    d["ROI"]              = npf * 365 / d.Initial_Investment * 100
    d["Payback_Days"]     = d.Initial_Investment / npf.clip(lower=1)
    d["Cost_Ratio"]       = (d.Daily_Rent + d.Daily_Operating_Expense) / d.Expected_Daily_Sales
    d["Rent_Ratio"]       = d.Daily_Rent / d.Expected_Daily_Sales
    d["Opex_Ratio"]       = d.Daily_Operating_Expense / d.Expected_Daily_Sales

    # --- Sub-scores: how a location's viability is assessed, from input columns only ---
    loc = d.location_type.map({"Commercial": 90, "Mixed": 72, "Residential": 55})
    den = d.Population_Density.map({"High": 90, "Medium": 65, "Low": 35})
    trf = d.Foot_Traffic.map({"High": 95, "Medium": 65, "Low": 30})
    d["Location_Score"] = loc * 0.30 + den * 0.30 + trf * 0.40

    facility = (d.Nearby_Schools * 2 + d.Nearby_Offices * 3
                + d.Nearby_Malls * 4 + d.Nearby_Hospitals * 2)
    d["Market_Score"] = (d.Market_Demand * 0.55 + d.Customer_Purchasing_Power * 0.30
                         + np.clip(facility * 2, 0, 100) * 0.15)

    margin_score = np.clip((d.Profit_Margin + 20) / 60 * 100, 0, 100)
    roi_score    = np.clip((d.ROI + 50) / 150 * 100, 0, 100)
    d["Financial_Score"]   = margin_score * 0.70 + roi_score * 0.30
    d["Competition_Score"] = np.clip(100 - d.Competitor_Count * 12, 0, 100)
    d["Investment_Score"]  = np.clip(100 - d.Initial_Investment / 450000 * 100, 0, 100)

    d["Est_Score"] = (d.Location_Score * 0.25 + d.Market_Score * 0.25
                      + d.Financial_Score * 0.30 + d.Competition_Score * 0.10
                      + d.Investment_Score * 0.10)
    return d


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
CATEGORICAL = {
    "location_type": {"Commercial", "Mixed", "Residential"},
    "Population_Density": {"High", "Medium", "Low"},
    "Foot_Traffic": {"High", "Medium", "Low"},
}
# name -> (kind, minimum, maximum)
NUMERIC = {
    "Nearby_Schools": ("int", 0, 50),
    "Nearby_Offices": ("int", 0, 50),
    "Nearby_Malls": ("int", 0, 50),
    "Nearby_Hospitals": ("int", 0, 50),
    "Competitor_Count": ("int", 0, 50),
    "Market_Demand": ("float", 0, 100),
    "Customer_Purchasing_Power": ("float", 0, 100),
    "Estimated_Daily_Customers": ("int", 1, 100000),
    "Average_Order_Value": ("float", 0.01, 1_000_000),
    "Initial_Investment": ("float", 1, 1_000_000_000),
    "Daily_Rent": ("float", 0, 100_000_000),
    "Daily_Operating_Expense": ("float", 0, 100_000_000),
    "Expected_Daily_Sales": ("float", 0.01, 1_000_000_000),
}
RAW_FEATURES = list(CATEGORICAL) + list(NUMERIC)
LABELS = {
    "location_type": "Location type",
    "Population_Density": "Population density",
    "Foot_Traffic": "Foot traffic",
}


def validate(payload):
    """Return (clean_row, errors). Errors map field name -> message."""
    clean, errors = {}, {}
    if not isinstance(payload, dict):
        return None, {"_": "Send a JSON object with the location details."}

    for name, allowed in CATEGORICAL.items():
        value = payload.get(name)
        if value not in allowed:
            errors[name] = f"{LABELS[name]} must be one of: {', '.join(sorted(allowed))}."
        else:
            clean[name] = value

    for name, (kind, lo, hi) in NUMERIC.items():
        raw = payload.get(name)
        if isinstance(raw, bool) or raw is None or raw == "":
            errors[name] = "Enter a number."
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors[name] = "Enter a number."
            continue
        if not np.isfinite(value) or value < lo or value > hi:
            errors[name] = f"Enter a value between {lo:g} and {hi:g}."
            continue
        clean[name] = int(round(value)) if kind == "int" else value
    return clean, errors


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
model = joblib.load(MODEL_PATH)
EXPECTED = list(model.feature_names_in_)
CLASSES = [str(c) for c in model.classes_]


def predict(row):
    frame = add_features(pd.DataFrame([row])[RAW_FEATURES])
    frame = frame[EXPECTED]
    probabilities = model.predict_proba(frame)[0]
    best = int(np.argmax(probabilities))
    r = frame.iloc[0]
    payback = float(r["Payback_Days"]) if r["Net_Daily_Profit"] > 0 else None
    return {
        "prediction": CLASSES[best],
        "confidence": round(float(probabilities[best]) * 100, 2),
        "probabilities": {c: round(float(p) * 100, 2) for c, p in zip(CLASSES, probabilities)},
        "est_score": round(float(np.clip(r["Est_Score"], 0, 100)), 1),
        "metrics": {
            "net_daily_profit": round(float(r["Net_Daily_Profit"]), 2),
            "profit_margin": round(float(r["Profit_Margin"]), 1),
            "roi_percent": round(float(r["ROI"]), 1),
            "payback_days": None if payback is None else round(payback),
        },
    }


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "SiteCheck/1.0"

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, data):
        self._send(status, json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/health":
            return self._json(200, {"status": "ok", "classes": CLASSES})
        if path == "/":
            path = "/index.html"
        target = (STATIC / path.lstrip("/")).resolve()
        # Refuse anything outside ./static (path traversal) or that is not a file.
        if STATIC not in target.parents or not target.is_file():
            return self._json(404, {"error": "Not found."})
        ctype = CONTENT_TYPES.get(target.suffix, "application/octet-stream")
        self._send(200, target.read_bytes(), ctype)

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/predict":
            return self._json(404, {"error": "Not found."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 10_000:
            return self._json(400, {"error": "Send a JSON body under 10 KB."})
        try:
            payload = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            return self._json(400, {"error": "The request body is not valid JSON."})

        row, errors = validate(payload)
        if errors:
            return self._json(422, {"error": "Some details need fixing.", "fields": errors})
        try:
            return self._json(200, predict(row))
        except Exception as exc:  # keep the server alive on unexpected model errors
            print("Prediction failed:", exc, file=sys.stderr)
            return self._json(500, {"error": "The model could not rate this location."})

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


if __name__ == "__main__":
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Site check is running at http://{HOST}:{PORT}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
