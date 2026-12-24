"""
app.py - Crop Recommendation and Soil Analysis System (Flask)

Pages:
  /register, /login, /logout     -> user accounts
  /                              -> home (dashboard)
  /recommend  ->  /predict       -> crop recommendation (saved to history)
  /districts                     -> best districts of a state for a crop / crops of a district
  /history                       -> a user's past recommendations
  /crops, /crops/<key>           -> searchable crop growing guide
  /nutrients                     -> searchable nutrient deficiency guide
  /pests                         -> searchable pest and disease guide
"""
import os
import re
import json
import hmac
import pickle
import secrets
import sqlite3
import numpy as np
from functools import wraps
from flask import (Flask, render_template, request, redirect, url_for,
                   session, flash, g, abort)
from werkzeug.security import generate_password_hash, check_password_hash

from crop_guides import CROPS
from problems import NUTRIENTS, PESTS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("CROP_DB", os.path.join(BASE_DIR, "database.db"))

app = Flask(__name__)


# ===========================================================================
# BLOCK 1: Secret key (used to sign the login cookie so nobody can fake it)
# WHY: Flask "sessions" remember who is logged in. The cookie is signed with this key.
# HOW: Use the SECRET_KEY environment variable if set; otherwise create a random key once
#      and save it in secret_key.txt (so you stay logged in after restarting the app).
# NEVER upload secret_key.txt or database.db to GitHub (they are in .gitignore).
# ===========================================================================
def load_secret_key():
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    path = os.path.join(BASE_DIR, "secret_key.txt")
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    key = secrets.token_hex(32)
    with open(path, "w") as f:
        f.write(key)
    return key


app.secret_key = load_secret_key()
app.config["SESSION_COOKIE_HTTPONLY"] = True      # JavaScript cannot read the cookie
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"     # blocks most cross-site attacks


# ===========================================================================
# BLOCK 2: Database (SQLite = one simple file, no installation needed)
# Tables: users (accounts) and predictions (history of recommendations)
# ===========================================================================
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row      # lets us read columns by name: row["email"]
    return g.db


@app.teardown_appcontext
def close_db(error):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(DB_PATH)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            name          TEXT NOT NULL,
            email         TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL REFERENCES users(id),
            region      TEXT NOT NULL,
            crop        TEXT NOT NULL,
            confidence  REAL NOT NULL,
            inputs_json TEXT NOT NULL,
            created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    db.commit()
    db.close()


init_db()


# ===========================================================================
# BLOCK 3: Login helpers and CSRF protection
# CSRF = a trick where another website makes your browser send a form to our site.
# Defence: every form carries a secret token that only our own pages know.
# ===========================================================================
@app.before_request
def load_user_and_check_csrf():
    if request.endpoint == "static":
        return
    g.user = None
    user_id = session.get("user_id")
    if user_id is not None:
        g.user = get_db().execute(
            "SELECT id, name, email FROM users WHERE id = ?", (user_id,)).fetchone()
        if g.user is None:                 # account no longer exists
            session.clear()
    if request.method == "POST":
        expected = session.get("csrf_token", "")
        received = request.form.get("csrf_token", "")
        if not expected or not hmac.compare_digest(expected.encode(), received.encode()):
            abort(400)


@app.context_processor
def inject_template_helpers():
    def csrf_token():
        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_hex(16)
        return session["csrf_token"]
    crop_names = {key: guide["name"] for key, guide in CROPS.items()}
    return {"csrf_token": csrf_token, "crop_names": crop_names}


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if g.user is None:
            flash("Please log in to continue.", "info")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped_view


@app.errorhandler(400)
def bad_request(e):
    return render_template("error.html", title="Session expired",
                           message="Your form session expired. Go back, refresh the page and try again."), 400


@app.errorhandler(404)
def not_found(e):
    return render_template("error.html", title="Page not found",
                           message="We could not find that page."), 404


# ===========================================================================
# BLOCK 4: Account pages
# Passwords are NEVER stored as text. generate_password_hash() stores a one-way scrambled
# version; check_password_hash() compares a typed password with it.
# ===========================================================================
EMAIL_PATTERN = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


@app.route("/register", methods=["GET", "POST"])
def register():
    if g.user:
        return redirect(url_for("home"))
    name, email, error = "", "", None
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if len(name) < 2:
            error = "Please enter your name."
        elif not EMAIL_PATTERN.fullmatch(email):
            error = "Please enter a valid email address."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        elif password != confirm:
            error = "The two passwords do not match."

        if error is None:
            try:
                db = get_db()
                db.execute("INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                           (name, email, generate_password_hash(password)))
                db.commit()
            except sqlite3.IntegrityError:
                error = "An account with this email already exists. Please log in."
            else:
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))
    return render_template("register.html", name=name, email=email, error=error)


@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("home"))
    email, error = "", None
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if user is None or not check_password_hash(user["password_hash"], password):
            error = "Incorrect email or password."      # same message for both, on purpose
        else:
            session.clear()                              # start a fresh session
            session["user_id"] = user["id"]
            flash(f"Welcome back, {user['name']}.", "success")
            return redirect(url_for("home"))
    return render_template("login.html", email=email, error=error)


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ===========================================================================
# BLOCK 5: Model + crop recommendation (same logic as before)
# ===========================================================================
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
    raise SystemExit("Model files not found. Please run:  python train_model.py   first.")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

with open(os.path.join(BASE_DIR, "model", "district_index.pkl"), "rb") as f:
    INDEX = pickle.load(f)

FEATURES = [
    {"name": "N",           "label": "Nitrogen (N)",   "unit": "kg/ha", "min": 0,   "max": 250},
    {"name": "P",           "label": "Phosphorus (P)", "unit": "kg/ha", "min": 0,   "max": 250},
    {"name": "K",           "label": "Potassium (K)",  "unit": "kg/ha", "min": 0,   "max": 250},
    {"name": "temperature", "label": "Temperature",    "unit": "°C",    "min": -20, "max": 45},
    {"name": "humidity",    "label": "Humidity",       "unit": "%",     "min": 10,  "max": 100},
    {"name": "ph",          "label": "Soil pH",        "unit": "",      "min": 3.5, "max": 9.9},
    {"name": "rainfall",    "label": "Season rainfall", "unit": "mm",   "min": 0,   "max": 5000},
]

def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")

# State baselines come from the dataset (average of each state). Used for blank boxes.
REGION_BASELINES = {"default": {"name": "All India (average)", **INDEX["state_baseline"]["All India"]}}
STATE_OF = {"default": None}
for _state in sorted(k for k in INDEX["state_baseline"] if k != "All India"):
    REGION_BASELINES[slug(_state)] = {"name": _state, **INDEX["state_baseline"][_state]}
    STATE_OF[slug(_state)] = _state

# Crop label in the data -> key of the growing guide (crop_guides.py). Crops without a guide show no guide link.
GUIDE_KEY = {"Rice": "rice", "Maize": "maize", "Ragi": "ragi", "Jowar": "jowar", "Bajra": "bajra", "Gram": "chickpea", "Arhar/Tur": "pigeonpeas",
             "Moth": "mothbeans", "Moong(Green Gram)": "mungbean", "Urad": "blackgram", "Masoor": "lentil", "Rajmash Kholar": "kidneybeans",
             "Groundnut": "groundnut", "Soyabean": "soybean", "Sunflower": "sunflower", "Cotton(lint)": "cotton", "Jute": "jute",
             "Sugarcane": "sugarcane", "Banana": "banana", "Mango": "mango", "Orange": "orange", "Papaya": "papaya", "Onion": "onion",
             "Tomato": "tomato", "Arcanut (Processed)": "arecanut", "Coconut": "coconut", "Coffee": "coffee"}


# ---------------------------------------------------------------------------
# District ranking: where is a crop best grown?  score (0-100) = 60 % local record + 40 % climate fit
#   local record = how often the crop was the main crop of the district (relative to the best district)
#   climate fit  = how close the district's average temperature, humidity, pH and rainfall are to the crop's usual values
# ---------------------------------------------------------------------------
def climate_fit(crop, dist):
    prof = INDEX["crop_profile"].get(crop)
    if not prof:
        return 0.0
    vals = {"temperature": dist["temperature"], "humidity": dist["humidity"], "ph": dist["ph"], "rainfall": np.log1p(dist["rainfall"])}
    z2 = [((vals[k] - prof[k][0]) / prof[k][1]) ** 2 for k in vals]
    return float(np.exp(-0.5 * np.mean(z2)))


def best_districts(state, crop, limit=5):
    cands = [(k, v) for k, v in INDEX["dist"].items() if state is None or k[0] == state]
    shares = {k: v["crops"].get(crop, 0) / v["n"] for k, v in cands}
    top = max(shares.values()) if shares else 0
    rows = []
    for (st, dn), v in cands:
        hist = shares[(st, dn)] / top if top else 0.0
        fit = climate_fit(crop, v)
        rows.append({"state": st, "district": dn, "score": round(100 * (0.6 * hist + 0.4 * fit)), "record": round(100 * shares[(st, dn)]),
                     "season": v["season"].get(crop, "-"), "temperature": v["temperature"], "rainfall": round(v["rainfall"]), "ph": v["ph"],
                     "has_record": shares[(st, dn)] > 0})
    rows.sort(key=lambda r: (-r["score"], r["district"]))
    return rows[:limit]


def district_crops(state, district, limit=8):
    v = INDEX["dist"].get((state, district))
    if not v:
        return []
    total = sum(v["crops"].values())
    return [{"crop": c, "percent": round(100 * n / total), "season": v["season"].get(c, "-"), "fit": round(100 * climate_fit(c, v))}
            for c, n in sorted(v["crops"].items(), key=lambda kv: -kv[1])[:limit]]



def level(value, low_limit, high_limit):
    if value < low_limit:
        return "Low"
    if value > high_limit:
        return "High"
    return "Medium"


def analyse_soil(v):
    """Turn N, P, K, pH numbers into simple words with one tip each."""
    cards = []
    n = level(v["N"], 40, 90)
    cards.append({"title": "Nitrogen (N)", "level": n, "tip": {
        "Low": "Soil is low in nitrogen. Add compost, farmyard manure or a nitrogen fertiliser like urea.",
        "Medium": "Nitrogen is at a fair level for most crops.",
        "High": "Nitrogen is high. Avoid extra nitrogen fertiliser to prevent leafy growth with fewer fruits.",
    }[n]})
    p = level(v["P"], 30, 70)
    cards.append({"title": "Phosphorus (P)", "level": p, "tip": {
        "Low": "Phosphorus is low. Add bone meal or single super phosphate to help roots and flowering.",
        "Medium": "Phosphorus is at a fair level.",
        "High": "Phosphorus is high. No extra phosphorus is needed this season.",
    }[p]})
    k = level(v["K"], 30, 80)
    cards.append({"title": "Potassium (K)", "level": k, "tip": {
        "Low": "Potassium is low. Add muriate of potash or wood ash to improve crop strength and quality.",
        "Medium": "Potassium is at a fair level.",
        "High": "Potassium is high. No extra potassium is needed.",
    }[k]})
    ph = v["ph"]
    if ph < 5.5:
        ph_level, ph_tip = "Strongly acidic", "Add agricultural lime to raise the pH. Acidic soil blocks nutrient uptake."
    elif ph < 6.5:
        ph_level, ph_tip = "Slightly acidic", "Good for many crops (coffee, rice, coconut). Light liming may help sensitive crops."
    elif ph <= 7.5:
        ph_level, ph_tip = "Neutral", "Ideal range. Most nutrients are easily available to plants."
    else:
        ph_level, ph_tip = "Alkaline", "Add gypsum, sulphur or organic matter to lower the pH."
    cards.append({"title": "Soil pH", "level": ph_level, "tip": ph_tip})
    return cards


@app.route("/recommend")
@login_required
def recommend():
    return render_template("recommend.html", regions=REGION_BASELINES, features=FEATURES,
                           form={}, error=None)


def show_error(message, region_key):
    return render_template("recommend.html", regions=REGION_BASELINES, features=FEATURES,
                           form=request.form, error=message, selected_region=region_key)


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if request.method == "GET":
        return redirect(url_for("recommend"))

    region_key = request.form.get("region", "default")
    if region_key not in REGION_BASELINES:
        region_key = "default"
    baseline = REGION_BASELINES[region_key]

    values, used_inputs = [], []
    for feature in FEATURES:
        name = feature["name"]
        raw = request.form.get(name, "").strip()
        if raw == "":
            value, source = float(baseline[name]), "Fallback"
        else:
            try:
                value = float(raw)
            except ValueError:
                return show_error(f"{feature['label']} must be a number.", region_key)
            if not (feature["min"] <= value <= feature["max"]):
                return show_error(
                    f"{feature['label']} should be between {feature['min']} and {feature['max']}.",
                    region_key)
            source = "You entered"
        values.append(value)
        used_inputs.append({"label": feature["label"], "unit": feature["unit"],
                            "value": round(value, 2), "source": source})

    scaled_input = scaler.transform(np.array(values).reshape(1, -1))
    probabilities = model.predict_proba(scaled_input)[0]
    best = np.argsort(probabilities)[::-1][:3]
    top3 = [{"label": str(model.classes_[i]), "key": GUIDE_KEY.get(str(model.classes_[i]), ""), "crop": str(model.classes_[i]),
             "percent": round(float(probabilities[i]) * 100, 1)} for i in best]
    state = STATE_OF.get(region_key)
    for item in top3:
        item["districts"] = best_districts(state, item["label"], 5 if item is top3[0] else 3)

    # Save to this user's history
    db = get_db()
    db.execute(
        "INSERT INTO predictions (user_id, region, crop, confidence, inputs_json) VALUES (?, ?, ?, ?, ?)",
        (g.user["id"], baseline["name"], top3[0]["key"] or top3[0]["label"], top3[0]["percent"], json.dumps(used_inputs)))
    db.commit()

    soil_values = {f["name"]: v for f, v in zip(FEATURES, values)}
    return render_template(
        "result.html",
        crop=top3[0]["crop"], crop_key=top3[0]["key"], confidence=top3[0]["percent"], state=state,
        top3=top3, region_name=baseline["name"], inputs=used_inputs,
        fallback_count=sum(1 for i in used_inputs if i["source"] == "Fallback"),
        soil_cards=analyse_soil(soil_values), has_guide=top3[0]["key"] in CROPS, where=top3[0]["districts"],
    )


# ===========================================================================
# BLOCK 5b: District explorer (state -> best districts for a crop, or crops of a district)
# ===========================================================================
@app.route("/districts")
@login_required
def districts():
    states = sorted({k[0] for k in INDEX["dist"]})
    state = request.args.get("state", "")
    crop = request.args.get("crop", "")
    district = request.args.get("district", "")
    state_arg = state if state in states else None
    ranking = crop_list = None
    if crop in INDEX["crops"]:
        ranking = best_districts(state_arg, crop, 15)
    elif district and state_arg:
        crop_list = district_crops(state_arg, district)
    by_state = {st: sorted(dn for (s2, dn) in INDEX["dist"] if s2 == st) for st in states}
    return render_template("districts.html", states=states, crops=INDEX["crops"], by_state=by_state, state=state, crop=crop,
                           district=district, ranking=ranking, crop_list=crop_list, guide_key=GUIDE_KEY)


# ===========================================================================
# BLOCK 6: Home and history
# ===========================================================================
def load_history(limit):
    rows = get_db().execute(
        "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (g.user["id"], limit)).fetchall()
    return [{"id": r["id"], "region": r["region"], "crop": r["crop"], "crop_title": r["crop"].title(),
             "confidence": r["confidence"], "created_at": r["created_at"],
             "inputs": json.loads(r["inputs_json"])} for r in rows]


@app.route("/")
@login_required
def home():
    # Numbers for the dashboard cards (all for the logged-in user only)
    db = get_db()
    total = db.execute("SELECT COUNT(*) FROM predictions WHERE user_id = ?",
                       (g.user["id"],)).fetchone()[0]
    stats = {"total": total, "top_crop": None, "avg_conf": None, "last_region": None}
    if total:
        top = db.execute(
            "SELECT crop, COUNT(*) AS n FROM predictions WHERE user_id = ? "
            "GROUP BY crop ORDER BY n DESC, MAX(created_at) DESC LIMIT 1", (g.user["id"],)).fetchone()
        stats["top_crop"] = CROPS[top["crop"]]["name"] if top["crop"] in CROPS else top["crop"].title()
        stats["avg_conf"] = round(db.execute(
            "SELECT AVG(confidence) FROM predictions WHERE user_id = ?", (g.user["id"],)).fetchone()[0])
        stats["last_region"] = db.execute(
            "SELECT region FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT 1",
            (g.user["id"],)).fetchone()[0]
    return render_template("home.html", recent=load_history(5), crop_count=len(CROPS),
                           stats=stats, problem_count=len(NUTRIENTS) + len(PESTS))


@app.route("/history")
@login_required
def history():
    return render_template("history.html", items=load_history(100))


@app.route("/history/<int:prediction_id>/delete", methods=["POST"])
@login_required
def delete_history(prediction_id):
    db = get_db()
    # "AND user_id = ?" makes sure nobody can delete another user's record
    db.execute("DELETE FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, g.user["id"]))
    db.commit()
    flash("Record deleted.", "info")
    return redirect(url_for("history"))


# ===========================================================================
# BLOCK 7: Search helper (used by the 3 information pages)
# HOW: Split the search text into words (ignoring filler words like 'leaves').
#      Items that match ALL words are shown; if none do, items matching SOME words are shown.
# ===========================================================================
STOP_WORDS = {"the", "a", "an", "and", "of", "on", "in", "my", "is", "are", "it", "with", "for",
              "leaf", "leaves", "plant", "plants", "crop", "crops", "problem", "disease", "diseases"}


def word_in_text(word, text):
    """True if some word in the text STARTS with the typed word ('tur' matches 'tur dal' but not 'cultural').
    A plural like 'mites' also tries 'mite'."""
    candidates = [word]
    if word.endswith("s") and len(word) > 3:
        candidates.append(word[:-1])
    for c in candidates:
        # very short words (3 letters or fewer) must match a whole word: 'tur' should not match 'turn'
        pattern = r"\b" + re.escape(c) + (r"\b" if len(c) <= 3 else "")
        if re.search(pattern, text):
            return True
    return False


def search_items(items, query, text_of):
    words = [w for w in re.split(r"\W+", query.lower()) if w and w not in STOP_WORDS]
    if not words:
        # Nothing useful typed. If the person typed only filler words, show everything.
        return list(items)
    scored = []
    for item in items:
        haystack = text_of(item).lower()
        score = sum(1 for w in words if word_in_text(w, haystack))
        if score:
            scored.append((score, item))
    scored.sort(key=lambda pair: -pair[0])        # Python sort is stable, so ties keep order
    full_matches = [item for score, item in scored if score == len(words)]
    # If some items match EVERY word, show only those. Otherwise show the partial matches.
    return full_matches if full_matches else [item for _, item in scored]


def crop_search_text(key):
    guide = CROPS[key]
    return " ".join([key, guide["name"]] + guide["aliases"])


def crops_text(keys):
    return " ".join(crop_search_text(k) for k in keys)


def exact_names(key):
    """All names a crop answers to, e.g. 'Bengal Gram (Chickpea)' -> 'bengal gram', 'chickpea'."""
    guide = CROPS[key]
    full = guide["name"].lower()
    names = {key, full, re.sub(r"\s*\(.*?\)", "", full).strip()}
    names.update(re.findall(r"\((.*?)\)", full))
    names.update(a.lower() for a in guide["aliases"])
    return names


# ===========================================================================
# BLOCK 8: Crop guide pages
# ===========================================================================
@app.route("/crops")
@login_required
def crops():
    query = request.args.get("q", "").strip()
    if query:
        q = query.lower()
        for key, guide in CROPS.items():
            if q in exact_names(key):                         # exact match: open it directly
                return redirect(url_for("crop_detail", key=key))
    keys = search_items(list(CROPS), query, crop_search_text)
    results = [(k, CROPS[k]) for k in keys]
    return render_template("crops.html", query=query, results=results, total=len(CROPS),
                           all_names=sorted(g_["name"] for g_ in CROPS.values()))


@app.route("/crops/<key>")
@login_required
def crop_detail(key):
    guide = CROPS.get(key)
    if guide is None:
        abort(404)
    related_pests = sum(1 for p in PESTS if key in p["crops"])
    related_nutrients = sum(1 for n in NUTRIENTS if key in n["crops"])
    return render_template("crop_detail.html", key=key, guide=guide,
                           related_pests=related_pests, related_nutrients=related_nutrients)


# ===========================================================================
# BLOCK 9: Nutrient deficiency and pest/disease pages
# Optional ?crop=<key> filters to one crop (used by links on the crop guide page).
# ===========================================================================
def filter_by_crop(items, crop_key):
    if crop_key and crop_key in CROPS:
        return [i for i in items if crop_key in i["crops"]]
    return items


@app.route("/nutrients")
@login_required
def nutrients():
    query = request.args.get("q", "").strip()
    crop_key = request.args.get("crop", "").strip()
    items = filter_by_crop(NUTRIENTS, crop_key)
    items = search_items(items, query, lambda n: " ".join(
        [n["name"], n["symbol"], n["symptoms"], n["keywords"], n["group"], crops_text(n["crops"])]))
    return render_template("nutrients.html", query=query, items=items,
                           crop_key=crop_key if crop_key in CROPS else "")


@app.route("/pests")
@login_required
def pests():
    query = request.args.get("q", "").strip()
    crop_key = request.args.get("crop", "").strip()
    items = filter_by_crop(PESTS, crop_key)
    items = search_items(items, query, lambda p: " ".join(
        [p["name"], p["type"], p["symptoms"], p["keywords"], crops_text(p["crops"])]))
    return render_template("pests.html", query=query, items=items,
                           crop_key=crop_key if crop_key in CROPS else "")


if __name__ == "__main__":
    app.run(debug=True)
