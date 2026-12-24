# Crop Recommendation System (v5.1)

A Flask web application that recommends the most suitable crop from soil and weather values and then shows **which districts of the chosen state are best for growing that crop**. It also explains the soil in plain words and includes growing, nutrient-deficiency and pest-and-disease guides.

The model is trained on a district-level dataset that covers all of India: 34 states and union territories, 652 districts, 34,619 usable rows and 37 crops.

> Built as a Project-Based Learning project (course 1BCP308), Department of Computer Science & Engineering, Vivekananda College of Engineering & Technology (VCET), Puttur.

| At a glance | |
|---|---|
| Type | Web application (Flask + scikit-learn + SQLite) |
| Input | State, nitrogen, phosphorus, potassium, temperature, humidity, soil pH, season rainfall |
| Output | Best crop and top 3 with confidence, soil analysis, best districts in the state |
| Extras | Crop guide (32 crops), nutrient guide (12), pest and disease guide (39), user accounts, history |
| Language / version | Python 3.10 or newer (tested on 3.12) |

---

## Table of contents
1. [Features](#1-features)
2. [How it works](#2-how-it-works)
3. [Dataset](#3-dataset)
4. [Model and results](#4-model-and-results)
5. [Project structure](#5-project-structure)
6. [Getting started, step by step](#6-getting-started-step-by-step)
7. [First walkthrough of the application](#7-first-walkthrough-of-the-application)
8. [Using your own data (retraining), step by step](#8-using-your-own-data-retraining-step-by-step)
9. [Configuration](#9-configuration)
10. [Running the tests](#10-running-the-tests)
11. [Deploying on a server](#11-deploying-on-a-server)
12. [Publishing the project on GitHub](#12-publishing-the-project-on-github)
13. [Routes](#13-routes)
14. [Database](#14-database)
15. [Security](#15-security)
16. [Troubleshooting](#16-troubleshooting)
17. [FAQ](#17-faq)
18. [Limitations](#18-limitations)
19. [Future work](#19-future-work)
20. [Team](#20-team)

---

## 1. Features

| Area | Description |
|---|---|
| Crop recommendation | Random Forest classifier over 37 crops. Returns the best crop plus the top 3 with probabilities |
| State-wise district ranking | Top districts of the selected state for the recommended crop (and for the 2nd and 3rd matches) with a 0-100 score, main season, average temperature and season rainfall |
| District explorer | Choose a state and a crop to see ranked districts, or choose a district to see which crops do well there |
| Blank-input handling | Missing values are replaced by the state's average. The result page marks each value as "You entered" or "State average" |
| Soil analysis | Nitrogen, phosphorus and potassium are shown as Low / Medium / High, and pH as acidic / neutral / alkaline, each with a practical tip |
| Crop guide | 32 crops: season, soil, spacing, sowing, water, fertilizer, care, harvest and common problems. Searchable by name or local name (for example *ragi*, *tur*) |
| Nutrient guide | 12 deficiency entries with symptoms, cause, soil fix, foliar spray and organic option |
| Pest and disease guide | 39 entries with symptoms and farm, organic and chemical control. Searchable by pest, crop or symptom |
| Accounts and history | Registration, login and logout, a personal history of recommendations (users can delete only their own records) |
| Dashboard | Recommendation count, most recommended crop, average confidence, last state, quick actions and recent recommendations |

## 2. How it works

```
Browser (HTML / CSS / JavaScript)
          |
Flask application (app.py)
  - login and CSRF checks, input validation, state-average fallback
  - soil analysis rules, district ranking, guide search
          |
  +------------------+--------------------------+----------------------+
  | model/model.pkl  | model/district_index.pkl | SQLite (database.db) |
  | model/scaler.pkl | state averages, crop     | users, predictions   |
  | Random Forest    | profiles, district       |                      |
  |                  | history, metrics         |                      |
  +------------------+--------------------------+----------------------+
```

### 2.1 What happens when a user presses "Recommend crop"
1. The form values are read and each one is checked against its allowed range.
2. Every blank box is filled with the selected state's average from the dataset.
3. The seven values are scaled with the saved `StandardScaler`.
4. The Random Forest returns a probability for each of the 37 crops, and the three highest are kept.
5. For each of those crops the app ranks the districts of the selected state (or of all India if "All India" is chosen).
6. The soil analysis cards are built from N, P, K and pH.
7. The recommendation is saved in the user's history and the result page is shown.

### 2.2 District score (0-100)
For a crop in a district:

```
score = 100 x ( 0.6 x record  +  0.4 x climate_fit )
```

* `record` - the share of the district's records in which the crop was the main crop, divided by the best district's share in the selected scope. The best district therefore gets 1.0.
* `climate_fit` - `exp(-0.5 x mean(z^2))`, where `z` is the distance, measured in standard deviations, between the district's average temperature, humidity, soil pH and log(1 + rainfall) and the crop's usual values in the dataset.

The score is a ranking indicator that combines local history and climate match. It is **not** a yield forecast.

Example from the shipped model (Karnataka; N 80, P 48, K 40, temperature 26, humidity 80, pH 6.4, rainfall 900): the best crop is **Rice (about 99 %)** and the top districts are Udupi (89), Dakshina Kannada (87), Mysuru (78), Kodagu (75) and Uttara Kannada (73). Exact numbers can change if the model is retrained.

## 3. Dataset

File: `data/district_crop.csv` - 34,903 rows, 652 districts, 34 states and union territories, years 1997-2015, seasons Kharif, Rabi, Whole Year, Summer, Autumn and Winter.

| Column | Meaning |
|---|---|
| `state`, `district` | Location |
| `season`, `year` | Agricultural season and year of the record |
| `N`, `P`, `K` | Nitrogen, phosphorus and potassium in kg/ha. **Typical fertilizer doses of the crop, not measured soil values** (see [Limitations](#18-limitations)) |
| `temperature` | Mean temperature of the season (degrees C) |
| `humidity` | Mean relative humidity (%) |
| `ph` | Soil pH |
| `rainfall` | **Total rainfall of the season (mm)** |
| `label` | Main crop of that district, season and year (the crop with the largest area) |

The data has 63 crop labels. Crops with fewer than 50 rows (for example Cabbage or Carrot) are too rare to learn and are left out of training, which leaves **37 crops**. This threshold is the `MIN_ROWS` constant in `train_model.py`.

## 4. Model and results

* Algorithm: `RandomForestClassifier` (100 trees, `min_samples_leaf=5`, `class_weight="balanced_subsample"`, `random_state=42`) after a `StandardScaler`.
* Evaluation uses **districts the model has never seen**: 25 % of districts are held out as whole groups. A random split of rows would be misleading because the same district appears in many years.

| Test on unseen districts (8,934 rows) | Top-1 accuracy | Top-3 accuracy |
|---|---|---|
| All 7 inputs (N, P, K, temperature, humidity, pH, rainfall) | 98.0 % | 99.9 % |
| Only temperature, humidity, pH and rainfall | 52.4 % | 79.0 % |

**How to read these numbers.** Because N, P and K in the dataset are the typical fertilizer doses of each crop, they identify the crop almost directly, which is why the first row is so high. The second row shows how much the model learns from real climate and soil pH alone, and is the more realistic estimate of what to expect with real measured values. The figures are stored in `results/metrics.json` and are rewritten every time `train_model.py` runs.

## 5. Project structure

```
.
├── app.py                 Flask application: routes, validation, soil analysis, district ranking
├── train_model.py         Trains the model, builds the district index, writes accuracy metrics
├── crop_guides.py         Growing guides for 32 crops
├── problems.py            Nutrient-deficiency (12) and pest/disease (39) guides
├── run_tests.py           Automated tests (16 cases)
├── requirements.txt       Python dependencies
├── data/
│   └── district_crop.csv  Training data (34,903 rows)
├── model/
│   ├── model.pkl          Trained Random Forest
│   ├── scaler.pkl         Fitted StandardScaler
│   └── district_index.pkl State averages, crop climate profiles, district history, metrics
├── results/
│   └── metrics.json       Accuracy on unseen districts
├── templates/             Jinja2 pages: login, register, home, recommend, result, districts,
│                          crops, crop_detail, nutrients, pests, history, error, base
└── static/                style.css, script.js, auth.js, img/
```

`database.db` (SQLite) and `secret_key.txt` are created on the first run. Both are listed in `.gitignore` and must never be committed.

## 6. Getting started, step by step

### Step 0 - Check the prerequisites
You need Python 3.10 or newer and `pip`. Git is optional (you can download a ZIP instead).

```bash
python --version        # on Windows you can also try:  py --version
python -m pip --version
git --version           # optional
```

If `python` is not found, install it from https://www.python.org/downloads/ (on Windows tick **"Add python.exe to PATH"** in the installer) and open a new terminal.

### Step 1 - Get the code
With Git:
```bash
git clone <repository-url>
cd <repository-folder>
```
Without Git: download the repository as a ZIP from the green **Code** button on GitHub, extract it, and open a terminal inside the extracted folder (the one that contains `app.py`).

### Step 2 - Create a virtual environment
A virtual environment keeps this project's libraries separate from the rest of the computer.

| System | Create | Activate |
|---|---|---|
| Windows (PowerShell) | `python -m venv .venv` | `.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `python -m venv .venv` | `.venv\Scripts\activate.bat` |
| Linux / macOS | `python3 -m venv .venv` | `source .venv/bin/activate` |

When it is active, the prompt starts with `(.venv)`. If PowerShell refuses to run the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### Step 3 - Install the dependencies
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
Check that the pinned scikit-learn version was installed:
```bash
python -m pip show scikit-learn      # Version should be 1.9.1
```

### Step 4 - Check the model files
The repository ships with trained model files. Make sure these three exist:
```
model/model.pkl    model/scaler.pkl    model/district_index.pkl
```
If any is missing, or you want to rebuild them, run:
```bash
python train_model.py
```
It takes about a minute and prints the dataset size, the accuracy on unseen districts, and `saved model, scaler, district_index`.

### Step 5 - Start the application
```bash
python app.py
```
The terminal shows `Running on http://127.0.0.1:5000`. Leave this terminal open while you use the app.

### Step 6 - Open it in a browser
Go to **http://127.0.0.1:5000**. You will be sent to the login page.

### Step 7 - Stop the application
Press `Ctrl + C` in the terminal. To leave the virtual environment, run `deactivate`.

## 7. First walkthrough of the application

1. **Register.** Click *Register*. Enter a name, an e-mail and a password of at least 6 characters, type the password again to confirm, and submit. You are taken to the login page.
2. **Log in.** Enter the e-mail and password. The small eye button shows or hides the typed password. After login you see the dashboard (it is empty until you make a recommendation).
3. **Make a recommendation.** Open **Recommend** and fill the form with these sample values:

   | Field | Value |
   |---|---|
   | State | Karnataka |
   | Nitrogen (N) | 80 |
   | Phosphorus (P) | 48 |
   | Potassium (K) | 40 |
   | Temperature | 26 |
   | Humidity | 80 |
   | Soil pH | 6.4 |
   | Season rainfall | 900 |

   Press **Recommend crop**.
4. **Read the result.** The page shows, from top to bottom:
   * the best crop with the model confidence and a *How to grow* button (only for crops that have a guide),
   * the top 3 matches as bars,
   * **Where to grow it in Karnataka**: a ranked table of districts (open the "Also good" lists for the 2nd and 3rd crops),
   * the inputs used, each marked *You entered* or *State average*,
   * the soil analysis for N, P, K and pH with a tip for each.
5. **Try blank boxes.** Return to *Recommend*, choose a state and leave some or all boxes empty. The grey placeholder in each box shows the value that will be used.
6. **Explore districts.** Open **Districts**. In the first card choose a state (or *All India*) and a crop and press *Show districts*. In the second card choose a state and a district to see which crops are usually grown there.
7. **Read the guides.** Use **Crop guide**, **Nutrients** and **Pests**. Searching by local names (such as *ragi* or *tur*) and by symptoms (such as *yellow leaves*) works.
8. **Review history.** Open **History** to see earlier recommendations. Each record can be expanded, linked to its guide, or deleted.

How to read the district table:

| Column | Meaning |
|---|---|
| Score | 0-100 indicator (60 % local record + 40 % climate match) |
| Main crop in | Share of the district's records in which this crop was the main crop. "no local record" means the crop was never the main crop there and the score comes only from climate match |
| Main season | Season in which the crop is most often the main crop in that district |
| Avg temp, Season rain | The district's average temperature and rainfall in the dataset |

## 8. Using your own data (retraining), step by step

1. **Prepare a CSV** with exactly these column names (any order):
   `state, district, season, year, N, P, K, temperature, humidity, ph, rainfall, label`
   * `N, P, K, temperature, humidity, ph, rainfall` must be numbers with no blanks.
   * `rainfall` is the total of the season in mm; `temperature` and `humidity` are season averages.
   * `label` is the crop name. Use one spelling per crop (for example always `Rice`, never `rice` and `Paddy`).
   * Use the same state and district spelling in every row.
2. **Save it** as `data/district_crop.csv`, replacing the existing file (keep a copy of the original).
3. **Choose the minimum rows per crop** if needed by editing `MIN_ROWS` in `train_model.py` (default 50).
4. **Retrain:**
   ```bash
   python train_model.py
   ```
   Read the printed accuracy. `results/metrics.json` and the three files in `model/` are rewritten.
5. **Link guides to new crop names.** Open `app.py` and find the `GUIDE_KEY` dictionary. It maps a crop label in the data (for example `"Gram"`) to the key of its growing guide (`"chickpea"`). Add a line for every new label that has a guide in `crop_guides.py`. Labels without a guide still work; they simply show no *How to grow* button.
6. **Check the input ranges.** The allowed ranges shown on the form are the `FEATURES` list in `app.py`. Widen them if your data goes outside (for example higher rainfall).
7. **Run the tests and start the app:**
   ```bash
   python run_tests.py
   python app.py
   ```
   Two tests assume 37 crops and 35 state options (34 states plus *All India*); update those numbers in `run_tests.py` if your data has a different count.

To **add a growing guide** for a crop, add an entry to the `CROPS` dictionary in `crop_guides.py` following the layout of an existing entry, then add the matching line to `GUIDE_KEY` as in step 5.

## 9. Configuration

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | A random key created on the first run and saved to `secret_key.txt` | Signs the login cookie. Set it explicitly in production |
| `CROP_DB` | `database.db` next to `app.py` | Path of the SQLite database file |

Setting a variable for the current terminal session:

| System | Command |
|---|---|
| Windows PowerShell | `$env:SECRET_KEY = "a-long-random-string"` |
| Windows Command Prompt | `set SECRET_KEY=a-long-random-string` |
| Linux / macOS | `export SECRET_KEY="a-long-random-string"` |

To run on another port: `python -m flask --app app run --port 8000`.

## 10. Running the tests

```bash
python run_tests.py
```

The suite has 16 cases, run against a temporary database (your real data is never touched):

| Group | What is checked |
|---|---|
| Unit (U1-U5) | 37 crops and 7 features, probabilities add up to 1, 35 state options, district ranking stays inside the state, district crop list |
| Integration (I1-I4) | Register, login and predict; result saved in history; district explorer by crop; district explorer by district |
| Functional (F1-F5) | Protected pages redirect to login, missing CSRF token is refused, out-of-range values are rejected, blank boxes use the state average, old guides and dashboard still work |
| System (S1-S2) | Accuracy figures are stored; average prediction time is under 1 second |

Expected last line: `16 passed, 0 failed`.

## 11. Deploying on a server

`python app.py` runs Flask in debug mode, which is for development only. For a real deployment:

1. Set a fixed `SECRET_KEY` (see [Configuration](#9-configuration)).
2. Install a production server and start the app:
   ```bash
   # Linux / macOS
   python -m pip install gunicorn
   gunicorn --workers 2 --bind 0.0.0.0:8000 app:app

   # Windows
   python -m pip install waitress
   waitress-serve --listen=0.0.0.0:8000 app:app
   ```
3. Put a web server such as Nginx in front of it and enable HTTPS.
4. Keep `database.db` on persistent storage and back it up. The model files are loaded once at start-up, so restart the server after retraining.

## 12. Publishing the project on GitHub

1. Create an empty repository on GitHub (without README or licence, because the project already has a README).
2. In the project folder run:
   ```bash
   git init
   git add .
   git status             # confirm database.db and secret_key.txt are NOT listed
   git commit -m "Crop Recommendation System v5.1"
   git branch -M main
   git remote add origin <repository-url>
   git push -u origin main
   ```
3. The model file is about 30 MB, which is below GitHub's 100 MB file limit, so it can be committed normally.
4. If `secret_key.txt` or `database.db` were committed by mistake, remove them with `git rm --cached secret_key.txt database.db`, commit again, and change the secret key.
5. Add a `LICENSE` file before sharing the repository publicly.

## 13. Routes

| Route | Method | Login needed | Purpose |
|---|---|---|---|
| `/register`, `/login` | GET, POST | no | Create an account / sign in |
| `/logout` | POST | yes | Sign out |
| `/` | GET | yes | Dashboard |
| `/recommend` | GET | yes | Input form |
| `/predict` | POST | yes | Run the model, show the result, save to history |
| `/districts` | GET | yes | District explorer (`?state=`, `?crop=`, `?district=`) |
| `/history`, `/history/<id>/delete` | GET, POST | yes | History and delete |
| `/crops`, `/crops/<key>` | GET | yes | Crop guide list and detail |
| `/nutrients`, `/pests` | GET | yes | Searchable guides |

## 14. Database

SQLite, created automatically on the first run.

| Table | Columns |
|---|---|
| `users` | `id`, `name`, `email` (unique, lower-case), `password_hash`, `created_at` |
| `predictions` | `id`, `user_id` (foreign key to `users.id`), `region` (the selected state), `crop`, `confidence`, `inputs_json` (the seven values and whether each was entered or a state average), `created_at` |

## 15. Security

* Passwords are stored only as salted hashes (Werkzeug).
* Every form carries a CSRF token that is checked on every POST request.
* SQL queries use placeholders, and every history query is limited to the logged-in user.
* Login cookies are signed with the secret key and are `HttpOnly` and `SameSite`.
* All pages except login and registration require a logged-in user.
* There is no password-reset feature; see the FAQ.

## 16. Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'flask'` | Virtual environment not active, or dependencies not installed | Activate `.venv` (Step 2) and run `python -m pip install -r requirements.txt` |
| `Model files not found. Please run: python train_model.py first.` | `model/*.pkl` files missing | Run `python train_model.py` |
| `InconsistentVersionWarning` or an error while loading `model.pkl` | scikit-learn version differs from 1.9.1 | `python -m pip install scikit-learn==1.9.1`, or run `python train_model.py` to rebuild with your version |
| `Address already in use` / port 5000 busy | Another program uses the port (on macOS, AirPlay) | Run on another port: `python -m flask --app app run --port 8000` |
| "Session expired" page after pressing a button | Form security token is old (page left open for long, cookies blocked, or the server restarted) | Go back, refresh the page and try again; make sure cookies are enabled |
| Cannot activate the environment in PowerShell | Script execution is disabled | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Result shows no *How to grow* button | That crop has no entry in `crop_guides.py` | Add a guide and a `GUIDE_KEY` line (Section 8) |
| A district shows "no local record" | The crop was never the main crop there; the score is from climate match only | Expected behaviour |
| "should be between ... and ..." error | A value is outside the allowed range | Correct the value; remember rainfall is the season total in mm |
| Forgot the password | No reset feature | Register a new account, or delete `database.db` (this removes **all** users and history) |

## 17. FAQ

**Which rainfall value should I enter?** The total rainfall of the whole growing season in millimetres (for example about 900 mm for a Karnataka Kharif season), not a monthly figure.

**What if I do not know N, P, K or pH?** Leave the box empty. The state average is used and the result page says so. A real soil-test value gives a better answer.

**Why is the confidence so high?** The model has learned the typical N, P, K doses of each crop, so with all seven values it is very sure. See the accuracy table in Section 4 for the more realistic figure.

**Does a high district score mean a high yield?** No. It tells where the crop is commonly the main crop and where the climate and soil pH suit it. Yield and profit are not modelled.

**Can it recommend a crop that is not in the list?** No. It knows only the 37 trained crops.

**Does it work offline?** Yes, after installation. The only online item is the Google Fonts stylesheet in `templates/base.html`; the page falls back to a system font without internet.

## 18. Limitations

* **N, P, K are not measured soil values.** In the training data they are typical fertilizer doses of each crop. Real soil-test values (for example from Soil Health Card reports) are on a different scale, so treat the recommendation as guidance.
* The model knows 37 crops. Crops with very few records, or none, cannot be recommended.
* The label is the **main crop by area** of a district, season and year. It reflects what is commonly grown, not what gives the best income or yield.
* The district score mixes history and climate match; it is not a yield or profit forecast, and districts vary a lot inside a state.
* Rainfall must be entered as a season total, and temperature and humidity as season averages.
* The guides give general advice. Confirm fertilizer doses and pesticide use with the local Krishi Vigyan Kendra (KVK) or an agriculture officer.

## 19. Future work

* Replace the crop-dose N, P, K with measured district soil data (Soil Health Card) and retrain.
* Fetch live weather for the chosen district instead of manual entry.
* Add season selection, yield and market-price information, and fertilizer quantity advice.
* Kannada and other regional languages, and a mobile-friendly app.
* Collect farmer feedback to validate the recommendations.

## 20. Team

* Dishan
* H Sushanth Bhandary
* Keerthan D
* Naman U H

Guide: Prof. Mohan K, Department of Computer Science & Engineering, Vivekananda College of Engineering & Technology, Puttur.
