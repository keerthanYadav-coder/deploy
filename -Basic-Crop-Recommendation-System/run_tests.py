"""run_tests.py - tests for the district-based crop recommendation web app.   Usage: python run_tests.py"""
import os, sys, json, time, tempfile, sqlite3
os.environ["CROP_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import app as A

T = []
def case(tid, desc):
    def deco(fn): T.append((tid, desc, fn)); return fn
    return deco
def client():
    c = A.app.test_client()
    with c.session_transaction() as s: s["csrf_token"] = "tok"
    return c
def post(c, url, **d):
    with c.session_transaction() as s: s["csrf_token"] = "tok"
    d["csrf_token"] = "tok"; return c.post(url, data=d)
def login(c, e="u@test.com"):
    post(c, "/register", name="Test User", email=e, password="secret1", confirm="secret1"); return post(c, "/login", email=e, password="secret1")
KA = A.slug("Karnataka")
FULL = dict(region=KA, N="80", P="48", K="40", temperature="26", humidity="80", ph="6.4", rainfall="900")

@case("U1", "model has 37 crops and 7 features")
def _(): assert len(A.model.classes_) == 37 and A.model.n_features_in_ == 7; return f"{len(A.model.classes_)} crops"
@case("U2", "probabilities add up to 1")
def _(): p = A.model.predict_proba(A.scaler.transform(np.array([[80, 48, 40, 26, 80, 6.4, 900]])))[0]; assert abs(p.sum() - 1) < 1e-9; return "sum = 1"
@case("U3", "dataset gives 34 states plus All India baseline")
def _(): assert len(A.REGION_BASELINES) == 35; return "35 options"
@case("U4", "best_districts returns ranked districts of the state only")
def _():
    r = A.best_districts("Karnataka", "Rice", 5); assert len(r) == 5 and all(x["state"] == "Karnataka" for x in r) and r[0]["score"] >= r[-1]["score"]; return r[0]["district"]
@case("U5", "district_crops lists crops of a district")
def _(): r = A.district_crops("Karnataka", "Dakshina Kannada"); assert r and r[0]["percent"] > 0; return r[0]["crop"]
@case("I1", "register, login and predict for a state")
def _(): c = client(); login(c); r = post(c, "/predict", **FULL); assert r.status_code == 200 and b"Where to grow it in Karnataka" in r.data; return "200 OK"
@case("I2", "prediction saved to history")
def _():
    c = client(); login(c, "i2@test.com"); post(c, "/predict", **FULL); h = c.get("/history").get_data(as_text=True); assert "Karnataka" in h; return "in history"
@case("I3", "districts page: crop ranking for a state")
def _(): c = client(); login(c, "i3@test.com"); r = c.get("/districts?state=Karnataka&crop=Rice"); assert r.status_code == 200 and b"Best districts for Rice" in r.data; return "200 OK"
@case("I4", "districts page: crops of a district")
def _(): c = client(); login(c, "i4@test.com"); r = c.get("/districts?state=Karnataka&district=Dakshina+Kannada"); assert b"Crops in Dakshina Kannada" in r.data; return "200 OK"
@case("F1", "protected page needs login")
def _(): r = A.app.test_client().get("/districts"); assert r.status_code == 302 and "/login" in r.location; return "redirect"
@case("F2", "post without CSRF token is refused")
def _(): r = A.app.test_client().post("/login", data={"email": "a@b.com", "password": "x"}); assert r.status_code == 400; return "400"
@case("F3", "value outside the allowed range is rejected")
def _(): c = client(); login(c, "f3@test.com"); r = post(c, "/predict", **dict(FULL, ph="12")); assert b"between 3.5 and 9.9" in r.data; return "message shown"
@case("F4", "blank boxes use the state average")
def _(): c = client(); login(c, "f4@test.com"); r = post(c, "/predict", region=KA, N="", P="", K="", temperature="", humidity="", ph="", rainfall=""); assert r.status_code == 200 and r.data.count(b"State average") >= 7; return "7 filled"
@case("F5", "crop guides, nutrient and pest pages still work")
def _():
    c = client(); login(c, "f5@test.com"); ok = all(c.get(u).status_code == 200 for u in ("/crops", "/crops/rice", "/nutrients", "/pests", "/")); assert ok; return "all 200"
@case("S1", "accuracy on unseen districts is stored")
def _(): m = A.INDEX["metrics"]; return f"with N,P,K top-1 {m['unseen_district_top1']*100:.1f}%, without N,P,K top-1 {m['without_NPK_unseen_top1']*100:.1f}%"
@case("S2", "average /predict time under 1 second")
def _():
    c = client(); login(c, "s2@test.com"); t = time.perf_counter()
    for _ in range(20): post(c, "/predict", **FULL)
    a = (time.perf_counter() - t) / 20; assert a < 1; return f"{a*1000:.0f} ms"

if __name__ == "__main__":
    bad = 0
    for tid, desc, fn in T:
        try: out, st = fn(), "Pass"
        except Exception as e: out, st = f"{type(e).__name__}: {e}", "FAIL"; bad += 1
        print(f"{tid:3} {st:4} {desc:58} | {out}")
    print(f"\n{len(T)-bad} passed, {bad} failed")
