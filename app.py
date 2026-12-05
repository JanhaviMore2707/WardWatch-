"""WardWatch v2 - photo -> pothole detection -> severity -> multilingual complaint
-> tracking ID -> ward staff dashboard (map, charts, status updates)."""
import os, re, uuid, datetime, sqlite3, math, csv, io, random, smtplib, ssl
from email.message import EmailMessage
from flask import Flask, render_template, request, send_file, abort, Response, redirect, session
from PIL import Image, ImageOps, ImageDraw
import cv2

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "wardwatch-dev-key-change-me")
BASE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.join(BASE, "uploads"); os.makedirs(UP, exist_ok=True)
DB = os.path.join(BASE, "wardwatch_v2.db")
ALLOWED = {".jpg", ".jpeg", ".png"}
LEVELS = ("High", "Medium", "Low")
STATUSES = ("Pending", "Verified", "Repaired")

# ---------- Detection ----------
# 1st choice: model/best.pt via ultralytics (needs PyTorch).
# Fallback:   model/best.onnx via OpenCV (works when Windows blocks PyTorch, e.g. Smart App Control).
import numpy as np
MODEL = None; KIND = None
MP = os.path.join(BASE, "model", "best.pt")
OP = os.path.join(BASE, "model", "best.onnx")
if os.path.exists(MP):
    try:
        from ultralytics import YOLO
        MODEL = YOLO(MP); KIND = "pt"
    except Exception as e:
        print("PyTorch/ultralytics could not load (" + type(e).__name__ + "). Trying model/best.onnx instead.")
if MODEL is None and os.path.exists(OP):
    MODEL = cv2.dnn.readNetFromONNX(OP); KIND = "onnx"
print("Detector:", KIND or "none (no model found)")

def _decode(out, ratio, padx, pady, w, h, conf, iou=0.45):
    """Turn raw YOLOv8 ONNX output (1, 4+classes, anchors) into [(x1,y1,x2,y2,conf)] on the original image."""
    p = np.squeeze(out)
    if p.shape[0] < p.shape[1]: p = p.T                     # -> (anchors, 4+classes)
    scores = p[:, 4:].max(axis=1); keep = scores >= conf
    p, scores = p[keep], scores[keep]
    if len(p) == 0: return []
    cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    x1 = (cx - bw / 2 - padx) / ratio; y1 = (cy - bh / 2 - pady) / ratio
    boxes = [[float(a), float(b), float(c * 1.0 / ratio), float(d * 1.0 / ratio)] for a, b, c, d in zip(x1, y1, bw, bh)]
    idx = cv2.dnn.NMSBoxes(boxes, scores.tolist(), conf, iou)
    res = []
    for i in np.array(idx).flatten():
        x, y, bw_, bh_ = boxes[i]
        res.append((max(0, int(x)), max(0, int(y)), min(w - 1, int(x + bw_)), min(h - 1, int(y + bh_)), float(scores[i])))
    return res

def _detect_onnx(path, conf, size=640):
    img = path if isinstance(path, np.ndarray) else cv2.imread(path); h, w = img.shape[:2]
    r = min(size / w, size / h); nw, nh = int(round(w * r)), int(round(h * r))
    padx, pady = (size - nw) / 2, (size - nh) / 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[int(pady):int(pady) + nh, int(padx):int(padx) + nw] = cv2.resize(img, (nw, nh))
    MODEL.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True))
    return _decode(MODEL.forward(), r, int(padx), int(pady), w, h, conf)

def detect(path, conf=0.25):
    """Return list of (x1, y1, x2, y2, confidence). Lower conf = more sensitive."""
    if MODEL is None:
        return []
    if KIND == "onnx":
        return _detect_onnx(path, conf)
    r = MODEL(path, conf=conf, verbose=False)[0]
    return [(*map(int, b.xyxy[0].tolist()), float(b.conf[0])) for b in r.boxes]

def severity(boxes, w, h):
    """Rule-based rating from relative size and count (no real-world scale from one photo)."""
    if not boxes:
        return "Not detected", "No pothole detected by the model.", 0.0
    area = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2, _ in boxes) / (w * h)
    n = len(boxes)
    lvl = "High" if (area > 0.15 or n >= 4) else "Medium" if (area > 0.05 or n >= 2) else "Low"
    return lvl, f"{n} pothole(s) covering about {area:.0%} of the photo.", round(area * 100, 1)

# ---------- Helpers ----------
def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS reports(
        uid TEXT PRIMARY KEY, tid TEXT, location TEXT, lat REAL, lon REAL, ward TEXT,
        level TEXT, summary TEXT, text TEXT, lang TEXT, status TEXT DEFAULT 'Pending',
        created TEXT, demo INTEGER DEFAULT 0, repaired_at TEXT)""")
    if "repaired_at" not in [r[1] for r in c.execute("PRAGMA table_info(reports)")]:
        c.execute("ALTER TABLE reports ADD COLUMN repaired_at TEXT")   # upgrade older databases
    return c

def next_tid(c):
    """Tracking IDs never repeat, even after a report is deleted."""
    c.execute("CREATE TABLE IF NOT EXISTS counter(id INTEGER PRIMARY KEY CHECK(id=1), n INTEGER)")
    c.execute("INSERT OR IGNORE INTO counter VALUES(1, (SELECT IFNULL(MAX(CAST(SUBSTR(tid,4) AS INTEGER)),0) FROM reports))")
    c.execute("UPDATE counter SET n=n+1 WHERE id=1")
    return f"WW-{c.execute('SELECT n FROM counter').fetchone()[0]:04d}"

def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None

def gps_from(im):
    """Read GPS from the photo's EXIF (must be done BEFORE the image is re-saved)."""
    try:
        g = im.getexif().get_ifd(0x8825)
        if not g: return None, None
        f = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        return (f(g[2]) * (-1 if g[1] == "S" else 1), f(g[4]) * (-1 if g[3] == "W" else 1))
    except Exception:
        return None, None

def dist_m(a, b, c, d):
    """Haversine distance in metres."""
    p = math.pi / 180
    x = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 12742000 * math.asin(math.sqrt(x))

def nearby(lat, lon, radius=60):
    """Duplicate check: open reports within `radius` metres."""
    if lat is None or lon is None: return []
    rows = db().execute("SELECT tid,lat,lon,status,location FROM reports WHERE lat IS NOT NULL AND status!='Repaired'").fetchall()
    return [dict(r) for r in rows if dist_m(lat, lon, r["lat"], r["lon"]) <= radius]

# ---------- Complaint text in English, Hindi, Marathi ----------
LV = {"en": {"Low": "Low", "Medium": "Medium", "High": "High"},
      "hi": {"Low": "कम", "Medium": "मध्यम", "High": "गंभीर"},
      "mr": {"Low": "कमी", "Medium": "मध्यम", "High": "गंभीर"}}
PH = {"en": ("[location]", "[Ward office]", "[Low/Medium/High]"),
      "hi": ("[स्थान]", "[वार्ड कार्यालय]", "[कम/मध्यम/गंभीर]"),
      "mr": ("[ठिकाण]", "[वॉर्ड कार्यालय]", "[कमी/मध्यम/गंभीर]")}

def draft(lang, location, level, n, area, ward):
    d = datetime.date.today().strftime("%d-%m-%Y")
    loc, wd, lvph = PH[lang]
    loc = location or loc; wd = ward or wd; lv = LV[lang].get(level, lvph)
    if lang == "hi":
        s = f"फोटो में {n} गड्ढे दिख रहे हैं, जो चित्र के लगभग {area:.0f}% हिस्से में हैं। " if n else ""
        return (f"सेवा में,\nवार्ड अधिकारी, {wd}\n\nविषय: {loc} पर सड़क के गड्ढे की मरम्मत हेतु निवेदन\n\nमहोदय,\n\n"
                f"मैंने {d} को {loc} पर सड़क में गड्ढा देखा। {s}मेरे अनुसार इसकी गंभीरता {lv} है। "
                f"संलग्न फोटो में गड्ढा दिखाई दे रहा है।\n\nऐसे गड्ढों से वाहनों को नुकसान और दुर्घटनाएँ हो सकती हैं, "
                f"खासकर बरसात में। कृपया स्थल का निरीक्षण करके शीघ्र मरम्मत करवाएँ।\n\nधन्यवाद।\n\nभवदीय,\n[आपका नाम]\n[संपर्क]")
    if lang == "mr":
        s = f"फोटोमध्ये {n} खड्डे दिसत आहेत, जे चित्राच्या सुमारे {area:.0f}% भागात आहेत. " if n else ""
        return (f"प्रति,\nवॉर्ड अधिकारी, {wd}\n\nविषय: {loc} येथील रस्त्यावरील खड्डा दुरुस्त करण्याबाबत विनंती\n\nमहोदय,\n\n"
                f"मी {d} रोजी {loc} येथे रस्त्यावर खड्डा पाहिला. {s}माझ्या मते त्याची तीव्रता {lv} आहे. "
                f"जोडलेल्या फोटोमध्ये खड्डा दिसत आहे.\n\nअशा खड्ड्यांमुळे वाहनांचे नुकसान आणि अपघात होऊ शकतात, "
                f"विशेषतः पावसाळ्यात. कृपया जागेची पाहणी करून लवकरात लवकर दुरुस्ती करावी.\n\nधन्यवाद.\n\nआपला विश्वासू,\n[आपले नाव]\n[संपर्क]")
    s = f"The photo shows {n} pothole(s) covering about {area:.0f}% of the image. " if n else ""
    return (f"To,\nThe Ward Officer, {wd}\n\nSubject: Request for repair of road pothole at {loc}\n\nRespectfully,\n\n"
            f"I would like to report a pothole on the road at {loc}, observed on {d}. {s}I rate its severity as {lv}. "
            f"The attached photo shows the defect.\n\nPotholes like this can damage vehicles and cause accidents, "
            f"especially in the rainy season. I request you to inspect the spot and arrange repair at the earliest.\n\n"
            f"Thank you.\n\nYours faithfully,\n[Your name]\n[Contact]")

# ---------- Auto-email to the ward office (set SMTP_HOST, SMTP_USER, SMTP_PASS; optional SMTP_PORT, SMTP_FROM) ----------
def email_ready():
    return bool(os.environ.get("SMTP_HOST") and os.environ.get("SMTP_USER") and os.environ.get("SMTP_PASS"))

def send_complaint(to, tid, location, text, uid):
    """Email the complaint with the marked photo attached. Returns (ok, message)."""
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", to or ""):
        return False, "The ward office email address does not look valid."
    if not email_ready():
        return False, "Email sending is not set up on this server. Use the 'Open email' button instead."
    msg = EmailMessage()
    msg["Subject"] = f"Pothole complaint {tid} - {location or 'location not given'}"
    msg["From"] = os.environ.get("SMTP_FROM", os.environ["SMTP_USER"]); msg["To"] = to
    msg.set_content(text + f"\n\n(Tracking ID: {tid}. Sent via WardWatch. Photo attached.)")
    p = os.path.join(UP, uid + "_ann.jpg")
    if os.path.exists(p):
        msg.add_attachment(open(p, "rb").read(), maintype="image", subtype="jpeg", filename=f"{tid}.jpg")
    try:
        with smtplib.SMTP(os.environ["SMTP_HOST"], int(os.environ.get("SMTP_PORT", "587")), timeout=20) as sv:
            sv.starttls(context=ssl.create_default_context())
            sv.login(os.environ["SMTP_USER"], os.environ["SMTP_PASS"]); sv.send_message(msg)
        return True, f"Complaint emailed to {to}."
    except Exception as e:
        return False, f"Could not send the email ({type(e).__name__}). Use the 'Open email' button instead."

# ---------- Citizen routes ----------
@app.get("/")
def index():
    return render_template("index.html", model=MODEL is not None, deleted=request.args.get("deleted"))

@app.post("/analyze")
def analyze():
    f = request.files.get("photo")
    err = lambda m: (render_template("index.html", model=MODEL is not None, error=m), 400)
    if not f or os.path.splitext(f.filename or "")[1].lower() not in ALLOWED:
        return err("Please upload a .jpg or .png photo.")
    try:
        im = Image.open(f.stream)
        lat, lon = gps_from(im)                      # read EXIF GPS first
        im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return err("That file could not be read as an image.")
    uid = uuid.uuid4().hex
    src = os.path.join(UP, uid + ".jpg"); im.save(src, quality=92)
    img = cv2.imread(src); h, w = img.shape[:2]
    sens = num(request.form.get("conf"))
    boxes = detect(src, min(max(sens, 0.05), 0.9) if sens is not None else 0.25)
    for x1, y1, x2, y2, c in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(img, f"pothole {c:.0%}", (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(UP, uid + "_ann.jpg"), img)
    lvl, summary, area = severity(boxes, w, h)
    flat, flon = num(request.form.get("lat")), num(request.form.get("lon"))
    if flat is not None and flon is not None: lat, lon = flat, flon   # map pin overrides EXIF
    loc = request.form.get("location", "").strip() or (f"{lat:.5f}, {lon:.5f}" if lat is not None else "")
    ward = request.form.get("ward", "").strip()
    lang = request.form.get("lang", "en"); lang = lang if lang in LV else "en"
    r = dict(uid=uid, level=lvl, summary=summary, area=area, count=len(boxes), lat=lat, lon=lon,
             conf=round(sum(b[4] for b in boxes) / len(boxes) * 100) if boxes else 0,
             location=loc, ward=ward, ward_email=request.form.get("ward_email", "").strip(), lang=lang,
             text=draft(lang, loc, lvl, len(boxes), area, ward), dups=nearby(lat, lon))
    return render_template("review.html", r=r)

@app.post("/submit")
def submit():
    uid = request.form.get("uid", "")
    if not uid.isalnum() or not os.path.exists(os.path.join(UP, uid + "_ann.jpg")): abort(400)
    level = request.form.get("level", "Low"); level = level if level in LEVELS else "Low"
    text = request.form.get("text", "")
    with db() as c:
        row = c.execute("SELECT tid FROM reports WHERE uid=?", (uid,)).fetchone()
        if row: tid = row["tid"]
        else:
            tid = next_tid(c)
            c.execute("INSERT INTO reports(uid,tid,location,lat,lon,ward,level,summary,text,lang,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                      (uid, tid, request.form.get("location", ""), num(request.form.get("lat")), num(request.form.get("lon")),
                       request.form.get("ward", ""), level, request.form.get("summary", ""), text,
                       request.form.get("lang", "en"), datetime.datetime.now().strftime("%Y-%m-%d %H:%M")))
    mail_msg = None
    if request.form.get("ward_email", "").strip() and request.form.get("send_email") and not row:
        ok, mail_msg = send_complaint(request.form["ward_email"].strip(), tid, request.form.get("location", ""), text, uid)
    return render_template("done.html", tid=tid, uid=uid, text=text, location=request.form.get("location", ""),
                           ward_email=request.form.get("ward_email", ""), mail_msg=mail_msg)

@app.get("/letter/<tid>")
def letter(tid):
    r = db().execute("SELECT * FROM reports WHERE tid=?", (tid,)).fetchone()
    if not r: abort(404)
    return render_template("letter.html", r=r)

@app.get("/track")
def track():
    tid = request.args.get("tid", "").strip().upper()
    r = db().execute("SELECT * FROM reports WHERE tid=?", (tid,)).fetchone() if tid else None
    return render_template("track.html", tid=tid, r=r, statuses=STATUSES)

@app.post("/delete/<uid>")
def delete(uid):
    """Deletion policy: the user can remove photo, files and the report."""
    if uid.isalnum():
        for s in (".jpg", "_ann.jpg"):
            p = os.path.join(UP, uid + s)
            if os.path.exists(p): os.remove(p)
        with db() as c: c.execute("DELETE FROM reports WHERE uid=?", (uid,))
    return redirect("/?deleted=1")

# ---------- Video detection: upload a dashcam / phone video, check about 2 frames per second ----------
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

@app.get("/video")
def video():
    return render_template("video.html", model=MODEL is not None)

@app.post("/video")
def video_analyze():
    f = request.files.get("video")
    if not f or os.path.splitext(f.filename or "")[1].lower() not in VIDEO_EXT:
        return render_template("video.html", model=MODEL is not None, error="Please upload an .mp4, .mov, .avi, .mkv or .webm video."), 400
    uid = uuid.uuid4().hex; vp = os.path.join(UP, f"video_{uid}.tmp")
    f.save(vp)
    conf = num(request.form.get("conf")); conf = min(max(conf, 0.05), 0.9) if conf is not None else 0.25
    try:
        cap = cv2.VideoCapture(vp)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25; total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(int(fps // 2), 1)
        if total: step = max(step, total // 40)      # spread at most ~40 checks across the whole video
        results, i, checked = [], 0, 0
        while checked < 40:                          # hard limit: keeps analysis to well under a minute
            if not cap.grab(): break                 # grab() skips a frame cheaply (no decoding to image)
            if i % step == 0:
                ok, frame = cap.retrieve()
                if not ok: break
                checked += 1
                boxes = detect(frame, conf)          # frame is passed directly, no temp file
                if boxes: results.append((frame, boxes, i / fps))
            i += 1
        cap.release()
    finally:
        for p in (vp, os.path.join(UP, f"video_{uid}_t.jpg")):
            if os.path.exists(p): os.remove(p)
    results.sort(key=lambda r: (-len(r[1]), -max(b[4] for b in r[1])))
    shots = []
    for n, (frame, boxes, t) in enumerate(results[:6]):          # keep the 6 best frames
        for x1, y1, x2, y2, c in boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, f"pothole {c:.0%}", (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        name = f"video_{uid}_{n}.jpg"; cv2.imwrite(os.path.join(UP, name), frame)
        shots.append(dict(name=name, t=round(t, 1), n=len(boxes)))
    summary = dict(checked=checked, hit=len(results), seconds=round(total / fps) if total else 0,
                   max_in_frame=max((len(r[1]) for r in results), default=0),
                   pct=round(100 * len(results) / checked) if checked else 0)
    return render_template("video.html", model=MODEL is not None, shots=shots, summary=summary)

@app.get("/vframe/<name>")
def vframe(name):
    if not re.fullmatch(r"video_[0-9a-f]{32}_\d\.jpg", name) or not os.path.exists(os.path.join(UP, name)): abort(404)
    return send_file(os.path.join(UP, name))

@app.get("/sw.js")
def sw():
    return send_file(os.path.join(BASE, "static", "sw.js"), mimetype="application/javascript")

@app.get("/offline")
def offline():
    return render_template("offline.html")

@app.get("/img/<uid>")
def img(uid):
    p = os.path.join(UP, uid + "_ann.jpg")
    if not uid.isalnum() or not os.path.exists(p): abort(404)
    return send_file(p)

@app.get("/orig/<uid>")
def orig(uid):
    p = os.path.join(UP, uid + ".jpg")
    if not uid.isalnum() or not os.path.exists(p): abort(404)
    return send_file(p)

# ---------- Ward staff routes (password: set STAFF_PASS env var, default ward123) ----------
def staff_ok():
    return session.get("staff") is True

def need_login():
    return redirect("/staff/login")

@app.route("/staff/login", methods=["GET", "POST"])
def staff_login():
    err = None
    if request.method == "POST":
        if request.form.get("password", "") == os.environ.get("STAFF_PASS", "ward123"):
            session["staff"] = True
            return redirect("/staff")
        err = "Wrong password. Try again."
    return render_template("login.html", error=err)

@app.get("/staff/logout")
def staff_logout():
    session.pop("staff", None)
    return redirect("/")

@app.get("/staff")
def staff():
    if not staff_ok(): return need_login()
    rows = [dict(r) for r in db().execute("SELECT * FROM reports").fetchall()]
    rows.sort(key=lambda r: r["created"], reverse=True)
    rows.sort(key=lambda r: LEVELS.index(r["level"]) if r["level"] in LEVELS else 3)
    sev = {k: sum(r["level"] == k for r in rows) for k in LEVELS}
    stat = {k: sum(r["status"] == k for r in rows) for k in STATUSES}
    days = {}
    for r in rows: days[r["created"][:10]] = days.get(r["created"][:10], 0) + 1
    pts = [dict(tid=r["tid"], uid=r["uid"], lat=r["lat"], lon=r["lon"], level=r["level"], status=r["status"],
                location=r["location"]) for r in rows if r["lat"] is not None]
    return render_template("staff.html", rows=rows, sev=sev, stat=stat, days=dict(sorted(days.items())),
                           pts=pts, statuses=STATUSES, hotspots=hotspots(rows), avg_days=avg_repair_days(rows))

def hotspots(rows, radius=150, top=5):
    """Group open reports lying within `radius` m of each other; rank groups by weighted score."""
    W = {"High": 3, "Medium": 2, "Low": 1}
    open_ = [r for r in rows if r["lat"] is not None and r["status"] != "Repaired"]
    groups = []
    for r in open_:
        for g in groups:
            if dist_m(r["lat"], r["lon"], g["lat"], g["lon"]) <= radius:
                g["items"].append(r); n = len(g["items"])
                g["lat"] += (r["lat"] - g["lat"]) / n; g["lon"] += (r["lon"] - g["lon"]) / n   # running centre
                break
        else:
            groups.append(dict(lat=r["lat"], lon=r["lon"], items=[r]))
    out = []
    for g in groups:
        names = [i["location"] for i in g["items"] if i["location"]]
        out.append(dict(name=max(set(names), key=names.count) if names else "Unnamed spot", lat=g["lat"], lon=g["lon"],
                        count=len(g["items"]), score=sum(W.get(i["level"], 1) for i in g["items"]),
                        high=sum(i["level"] == "High" for i in g["items"])))
    return sorted(out, key=lambda x: (-x["score"], -x["count"]))[:top]

def avg_repair_days(rows):
    """Average days from filing to repair, over repaired reports that have a timestamp."""
    fmt, d = "%Y-%m-%d %H:%M", []
    for r in rows:
        if r["status"] == "Repaired" and r.get("repaired_at"):
            d.append((datetime.datetime.strptime(r["repaired_at"], fmt) - datetime.datetime.strptime(r["created"], fmt)).total_seconds() / 86400)
    return round(sum(d) / len(d), 1) if d else None

@app.post("/staff/status")
def staff_status():
    if not staff_ok(): return need_login()
    if request.form.get("status") in STATUSES:
        st = request.form["status"]
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M") if st == "Repaired" else None
        with db() as c: c.execute("UPDATE reports SET status=?, repaired_at=? WHERE uid=?", (st, stamp, request.form.get("uid", "")))
    return redirect("/staff")

@app.get("/staff/export.csv")
def export():
    if not staff_ok(): return need_login()
    out = io.StringIO(); w = csv.writer(out)
    w.writerow(["tracking_id", "created", "location", "lat", "lon", "ward", "severity", "status", "summary"])
    for r in db().execute("SELECT * FROM reports ORDER BY created DESC"):
        w.writerow([r["tid"], r["created"], r["location"], r["lat"], r["lon"], r["ward"], r["level"], r["status"], r["summary"]])
    return Response(out.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=wardwatch_reports.csv"})

# ---------- Sample data for demos (clearly labelled "Sample data" in the dashboard) ----------
SAMPLE_PLACES = [("Thergaon Chowk", 18.6205, 73.7705), ("Kalewadi Phata", 18.6130, 73.7746), ("Wakad Road", 18.5994, 73.7608),
                 ("Pimple Saudagar", 18.6075, 73.7957), ("Chinchwad Station Road", 18.6298, 73.7997), ("Dange Chowk", 18.6116, 73.7640),
                 ("Rahatani Main Road", 18.6000, 73.7900), ("Pimpri Market", 18.6279, 73.8000), ("Sangvi Phata", 18.5800, 73.8000),
                 ("Bhosari Link Road", 18.6460, 73.8450), ("Nigdi Chowk", 18.6540, 73.7700), ("Akurdi Station Road", 18.6480, 73.7600)]

def _sample_image(uid, n):
    im = Image.new("RGB", (640, 480), (92, 94, 98)); d = ImageDraw.Draw(im)
    for _ in range(1500):
        x, y, g = random.randint(0, 639), random.randint(0, 479), random.randint(70, 115); d.point((x, y), (g, g, g + 3))
    for x in range(0, 640, 80): d.rectangle([x, 232, x + 44, 242], fill=(225, 205, 120))
    boxes = []
    for _ in range(n):
        x, y, w, h = random.randint(40, 460), random.randint(250, 380), random.randint(60, 150), random.randint(35, 80)
        d.ellipse([x, y, x + w, y + h], fill=(38, 38, 40)); boxes.append((x, y, x + w, y + h))
    d.text((10, 10), "SAMPLE IMAGE (not a real photo)", fill=(255, 255, 255))
    im.save(os.path.join(UP, uid + ".jpg"))
    for b in boxes: d.rectangle(b, outline=(220, 40, 40), width=4)
    im.save(os.path.join(UP, uid + "_ann.jpg"))

def load_sample():
    random.seed(7); now = datetime.datetime.now()
    with db() as c:
        if c.execute("SELECT COUNT(*) FROM reports WHERE demo=1").fetchone()[0]: return 0
        for name, lat, lon in SAMPLE_PLACES + SAMPLE_PLACES[:4]:
            lvl = random.choices(["High", "Medium", "Low"], [3, 4, 3])[0]
            n = {"High": random.randint(3, 5), "Medium": 2, "Low": 1}[lvl]
            area = {"High": 19.0, "Medium": 9.0, "Low": 3.0}[lvl] + random.random() * 3
            uid = uuid.uuid4().hex; _sample_image(uid, n)
            lat += random.uniform(-0.0007, 0.0007); lon += random.uniform(-0.0007, 0.0007)
            when = (now - datetime.timedelta(days=random.randint(0, 9), hours=random.randint(0, 10))).strftime("%Y-%m-%d %H:%M")
            status = random.choices(["Pending", "Verified", "Repaired"], [5, 3, 2])[0]
            rep_at = (datetime.datetime.strptime(when, "%Y-%m-%d %H:%M") + datetime.timedelta(days=random.randint(1, 4), hours=random.randint(0, 20))).strftime("%Y-%m-%d %H:%M") if status == "Repaired" else None
            c.execute("INSERT INTO reports(uid,tid,location,lat,lon,ward,level,summary,text,lang,status,created,demo,repaired_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,1,?)",
                      (uid, next_tid(c), name, lat, lon, "Sample ward", lvl, f"{n} pothole(s) covering about {area:.0f}% of the photo.",
                       draft("en", name, lvl, n, area, "Sample ward"), "en", status, when, rep_at))
    return 1

def clear_sample():
    with db() as c:
        for r in c.execute("SELECT uid FROM reports WHERE demo=1").fetchall():
            for sfx in (".jpg", "_ann.jpg"):
                p = os.path.join(UP, r["uid"] + sfx)
                if os.path.exists(p): os.remove(p)
        c.execute("DELETE FROM reports WHERE demo=1")

@app.post("/staff/sample")
def staff_sample():
    if not staff_ok(): return need_login()
    clear_sample() if request.form.get("action") == "clear" else load_sample()
    return redirect("/staff")

if __name__ == "__main__":
    app.run(debug=os.environ.get("WW_DEBUG") == "1")
