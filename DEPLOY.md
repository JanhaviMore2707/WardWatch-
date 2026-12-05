# Put WardWatch online (free) - Render

Why: a link anyone can open (and phone camera/GPS only work on https). Your laptop demo still works without this.

## Before you start
1. Make sure `model/best.onnx` is in the `model` folder (the deploy server has no PyTorch, so it uses the ONNX model).
2. Make a free account on github.com and on render.com (sign in with GitHub).

## Steps
1. On GitHub: New repository -> name `wardwatch` -> Create. Upload ALL files of this folder
   (Add file -> Upload files). `model/best.onnx` must be included (about 12 MB, fine).
2. On Render: New + -> Web Service -> pick your `wardwatch` repo.
3. Fill in:
   - Runtime: Python 3
   - Build command: `pip install -r requirements-deploy.txt`
   - Start command: `gunicorn app:app --workers 1 --timeout 120`
   - Instance type: Free
4. Environment variables (Environment tab):
   - `SECRET_KEY` = any long random text
   - `STAFF_PASS` = your own staff password (do NOT keep ward123 online)
   - `PYTHON_VERSION` = `3.11.9`
   - (optional, for auto-email) `SMTP_HOST`, `SMTP_USER`, `SMTP_PASS` - see below
5. Click Create Web Service, wait 3-6 minutes. Open the link Render gives you.

## Know these limits (say them in your viva - it shows you understand deployment)
- Free servers go to sleep after ~15 minutes idle; the first visit then takes ~30-60 s. Open the link a few minutes BEFORE your demo.
- The free disk is temporary: reports and photos can vanish when the server restarts. Use "Load sample data" before the demo. A real system would use a permanent database (PostgreSQL) and cloud storage.
- Always keep a screen recording and the laptop version as backup.

# Auto-email setup (Gmail example)
1. Google Account -> Security -> turn on 2-Step Verification.
2. Search "App passwords" in your Google Account, create one named WardWatch, copy the 16-letter password.
3. Set these before running `py app.py` (Windows PowerShell):
```
$env:SMTP_HOST="smtp.gmail.com"
$env:SMTP_USER="yourname@gmail.com"
$env:SMTP_PASS="your16letterapppassword"
py app.py
```
4. On the Report page open "More options", enter the ward office email, then tick
   "Also email this complaint" on the review page. For the demo use YOUR OWN second email as the "ward office".
Never put the password inside the code or on GitHub.
