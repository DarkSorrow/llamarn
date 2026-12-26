"""Real phones at BrowserStack App Automate, for perf/run.py browserstack.

Presses "Phone Check", "Phone Dialogs", "Phone Talk", "Phone Tuning" or "Phone Models" in the example app and waits until it is done. Screenshots, the lines on the screen and
the phone's own log are kept in build/browserstack/, in a folder for each app. Phones run side by side, one session each. Every session
is billed until it ends, so each one stops as soon as the check is done, and after MAX_SECONDS at the latest.
Needs bs_username and bs_key in .env.
"""
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_app import sha256

ROOT = Path(__file__).resolve().parent.parent
HUB = "https://hub-cloud.browserstack.com/wd/hub"
UPLOAD = "https://api-cloud.browserstack.com/app-automate/upload"
MAX_SECONDS = 600
MAX_PHONES = 5  # at a time
OUT = ROOT / "build" / "browserstack"


def auth_header():
    env = dict(line.split("=", 1) for line in (ROOT / ".env").read_text().splitlines() if "=" in line)
    pair = ":".join(env[name].strip().strip("\"'") for name in ("bs_username", "bs_key"))
    return "Basic " + base64.b64encode(pair.encode()).decode()


AUTH = auth_header()


def call(method, path, body=None, timeout=240):
    request = urllib.request.Request(HUB + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Authorization": AUTH, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response).get("value")
    except urllib.error.HTTPError as error:
        text = error.read().decode(errors="replace")
        try:
            text = json.loads(text)["value"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError(f"{error.code} {text[:400]}") from None


def upload(app):
    """The address BrowserStack gave this very file. A file it already has is not sent again."""
    OUT.mkdir(parents=True, exist_ok=True)
    known_file, content = OUT / "uploads.json", sha256(app)
    read = lambda: json.loads(known_file.read_text()) if known_file.exists() else {}
    known = read()
    if content not in known:
        print(f"uploading {Path(app).name}", flush=True)
        # The key goes in through the standard input, a command line is visible to others.
        done = subprocess.run(["curl", "-sS", "-K", "-", "-F", f"file=@{app}", UPLOAD], capture_output=True, text=True,
                              input=f'header = "Authorization: {AUTH}"\n')
        try:
            address = json.loads(done.stdout)["app_url"]
        except (ValueError, KeyError):
            raise SystemExit(f"upload failed: {(done.stdout or done.stderr)[:400]}") from None
        known = {**read(), content: address}  # another upload may have ended in the meantime
        known_file.write_text(json.dumps(known, indent=1) + "\n")
    return known[content]


def find(session, xpath):
    try:
        found = call("POST", f"/session/{session}/element", {"using": "xpath", "value": xpath})
        return next(iter(found.values()))
    except RuntimeError:
        return None


def shown_lines(session, ios):
    root = ElementTree.fromstring(call("GET", f"/session/{session}/source"))
    if ios:
        lines = [e.get("label") for e in root.iter("XCUIElementTypeStaticText")]
    else:
        lines = [e.get("text") for e in root.iter()]
    # iOS lists a text inside a text as two elements.
    texts = [text for i, text in enumerate(lines) if text and text.strip() and (i == 0 or text != lines[i - 1])]
    return [line for text in texts for line in text.split("\n") if line.strip()]


def run_check(session, ios, started, title):
    """Presses the button and waits for the end. Returns the lines on the screen."""
    button, until = None, time.time() + 40
    while not button and time.time() < until:
        # Android shows the titles of buttons in capitals.
        button = find(session, f"//*[@{'label' if ios else 'text'}='{title}' or @{'label' if ios else 'text'}='{title.upper()}']")
    if not button:
        raise RuntimeError(f"no {title} button: " + " | ".join(shown_lines(session, ios))[:300])
    call("POST", f"/session/{session}/element/{button}/click", {})
    lines = []
    while time.time() - started < MAX_SECONDS:
        time.sleep(4)
        now = shown_lines(session, ios)
        if any(line.startswith(("DONE", "FAILED")) for line in now):
            return now
        if not any(line.startswith("Checking this phone") for line in now):
            return lines + ["(the app closed)"]
        lines = now
    return lines + ["(stopped: out of time)"]


def device_log(session, ios):
    entries = call("POST", f"/session/{session}/se/log", {"type": "syslog" if ios else "logcat"})
    return [entry["message"] for entry in entries]


def with_screen(messages, lines):
    """An iPhone's log and its screen. The log may hold the PERF lines too, but cut and with other marks for the letters."""
    return [message for message in messages if "PERF " not in message] + lines


def file_name(device, version):
    return re.sub(r"\W+", "-", f"{device}-{version}").lower()


def check(app, title, folder, device, version, results):
    ios = device.startswith(("iPhone", "iPad"))
    log = []
    session = None
    began = time.time()
    try:
        value = call("POST", "/session", {"capabilities": {"alwaysMatch": {
            "platformName": "ios" if ios else "android",
            "appium:app": app,
            "appium:automationName": "XCUITest" if ios else "UiAutomator2",
            "appium:autoGrantPermissions": True,
            "bstack:options": {"deviceName": device, "osVersion": version, "appiumVersion": "3.2.0", "projectName": "phone-check",
                               "buildName": title.lower().replace(" ", "-"), "sessionName": device, "video": False, "deviceLogs": True},
        }}})
        if "sessionId" not in value:
            raise RuntimeError(json.dumps(value)[:400])
        session = value["sessionId"]
        started = time.time()
        log.append(f"(phone ready after {started - began:.0f} s)")
        lines = run_check(session, ios, started, title)
        log += lines
        name = file_name(device, version)
        (folder / f"{name}.png").write_bytes(base64.b64decode(call("GET", f"/session/{session}/screenshot")))
        (folder / f"{name}.txt").write_text("\n".join(lines) + "\n")
        try:
            messages = device_log(session, ios)
            if ios:
                messages = with_screen(messages, lines)
            (folder / f"{name}.log").write_text("\n".join(messages) + "\n")
            wanted = re.compile(r" [EF]/|has died|not loaded")
            log += [m for m in messages if m not in lines and wanted.search(m) and re.search("RNLlamaCpp|libc |llama", m) and ".none" not in m][-12:]
        except RuntimeError as error:
            log.append(f"(no phone log: {error})")
    except Exception as error:  # the other phones go on
        log.append(f"ERROR: {error}")
    finally:
        if session:
            log.append(f"(session {session}, {time.time() - started:.0f} s)")
            try:
                call("DELETE", f"/session/{session}")
            except Exception as error:
                log.append(f"ERROR ending the session: {error}")
    results[(device, version)] = log


def logs(app, phones, title, folder):
    """Runs the phones ("Samsung Galaxy S24 Ultra:14.0"), MAX_PHONES at a time, keeps what they said in the folder, and returns the log of each."""
    names = [phone.rsplit(":", 1) for phone in phones]
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / f"{file_name(*name)}.log").unlink(missing_ok=True)  # never read an older run's
    results = {}
    if sys.platform == "darwin":  # a Mac that falls asleep loses the phones
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    with ThreadPoolExecutor(MAX_PHONES) as pool:
        list(pool.map(lambda name: check(app, title, folder, *name, results), names))
    for (device, version), log in results.items():
        print(f"\n=== {device}, {version}")
        print("\n".join(log))
    return [read(folder / f"{file_name(*name)}.log") for name in names]


def read(log):
    """A phone's log and what was on its screen, or nothing when the phone did not get that far."""
    if not log.exists():
        return ""
    screen = log.with_suffix(".txt").read_text().splitlines()
    return "\n".join([log.read_text(), *(line for line in screen if not line.startswith("PERF "))])
