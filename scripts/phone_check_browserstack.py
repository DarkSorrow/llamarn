#!/usr/bin/env python3
"""Runs the example app's "Phone Check" on real phones at BrowserStack App Automate and prints what it shows.

Usage: scripts/phone_check_browserstack.py [--relaunch] <app id> "<device>:<os version>" ...
  scripts/phone_check_browserstack.py phonecheckapk "Samsung Galaxy S24 Ultra:14.0"
--relaunch closes the app afterwards and runs the check once more, to see what a second start costs.
Screenshots, lines and the phone's own log are kept in build/browserstack/.
Phones run side by side, one session each. Every session is billed until it ends, so each one stops as
soon as the check is done, and after 170 s at the latest.
Needs bs_username and bs_key in .env. Release builds are uploaded beforehand, see GPU.md.
"""
import base64
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HUB = "https://hub-cloud.browserstack.com/wd/hub"
MAX_SECONDS = 170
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


def run_check(session, ios, started):
    """Presses the button and waits for the end. Returns the lines on the screen."""
    button, until = None, time.time() + 40
    while not button and time.time() < until:
        button = find(session, "//*[translate(@label,'PHONECK','phoneck')='phone check']" if ios
                      else "//*[translate(@text,'PHONECK','phoneck')='phone check']")
    if not button:
        raise RuntimeError("no Phone Check button: " + " | ".join(shown_lines(session, ios))[:300])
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


def check(app, device, version, relaunch, results):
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
                               "buildName": "phone-check", "sessionName": device, "video": False, "deviceLogs": True},
        }}})
        if "sessionId" not in value:
            raise RuntimeError(json.dumps(value)[:400])
        session = value["sessionId"]
        started = time.time()
        log.append(f"(phone ready after {started - began:.0f} s)")
        lines = run_check(session, ios, started)
        log += lines
        if relaunch and any(line.startswith("DONE") for line in lines):
            bundle = call("POST", f"/session/{session}/execute/sync", {"script": "mobile: activeAppInfo", "args": []})["bundleId"] \
                if ios else call("GET", f"/session/{session}/appium/device/current_package")
            key = "bundleId" if ios else "appId"
            for command in ("terminateApp", "activateApp"):
                call("POST", f"/session/{session}/execute/sync", {"script": f"mobile: {command}", "args": [{key: bundle}]})
            again = ["--- app started again ---"] + run_check(session, ios, started)
            log += again
            lines += again
        OUT.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"\W+", "-", f"{device}-{version}").lower()
        (OUT / f"{name}.png").write_bytes(base64.b64decode(call("GET", f"/session/{session}/screenshot")))
        (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n")
        try:
            messages = device_log(session, ios)
            (OUT / f"{name}.log").write_text("\n".join(messages) + "\n")
            wanted = re.compile(r" [EF]/|has died|not loaded")
            log += [m for m in messages if wanted.search(m) and re.search("RNLlamaCpp|libc |llama", m) and ".none" not in m][-12:]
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


def main():
    relaunch = "--relaunch" in sys.argv
    args = [arg for arg in sys.argv[1:] if arg != "--relaunch"]
    if len(args) < 2:
        sys.exit(__doc__)
    app, phones = args[0], [phone.rsplit(":", 1) for phone in args[1:]]
    results = {}
    threads = [threading.Thread(target=check, args=(app, device, version, relaunch, results)) for device, version in phones]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for (device, version), log in results.items():
        print(f"\n=== {device}, {version}")
        print("\n".join(log))


if __name__ == "__main__":
    main()
