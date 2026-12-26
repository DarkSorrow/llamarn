#!/usr/bin/env python3
"""Runs perf/cases.js and adds the numbers to perf/results/next.json. See perf/README.md.

  perf/run.py mac                                      this Mac (needs the RN_TEST_* models)
  perf/run.py usb [adb serial]                         a phone or emulator on this computer
  perf/run.py firebase <project> <model>:<version> ... real phones at Firebase Test Lab, e.g. husky:35
  perf/run.py browserstack <app> <device>:<version> ... real phones at BrowserStack App Automate, five at a time

--dialogs (browserstack, mac) runs perf/dialogs.js instead, and saves in perf/results/next-dialogs.json
--talk (browserstack, mac) runs the long conversation of perf/dialogs.js, and saves in perf/results/next-talk.json
--models (browserstack, mac) runs perf/models.js, and saves in perf/results/next-models.json
--tuning (firebase, browserstack) runs perf/tuning.js instead, and saves in build/tuning
--as <version> writes to perf/results/<version>.json instead.
Phones only get an app of perf/build_app.py, and only while the code is still the one it was built from.
usb and firebase take build/apps/<id>-Q4_0.apk; --apk <file> takes another one.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import build_app
from energy import Meter

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "rnllamacpp.example"
MAX_SECONDS = 15 * 60


def run(*command, env=None, check=True):
    done = subprocess.run([str(part) for part in command], capture_output=True, env=env)
    out = done.stdout.decode(errors="replace")
    if check and done.returncode != 0:
        raise RuntimeError(f"{Path(str(command[0])).name} failed: {(done.stderr.decode(errors='replace') or out)[-600:]}")
    return out


def current_app(app):
    """Stops when the app was built from other code than what is here now."""
    inside, now = build_app.app_id(app), build_app.source_id()
    if inside != now:
        sys.exit(f"{app} was built from {inside}, the code is now {now}. Build it again: perf/build_app.py")
    print(f"{Path(app).name}: built from the current code")
    return inside


def read_row(line, following, log):
    """One PERF line. A phone's log sometimes breaks a line in two, and Android cuts one after 4,000 characters: a dialog
    is then put together from its turns."""
    for text in (line, line + following):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    name = re.match(r'{"case":"([\w-]+)"', line).group(1)
    end = re.search(rf"^{name}: (\d+ of \d+) right, on (\w+), load ([\d.]+) s, cores busy ([\d.]+|null) for ([\d.]+|null) s, free (\d+) MB$", log, re.M)
    turns = [json.loads(turn) for turn in re.findall(rf'^{name}: ({{"ask".*)$', log, re.M)]
    if not end or sum("right" in turn for turn in turns) != int(end[1].split()[-1]):
        raise ValueError(f"{name}: the log holds {len(turns)} turns, not all")
    return {"case": name, "backend": end[2], "load_s": float(end[3]), "turns": turns, "score": end[1],
            "cpu_load": json.loads(end[4]), "cpu_s": json.loads(end[5]), "free_mb": int(end[6])}


def parse(log, app=None):
    """The PERF lines of a log: first the phone, then one per case. None when the check did not finish, or when
    another app than the wanted one was running."""
    lines = log.splitlines()
    try:
        rows = [read_row(line.split("PERF ", 1)[1], following, log) for line, following in zip(lines, lines[1:] + [""])
                if re.search(r"PERF [{\[]", line)]
    except ValueError as error:
        print(f"  NOT SAVED: {error}")
        return None
    if not rows or rows[-1] != {"done": True}:
        # A phone goes on logging after the app is gone, so look for the app and for what ended it.
        ours = [line for line in lines if re.search(r"ReactNativeJS|RNLlamaCpp|llamarn|lowmemorykiller|Fatal signal|FATAL", line)]
        print("  did not finish, last lines:\n  " + "\n  ".join(line[-200:] for line in (ours or lines)[-12:]))
        return None
    device = rows[0]
    if app and device.get("app") != app:
        print(f"  NOT SAVED: the phone ran {device.get('app')}, not {app}")
        return None
    library = re.search(r"CPU library: libggml-cpu-?([\w.]*)\.so", log)
    device["cpu_library"] = library.group(1) or "generic" if library else device.get("cpu_library")
    return {**device, "date": date.today().isoformat(), "cases": rows[1:-1]}


def mac(test="js_perf"):
    build = ROOT / "build/native-bench"
    tool = lambda name: run("xcrun", "--find", name).strip()
    run("cmake", "-S", ROOT / "cpp/tests", "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON", f"-DCMAKE_C_COMPILER={tool('clang')}", f"-DCMAKE_CXX_COMPILER={tool('clang++')}",
        f"-DCMAKE_OSX_SYSROOT={run('xcrun', '--sdk', 'macosx', '--show-sdk-path').strip()}")
    run("cmake", "--build", build, "--target", "rn_bridge_tests", "-j", os.cpu_count())
    return [parse(run(build / "rn_bridge_tests", test, env={**os.environ, "RN_PERF": "1"}))]


def adb_tool():
    for home in (os.environ.get("ANDROID_HOME"), Path.home() / "Library/Android/sdk", Path.home() / "Android/Sdk"):
        if home and (Path(home) / "platform-tools/adb").exists():
            return Path(home) / "platform-tools/adb"
    return "adb"


def usb(apk, serial=None):
    app = current_app(apk)
    adb = [adb_tool()] + (["-s", serial] if serial else [])
    warm = re.search(r"temperature: (\d+)", run(*adb, "shell", "dumpsys", "battery"))
    # Android slows an app down when the screen goes dark.
    stay_on = run(*adb, "shell", "settings", "get", "global", "stay_on_while_plugged_in").strip()
    run(*adb, "shell", "settings", "put", "global", "stay_on_while_plugged_in", "7")
    try:
        run(*adb, "install", "-r", apk)
        run(*adb, "shell", "am", "force-stop", PACKAGE)
        run(*adb, "logcat", "-c")
        run(*adb, "shell", "monkey", "-p", PACKAGE, "-c", "android.intent.category.LAUNCHER", "1")
        with Meter(adb, MAX_SECONDS) as meter:
            tapped, until = False, time.time() + MAX_SECONDS
            while time.time() < until:
                time.sleep(3)
                if not tapped:
                    run(*adb, "shell", "uiautomator", "dump", "/sdcard/window.xml", check=False)
                    screen = run(*adb, "shell", "cat", "/sdcard/window.xml", check=False)
                    nodes = ElementTree.fromstring(screen).iter() if screen.startswith("<?xml") else []
                    for node in nodes:
                        if (node.get("text") or "").lower() == "phone check":
                            left, top, right, bottom = map(int, re.findall(r"\d+", node.get("bounds")))
                            run(*adb, "shell", "input", "tap", (left + right) // 2, (top + bottom) // 2)
                            tapped = True
                    continue
                log = run(*adb, "logcat", "-d", "-v", "brief", "ReactNativeJS:I", "RNLlamaCpp:I", "*:S")
                if '{"done":true}' in log or "PHONE CHECK FAILED" in log or not run(*adb, "shell", "pidof", PACKAGE, check=False).strip():
                    break
    finally:
        run(*adb, "shell", "settings", "put", "global", "stay_on_while_plugged_in", stay_on if stay_on.isdigit() else "0")
        run(*adb, "shell", "rm", "-f", "/sdcard/window.xml", check=False)
    result = parse(log if tapped else "the Phone Check button did not appear", app)
    if result and warm:
        result["start_c"] = int(warm.group(1)) / 10
    for row in result["cases"] if result else ():
        if "at" in row:
            row["joules"] = meter.joules(*row["at"])
    return [result]


def robo(title):
    """Taps the button and waits: what Test Lab does by itself would disturb the measurement."""
    button = [{"textRegex": f"(?i){title}"}]
    return [{"id": 1, "crawlStage": "crawl", "maxNumberOfRuns": 1,
             "contextDescriptor": {"condition": "element_present", "elementDescriptors": button},
             "actions": [{"eventType": "VIEW_CLICKED", "elementDescriptors": button}]
             + [{"eventType": "WAIT", "delayTime": 60000}] * 10 + [{"eventType": "TERMINATE_CRAWL"}]}]


def firebase(apk, project, *phones, title="Phone Check"):
    """Free plan only: five phones a day. Refuses to run in a project that could be billed."""
    app = current_app(apk)
    env = {**os.environ, "CLOUDSDK_CORE_DISABLE_PROMPTS": "1"}
    billing = run("gcloud", "billing", "projects", "describe", project, "--format=value(billingEnabled)", env=env).strip()
    if billing != "False":
        sys.exit(f"{project} has billing switched on, not running")
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "robo.json"
        script.write_text(json.dumps(robo(title)))

        def test(phone):
            model, version = phone.split(":")
            done = subprocess.run(
                ["gcloud", "firebase", "test", "android", "run", "--project", project, "--type", "robo", "--app", str(apk),
                 "--robo-script", str(script), "--device", f"model={model},version={version}", "--timeout", "840s"],
                capture_output=True, env=env)
            said = (done.stdout + done.stderr).decode(errors="replace")
            bucket = re.search(r"storage/browser/([^\]\s]+)", said)
            if not bucket:
                print(f"{phone}: {said[-600:]}")
                return None
            files = run("gcloud", "storage", "ls", f"gs://{bucket.group(1).rstrip('/')}/**", "--project", project, env=env)
            log = next((name for name in files.split() if name.endswith("/logcat")), None)
            if not log:
                print(f"{phone}: the phone did not run, does Firebase have it with this version?\n{said[-600:]}")
                return None
            return parse(run("gcloud", "storage", "cat", log, "--project", project, env=env), app)

        with ThreadPoolExecutor() as pool:
            return list(pool.map(test, phones))


def browserstack(app, *phones, title="Phone Check"):
    import browserstack as service
    wanted = current_app(app)
    results = [parse(log, wanted) for log in service.logs(service.upload(app), phones, title, service.OUT / Path(app).stem / title)]
    for phone, result in zip(phones, results):
        if result and phone.startswith(("iPhone", "iPad")):  # an app cannot tell which iPhone it runs on
            result["device"] = phone.replace(":", ", iOS ")
    return results


def save(version, results, folder=ROOT / "perf/results"):
    for row in (row for result in filter(None, results) for row in result["cases"]):
        row.pop("at", None)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{version}.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    for result in filter(None, results):
        name = result.pop("device")
        known[name] = result
        print(f"{name}: {len(result['cases'])} cases -> {path.relative_to(ROOT)}")
    if known:
        path.write_text(json.dumps(known, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def main():
    args = sys.argv[1:]
    options = {"--as": "next", "--apk": None}
    for name in options:
        if name in args:
            at = args.index(name)
            options[name] = args[at + 1]
            del args[at:at + 2]
    tuning = "--tuning" in args
    if tuning:
        args.remove("--tuning")
        if args[:1] not in (["browserstack"], ["firebase"]):
            sys.exit(__doc__)
    dialogs = next((name for name in ("dialogs", "talk", "models") if f"--{name}" in args), None)
    if dialogs:
        args.remove(f"--{dialogs}")
        if args[:1] not in (["browserstack"], ["mac"]):
            sys.exit(__doc__)
        options["--as"] += f"-{dialogs}"
    if not args or args[0] not in ("mac", "usb", "firebase", "browserstack"):
        sys.exit(__doc__)
    where, rest = args[0], args[1:]
    if where in ("usb", "firebase"):
        rest = [options["--apk"] or build_app.APPS / f"{build_app.source_id()}-Q4_0.apk", *rest]
        if not Path(rest[0]).exists():
            sys.exit(f"{rest[0]} is missing. Build it: perf/build_app.py android")
    if tuning:
        results = {"firebase": firebase, "browserstack": browserstack}[where](*rest, title="Phone Tuning")
        save(options["--as"], results, ROOT / "build/tuning")
    elif dialogs:
        results = mac(f"js_{dialogs}") if where == "mac" else browserstack(*rest, title=f"Phone {dialogs.title()}")
        save(options["--as"], results)
    else:
        results = {"mac": mac, "usb": usb, "firebase": firebase, "browserstack": browserstack}[where](*rest)
        save(options["--as"], results)
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    main()
