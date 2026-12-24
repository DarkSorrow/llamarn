#!/usr/bin/env python3
"""Runs perf/cases.js and adds the numbers to perf/results/next.json. See perf/README.md.

  perf/run.py mac                                      this Mac (needs the RN_TEST_* models)
  perf/run.py usb [adb serial]                         a phone or emulator on this computer
  perf/run.py firebase <project> <model>:<version> ... real phones at Firebase Test Lab, e.g. husky:35
  perf/run.py browserstack <app id> <device>:<version> real phones at BrowserStack App Automate

--as <version> writes to perf/results/<version>.json instead.
The phones run example/android/app/build/outputs/apk/release/app-release.apk; --apk <file> takes another one.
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

from energy import Meter

ROOT = Path(__file__).resolve().parent.parent
APK = ROOT / "example/android/app/build/outputs/apk/release/app-release.apk"
PACKAGE = "rnllamacpp.example"
MAX_SECONDS = 15 * 60


def run(*command, env=None, check=True):
    done = subprocess.run([str(part) for part in command], capture_output=True, env=env)
    out = done.stdout.decode(errors="replace")
    if check and done.returncode != 0:
        raise RuntimeError(f"{Path(str(command[0])).name} failed: {(done.stderr.decode(errors='replace') or out)[-600:]}")
    return out


def parse(log):
    """The PERF lines of a log: first the phone, then one per case. None when the check did not finish."""
    rows = [json.loads(line.split("PERF ", 1)[1]) for line in log.splitlines() if re.search(r"PERF [{\[]", line)]
    if not rows or rows[-1] != {"done": True}:
        print("  did not finish, last lines:\n  " + "\n  ".join(line[-200:] for line in log.splitlines()[-6:]))
        return None
    device = rows[0]
    library = re.search(r"CPU library: libggml-cpu-?([\w.]*)\.so", log)
    device["cpu_library"] = library.group(1) or "generic" if library else device.get("cpu_library")
    return {**device, "date": date.today().isoformat(), "cases": rows[1:-1]}


def mac():
    build = ROOT / "build/native-bench"
    tool = lambda name: run("xcrun", "--find", name).strip()
    run("cmake", "-S", ROOT / "cpp/tests", "-B", build, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON", f"-DCMAKE_C_COMPILER={tool('clang')}", f"-DCMAKE_CXX_COMPILER={tool('clang++')}",
        f"-DCMAKE_OSX_SYSROOT={run('xcrun', '--sdk', 'macosx', '--show-sdk-path').strip()}")
    run("cmake", "--build", build, "--target", "rn_bridge_tests", "-j", os.cpu_count())
    return [parse(run(build / "rn_bridge_tests", "js_perf", env={**os.environ, "RN_PERF": "1"}))]


def adb_tool():
    for home in (os.environ.get("ANDROID_HOME"), Path.home() / "Library/Android/sdk", Path.home() / "Android/Sdk"):
        if home and (Path(home) / "platform-tools/adb").exists():
            return Path(home) / "platform-tools/adb"
    return "adb"


def usb(apk, serial=None):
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
    result = parse(log if tapped else "the Phone Check button did not appear")
    if result and warm:
        result["start_c"] = int(warm.group(1)) / 10
    for row in result["cases"] if result else ():
        if "at" in row:
            row["joules"] = meter.joules(*row["at"])
    return [result]


ROBO = [{"id": 1, "crawlStage": "crawl", "maxNumberOfRuns": 1,
         "contextDescriptor": {"condition": "element_present", "elementDescriptors": [{"textRegex": "(?i)phone check"}]},
         "actions": [{"eventType": "VIEW_CLICKED", "elementDescriptors": [{"textRegex": "(?i)phone check"}]}]
         + [{"eventType": "WAIT", "delayTime": 60000}] * 10 + [{"eventType": "TERMINATE_CRAWL"}]}]


def firebase(apk, project, *phones):
    """Free plan only: five phones a day. Refuses to run in a project that could be billed."""
    env = {**os.environ, "CLOUDSDK_CORE_DISABLE_PROMPTS": "1"}
    billing = run("gcloud", "billing", "projects", "describe", project, "--format=value(billingEnabled)", env=env).strip()
    if billing != "False":
        sys.exit(f"{project} has billing switched on, not running")
    with tempfile.TemporaryDirectory() as folder:
        robo = Path(folder) / "robo.json"
        robo.write_text(json.dumps(ROBO))

        def test(phone):
            model, version = phone.split(":")
            done = subprocess.run(
                ["gcloud", "firebase", "test", "android", "run", "--project", project, "--type", "robo", "--app", str(apk),
                 "--robo-script", str(robo), "--device", f"model={model},version={version}", "--timeout", "840s"],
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
            return parse(run("gcloud", "storage", "cat", log, "--project", project, env=env))

        with ThreadPoolExecutor() as pool:
            return list(pool.map(test, phones))


def browserstack(app, *phones):
    import browserstack as service
    results = [parse(log) for log in service.logs(app, phones)]
    for phone, result in zip(phones, results):
        if result and phone.startswith(("iPhone", "iPad")):  # an app cannot tell which iPhone it runs on
            result["device"] = phone.replace(":", ", iOS ")
    return results


def save(version, results):
    for row in (row for result in filter(None, results) for row in result["cases"]):
        row.pop("at", None)
    path = ROOT / "perf/results" / f"{version}.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    for result in filter(None, results):
        name = result.pop("device")
        known[name] = result
        print(f"{name}: {len(result['cases'])} cases -> {path.relative_to(ROOT)}")
    if known:
        path.write_text(json.dumps(known, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def main():
    args = sys.argv[1:]
    options = {"--as": "next", "--apk": str(APK)}
    for name in options:
        if name in args:
            at = args.index(name)
            options[name] = args[at + 1]
            del args[at:at + 2]
    if not args or args[0] not in ("mac", "usb", "firebase", "browserstack"):
        sys.exit(__doc__)
    where, rest = args[0], args[1:]
    if where in ("usb", "firebase"):
        rest = [options["--apk"], *rest]
    results = {"mac": mac, "usb": usb, "firebase": firebase, "browserstack": browserstack}[where](*rest)
    save(options["--as"], results)
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    main()
