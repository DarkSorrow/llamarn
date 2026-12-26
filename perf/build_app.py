#!/usr/bin/env python3
"""Builds the example app for the phone checks, always from zero, and proves that the code in it is the current one.

  perf/build_app.py android                     build/apps/<id>-Q4_0.apk
  perf/build_app.py ios                         build/apps/<id>-Q4_0.ipa
  perf/build_app.py android ios                 both, side by side
  --model Q4_K_M or MTP                         with this chat model instead
  --without <pattern>                           Android: without these libraries, e.g. 'libggml-cpu-android_armv9*'
  --from <app>                                  Android: a variant of an app that is already built, only the model and
                                                the libraries differ

<id> stands for the content of every file that goes into the app. It is also inside the app, the app prints it, and
perf/run.py refuses an app or a result whose ID is not that of the code as it is now.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APPS = ROOT / "build/apps"
EXAMPLE = ROOT / "example"
ANDROID = EXAMPLE / "android/app"
IOS_BUILD = ROOT / "build/ios-app"
JNI_LIBS = ROOT / "android/src/main/jniLibs/arm64-v8a"
FRAMEWORK = ROOT / "ios/libs/llama.xcframework/ios-arm64/llama.framework/llama"
SDK = Path(os.environ.get("ANDROID_HOME") or Path.home() / "Library/Android/sdk")
MARK = "llamarn-app-"

SOURCES = ("cpp", "src", "ios", "android", "example", "perf", "package.json", "package-lock.json", "RNLlamaCpp.podspec",
           "react-native.config.js", "babel.config.js", "tsconfig.json", "tsconfig.build.json", "scripts/used_version.sh")
# What a build writes, and what no app contains. The chat model is chosen when the app is packed.
NOT_SOURCES = ("cpp/tests", "ios/generated", "ios/build", "ios/libs/llama-dSYMs", "android/generated", "android/build", "example/ios/build",
               "example/ios/Pods", "example/ios/Podfile.lock", "example/vendor", "example/android/build", "example/android/app/build",
               "example/src/app-id.json", "example/android/local.properties")
LLAMA_CPP = ("include", "src", "common", "ggml", "vendor", "tools/mtmd")

UNSLOTH = "https://huggingface.co/unsloth/"
# Name in the app, where it comes from, and what its content must be.
MODELS = {
    "Q4_0": ("Qwen3.5-0.8B-Q4_0.gguf", "Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf", "444406ddd926550c724ec18d5120a9d40ded44908a063b0e66e9a7e5464c652c"),
    "Q4_K_M": ("Qwen3.5-0.8B-Q4_K_M.gguf", "Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf", "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"),
    # With the part that guesses ahead (MTP).
    "MTP": ("Qwen3.5-0.8B-MTP-Q4_0.gguf", "Qwen3.5-0.8B-MTP-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf", "380a01e92fb3eae00c2da19e41f2fa28eb407a5e458cdfcd43391e57e46f7d20"),
}


def run(*command, cwd=ROOT, log=None, env=None):
    done = subprocess.run([str(part) for part in command], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    out = done.stdout.decode(errors="replace")
    if log:
        log.write_text(out)
    if done.returncode != 0:
        errors = [line for line in out.splitlines() if re.search(r"error[: ]|FAILED|What went wrong", line)]
        sys.exit(f"{Path(str(command[0])).name} failed{f', see {log}' if log else ''}:\n" + "\n".join((errors or out.splitlines())[-15:]))
    return out


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_files(root):
    skipped = {root / name for name in NOT_SOURCES}
    for name in SOURCES:
        if (root / name).is_file():
            yield root / name
        for folder, folders, files in os.walk(root / name):
            here = Path(folder)
            if here == root / "cpp/llama.cpp":
                folders[:] = [part for part in folders if any(path.split("/")[0] == part for path in LLAMA_CPP)]
                files = []
            elif here == root / "cpp/llama.cpp/tools":
                folders[:] = ["mtmd"] if "mtmd" in folders else []
                files = []
            folders[:] = [part for part in folders if here / part not in skipped and not part.startswith(".")
                          and part not in ("node_modules", "xcuserdata", "__pycache__")]
            for file in files:
                path = here / file
                if path not in skipped and not file.startswith(".") and path.suffix not in (".gguf", ".py", ".md", ".log") \
                        and here != root / "perf/results":
                    yield path


def source_id(root=ROOT):
    total = hashlib.sha256()
    for path in sorted(source_files(root)):
        total.update(f"{path.relative_to(root)}\0{sha256(path)}\n".encode())
    return total.hexdigest()[:12]


def app_id(app):
    """The ID inside an .apk or .ipa, whatever the file is called."""
    with zipfile.ZipFile(app) as inside:
        bundle = next((name for name in inside.namelist() if name.endswith(("assets/index.android.bundle", ".app/main.jsbundle"))), None)
        found = re.findall(MARK.encode() + rb"([0-9a-f]{12})", inside.read(bundle)) if bundle else []
    return found[0].decode() if len(set(found)) == 1 else None


def pinned():
    versions = (ROOT / "scripts/used_version.sh").read_text()
    commit = re.search(r'^LLAMA_CPP_COMMIT="(\w+)"', versions, re.M).group(1)
    here = run("git", "-C", ROOT / "cpp/llama.cpp", "rev-parse", "HEAD").strip()
    if here != commit:
        sys.exit(f"cpp/llama.cpp is at {here}, scripts/used_version.sh says {commit}")
    if run("git", "-C", ROOT / "cpp/llama.cpp", "status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("cpp/llama.cpp has changed files")
    return commit[:9].encode()


def model_file(name):
    file, url, wanted = MODELS[name]
    path = ROOT / "build/models" / file
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        print(f"downloading {file}")
        urllib.request.urlretrieve(UNSLOTH + url, part)
        part.rename(path)
    if sha256(path) != wanted:
        sys.exit(f"{path} is not the file it should be")
    return path


def check(problems, what):
    if problems:
        sys.exit(f"{what} is NOT what was built:\n  " + "\n  ".join(problems))


# --- Android

def newest(pattern):
    found = sorted(SDK.glob(pattern), key=lambda path: [int(part) for part in re.findall(r"\d+", str(path.relative_to(SDK)))])
    if not found:
        sys.exit(f"{SDK}/{pattern} is missing")
    return found[-1]


def readelf(option, library):
    ndk = re.search(r'NDK_VERSION="([\d.]+)"', (ROOT / "scripts/used_version.sh").read_text())
    tool = newest(f"ndk/{ndk.group(1) if ndk else '29*'}/toolchains/llvm/prebuilt/*/bin/llvm-readelf")
    return run(tool, option, library)


def build_id(library):
    """Survives stripping, so a library in an app can be compared with the file it came from."""
    found = re.search(r"Build ID: (\w+)", readelf("-nW", library))
    return found.group(1) if found else None


def content_id(library):
    """For the NPU's own libraries, which have no build ID: everything that is loaded, without the header, because
    stripping changes that."""
    known = build_id(library)
    if known:
        return known
    data, total = Path(library).read_bytes(), hashlib.sha256()
    for start, size in re.findall(r"LOAD +(0x\w+) 0x\w+ 0x\w+ (0x\w+)", readelf("-lW", library)):
        total.update(data[max(int(start, 16), 64):int(start, 16) + int(size, 16)])
    return total.hexdigest()


def android_problems(apk, app, without=(), compiled=None):
    problems = [] if app_id(apk) == app else [f"the ID in it is {app_id(apk)}, not {app}"]
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(apk) as inside:
        packed = {Path(name).name: name for name in inside.namelist() if name.startswith("lib/arm64-v8a/")}
        for library in sorted(JNI_LIBS.glob("*.so")):
            left_out = any(fnmatch.fnmatch(library.name, pattern) for pattern in without)
            if library.name == "libggml-vulkan.so":
                continue
            if left_out or library.name not in packed:
                if left_out == (library.name in packed):
                    problems.append(f"{library.name} is {'still' if left_out else 'not'} in it")
                continue
            if content_id(inside.extract(packed[library.name], folder)) != content_id(library):
                problems.append(f"{library.name} is another build than the one in jniLibs")
        for name in packed:
            if name.startswith(("libggml", "libllama")) and not (JNI_LIBS / name).exists():
                problems.append(f"{name} is in it but not in jniLibs")
        ours = inside.extract(packed["libRNLlamaCpp.so"], folder)
        if compiled and build_id(ours) != build_id(compiled):
            problems.append("libRNLlamaCpp.so is not the one just compiled")
        if pinned() not in Path(ours).read_bytes():
            problems.append("libRNLlamaCpp.so is for another llama.cpp")
    if pinned() not in (JNI_LIBS / "libggml-base.so").read_bytes():
        problems.append("jniLibs are for another llama.cpp")
    return problems


def build_android(app):
    for folder in (ANDROID / ".cxx", ANDROID / "build", EXAMPLE / "android/build", ROOT / "android/.cxx", ROOT / "android/build"):
        shutil.rmtree(folder, ignore_errors=True)
    run("./gradlew", "app:assembleRelease", "--no-build-cache", "--max-workers=4", "-PreactNativeArchitectures=arm64-v8a", cwd=EXAMPLE / "android",
        log=APPS / "android.log")
    compiled = [path for path in (ANDROID / "build/intermediates/cxx").rglob("obj/arm64-v8a/libRNLlamaCpp.so")]
    if len(compiled) != 1:
        sys.exit(f"expected one compiled libRNLlamaCpp.so, found {len(compiled)}")
    apk = ANDROID / "build/outputs/apk/release/app-release.apk"
    check(android_problems(apk, app, compiled=compiled[0]), apk)
    return apk


def pack_android(apk, app, model, without):
    """The same app with the chosen model and without some libraries. Nothing else differs."""
    name = "-".join([app, model] + ["without-" + re.sub(r"\W+", "", pattern) for pattern in without])
    out, tools = APPS / f"{name}.apk", newest("build-tools/*.*.*[0-9]/zipalign").parent
    out.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=APPS) as folder:
        work, packed = Path(folder) / "work.apk", Path(folder) / "aligned.apk"
        shutil.copy(apk, work)
        with zipfile.ZipFile(work) as inside:
            gone = [entry for entry in inside.namelist() if entry.endswith(".gguf")
                    or entry.startswith("lib/") and not entry.startswith("lib/arm64-v8a/")
                    or entry.startswith("lib/") and any(fnmatch.fnmatch(Path(entry).name, pattern) for pattern in without)]
        run("zip", "-q", "-d", work, *gone)
        assets = Path(folder) / "assets"
        assets.mkdir()
        file = model_file(model)
        os.link(file, assets / file.name)
        run("zip", "-q", "-0", work, f"assets/{file.name}", cwd=folder)
        run(tools / "zipalign", "-P", "16", "4", work, packed)
        run(tools / "apksigner", "sign", "--ks", ANDROID / "debug.keystore", "--ks-pass", "pass:android", packed)
        run(tools / "apksigner", "verify", packed)
        run(tools / "zipalign", "-c", "-P", "16", "4", packed)
        check(android_problems(packed, app, without), out)
        packed.rename(out)
    with zipfile.ZipFile(out) as inside:
        print("  " + "\n  ".join(sorted(Path(entry).name for entry in inside.namelist() if re.search(r"lib(ggml|llama|RN)|\.gguf", entry))))
    return out


# --- iOS

def uuid(binary):
    return re.findall(r"UUID: ([\w-]+)", run("xcrun", "dwarfdump", "--uuid", binary))


def build_ios():
    shutil.rmtree(IOS_BUILD, ignore_errors=True)
    run("xcodebuild", "-workspace", "llamarnexample.xcworkspace", "-scheme", "llamarnexample", "-configuration", "Release", "-sdk", "iphoneos",
        "-destination", "generic/platform=iOS", "-derivedDataPath", IOS_BUILD, "-jobs", "6", "CODE_SIGNING_ALLOWED=NO", "CODE_SIGNING_REQUIRED=NO", "build",
        cwd=EXAMPLE / "ios", log=APPS / "ios.log")
    return IOS_BUILD / "Build/Products/Release-iphoneos/llamarnexample.app"


def pack_ios(built, app, model):
    out = APPS / f"{app}-{model}.ipa"
    out.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(dir=APPS) as folder:
        packed = Path(folder) / "Payload" / built.name
        run("ditto", "--clone", built, packed)
        for file in packed.glob("*.gguf"):
            file.unlink()
        file = model_file(model)
        run("cp", "-c", file, packed / file.name)
        run("zip", "-q", "-0", "-r", "app.ipa", "Payload", cwd=folder)
        done, problems = Path(folder) / "app.ipa", []
        if app_id(done) != app:
            problems.append(f"the ID in it is {app_id(done)}, not {app}")
        if uuid(packed / "Frameworks/llama.framework/llama") != uuid(FRAMEWORK):
            problems.append("llama.framework is another build than the one in ios/libs")
        if uuid(packed / packed.stem) != uuid(built / built.stem):
            problems.append("the program is not the one just linked")
        if pinned() not in (packed / packed.stem).read_bytes():
            problems.append("our code in it is for another llama.cpp")
        if pinned() not in FRAMEWORK.read_bytes():
            problems.append("ios/libs is for another llama.cpp")
        check(problems, out)
        done.rename(out)
    return out


def main():
    options = argparse.ArgumentParser(usage=__doc__)
    options.add_argument("platforms", nargs="+", choices=("android", "ios"))
    options.add_argument("--model", choices=MODELS, default="Q4_0")
    options.add_argument("--without", action="append", default=[])
    options.add_argument("--from", dest="source", type=Path)
    args = options.parse_args()
    if "ios" in args.platforms and (args.without or args.source):
        sys.exit("--without and --from are for Android")
    APPS.mkdir(parents=True, exist_ok=True)
    pinned()

    if args.source:
        app = source_id()
        if app_id(args.source) != app:
            sys.exit(f"{args.source.name} was built from {app_id(args.source)}, the code is now {app}: build it again")
        print(pack_android(args.source, app, args.model, args.without))
        return

    shutil.rmtree(ROOT / "lib", ignore_errors=True)  # the app takes the library's JavaScript from there
    run("npm", "run", "prepare", log=APPS / "prepare.log")
    if "ios" in args.platforms:
        run("pod", "install", cwd=EXAMPLE / "ios", log=APPS / "pods.log")
    app = source_id()
    print(f"building {app}", flush=True)
    (EXAMPLE / "src/app-id.json").write_text(json.dumps({"id": MARK + app}) + "\n")
    model_file(args.model)
    build = {"android": lambda: build_android(app), "ios": build_ios}
    with ThreadPoolExecutor() as pool:
        built = dict(zip(args.platforms, pool.map(lambda platform: build[platform](), args.platforms)))
    if source_id() != app:
        sys.exit("the code changed during the build, build it again")
    for platform, made in built.items():
        print(pack_android(made, app, args.model, args.without) if platform == "android" else pack_ios(made, app, args.model))


if __name__ == "__main__":
    main()
