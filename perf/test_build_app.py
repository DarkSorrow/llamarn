"""python3 -m unittest discover perf"""
import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import build_app
import compare
import run

ROW = '{"device":"phone","app":"%s","chat_model":"small"}'


class SourceId(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in ("cpp/rn-device.cpp", "src/index.tsx", "perf/cases.js", "package.json",
                     "cpp/llama.cpp/common/chat.cpp", "android/src/main/jniLibs/arm64-v8a/libllama.so",
                     "ios/libs/llama.xcframework/ios-arm64/llama.framework/llama"):
            self.write(name, "1")
        self.before = build_app.source_id(self.root)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_changes_with_everything_that_goes_into_the_app(self):
        for name in ("cpp/rn-device.cpp", "src/index.tsx", "perf/cases.js", "package.json", "cpp/new.h",
                     "cpp/llama.cpp/common/chat.cpp", "android/src/main/jniLibs/arm64-v8a/libllama.so",
                     "ios/libs/llama.xcframework/ios-arm64/llama.framework/llama"):
            with self.subTest(name):
                known = build_app.source_id(self.root)
                self.write(name, "2")
                self.assertNotEqual(build_app.source_id(self.root), known)

    def test_stays_with_build_outputs_tests_and_documents(self):
        for name in ("android/build/x.so", "android/.cxx/x.o", "android/generated/x.h", "ios/generated/x.h",
                     "example/android/app/build/x.apk", "example/android/app/.cxx/x.o", "example/ios/Pods/x.h",
                     "example/ios/build/x.h", "example/node_modules/x.js", "example/src/app-id.json",
                     "cpp/tests/x.cpp", "cpp/llama.cpp/build-apple/x.o", "lib/module/index.js", "build/x", "GPU.md"):
            with self.subTest(name):
                self.write(name, "2")
                self.assertEqual(build_app.source_id(self.root), self.before)

    def test_a_moved_line_between_two_files_counts(self):
        self.write("cpp/a.cpp", "12")
        self.write("cpp/b.cpp", "3")
        known = build_app.source_id(self.root)
        self.write("cpp/a.cpp", "1")
        self.write("cpp/b.cpp", "23")
        self.assertNotEqual(build_app.source_id(self.root), known)


class Guard(unittest.TestCase):
    def app(self, app_id):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "app.apk"
        with zipfile.ZipFile(path, "w") as out:
            out.writestr("assets/index.android.bundle", b"\0\1" + (build_app.MARK + app_id).encode() + b"\2")
        return path

    def test_reads_the_id_from_inside_the_app(self):
        self.assertEqual(build_app.app_id(self.app("0123456789ab")), "0123456789ab")

    def test_refuses_an_app_of_other_code(self):
        with self.assertRaises(SystemExit):
            run.current_app(self.app("0123456789ab"))

    def test_refuses_a_result_of_another_app(self):
        log = "\n".join("PERF " + line for line in (ROW % "0123456789ab", '{"case":"chat-cpu"}', '{"done":true}'))
        self.assertEqual(run.parse(log, "0123456789ab")["app"], "0123456789ab")
        self.assertIsNone(run.parse(log, "ba9876543210"))
        self.assertIsNone(run.parse(log.replace('"app":"0123456789ab",', ""), "0123456789ab"))

    def test_an_unfinished_run_shows_what_the_app_did_last(self):
        log = "\n".join(["I ReactNativeJS: loading the model", "I lowmemorykiller: Kill 'llamarn.example'", *["D Other: noise"] * 20])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertIsNone(run.parse(log))
        self.assertIn("loading the model", out.getvalue())
        self.assertIn("lowmemorykiller", out.getvalue())

    def test_the_cut_lines_in_an_iphones_log_do_not_count(self):
        from unittest import mock
        with mock.patch.dict("os.environ"), mock.patch("pathlib.Path.read_text", return_value="bs_username=a\nbs_key=b"):
            import browserstack
        screen = ['PERF {"case":"a"}', "DONE"]
        self.assertEqual(browserstack.with_screen(["app started", "app PERF {\"case\":\"a\\M-b"], screen), ["app started", *screen])

    def test_a_line_that_android_cut_is_read_from_the_screen(self):
        log = "\n".join(("PERF " + ROW % "0123456789ab", 'PERF {"case":"agent","turns":[{"ask":"Where', 'PERF {"done":true}',
                         'agent: {"ask":"Where is it?","right":true}', 'agent: {"ask":"And now?","right":false}',
                         "agent: 1 of 2 right, on cpu, load 0.9 s, cores busy 1.05 for 9.5 s, free 5246 MB"))
        self.assertEqual(run.parse(log, "0123456789ab")["cases"], [{
            "case": "agent", "backend": "cpu", "load_s": 0.9, "cpu_load": 1.05, "cpu_s": 9.5, "free_mb": 5246, "score": "1 of 2",
            "turns": [{"ask": "Where is it?", "right": True}, {"ask": "And now?", "right": False}]}])

    def test_a_line_broken_in_two_is_put_together(self):
        log = "\n".join(("PERF " + ROW % "0123456789ab", '12-26 I/ReactNativeJS(1): PERF {"case":"image-gpu","turns":[{"first', '_word_s":0.28}]}',
                         'PERF {"done":true}'))
        self.assertEqual(run.parse(log, "0123456789ab")["cases"], [{"case": "image-gpu", "turns": [{"first_word_s": 0.28}]}])

    def test_one_unreadable_log_does_not_lose_the_other_phones(self):
        log = "\n".join(("PERF " + ROW % "0123456789ab", 'PERF {"case":"image-gpu","turns":[{"first', 'PERF {"done":true}'))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertIsNone(run.parse(log, "0123456789ab"))
        self.assertIn("NOT SAVED: image-gpu", out.getvalue())


class Libraries(unittest.TestCase):
    """With the real NPU library, where it was built."""
    def setUp(self):
        self.library = build_app.JNI_LIBS / "libggml-htp-v79.so"
        if not self.library.exists():
            self.skipTest("no NPU libraries here")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.copy = Path(folder.name) / "copy.so"

    def test_stripping_does_not_make_it_another_library(self):
        strip = build_app.newest("ndk/29*/toolchains/llvm/prebuilt/*/bin/llvm-strip")
        build_app.run(strip, "--strip-unneeded", "-o", self.copy, self.library)
        self.assertNotEqual(self.copy.stat().st_size, self.library.stat().st_size)
        self.assertEqual(build_app.content_id(self.copy), build_app.content_id(self.library))

    def test_one_other_byte_of_code_does(self):
        data = bytearray(self.library.read_bytes())
        data[500000] ^= 1
        self.copy.write_bytes(data)
        self.assertNotEqual(build_app.content_id(self.copy), build_app.content_id(self.library))
        self.assertNotEqual(build_app.content_id(self.library.with_name("libggml-htp-v81.so")), build_app.content_id(self.library))


class Compare(unittest.TestCase):
    def test_another_model_is_a_problem(self):
        old = {"phone": {"chat_model": "Q4_0", "cases": []}}
        new = json.loads(json.dumps(old).replace("Q4_0", "Q4_K"))
        self.assertEqual(compare.compare(old, old)[1], [])
        self.assertIn("Q4_K", compare.compare(old, new)[1][0])

    def test_another_processor_is_a_problem(self):
        old = {"phone": {"cases": [{"case": "chat-gpu", "backend": "hexagon"}]}}
        new = {"phone": {"cases": [{"case": "chat-gpu", "backend": "opencl"}]}}
        unknown = {"phone": {"cases": [{"case": "chat-gpu"}]}}
        self.assertIn("ran on opencl", compare.compare(old, new)[1][0])
        self.assertEqual(compare.compare(unknown, new)[1], [])


if __name__ == "__main__":
    unittest.main()
