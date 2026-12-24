"""Energy a phone's processor, GPU and memory use, for perf/run.py usb.

Pixels have a meter on each part and let adb read it, also while they charge. Other phones do not: there the
results have no energy. Display and radio are left out, because they say nothing about this library.
"""
import subprocess

PARTS = {"CPU(BIG)", "CPU(MID)", "CPU(LITTLE)", "GPU", "DDR", "MIF", "INT"}
TRACE = "/data/misc/perfetto-traces/rn-perf"
CONFIG = """buffers { size_kb: 16384 }
data_sources { config { name: "android.power" android_power_config { battery_poll_ms: 250 collect_power_rails: true } } }
duration_ms: %d
"""


def fields(data):
    """The fields of a protobuf message as (number, value)."""
    at = 0

    def number():
        nonlocal at
        value = shift = 0
        while True:
            byte = data[at]
            at += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value

    while at < len(data):
        key = number()
        if key & 7 == 0:
            yield key >> 3, number()
            continue
        size = {1: 8, 5: 4}.get(key & 7) or number()
        yield key >> 3, data[at:at + size]
        at += size


def readings(trace):
    """{part: [(ms since the phone started, microjoules)]} from the PowerRails packets of a Perfetto trace."""
    names, values = {}, {}
    for kind, packet in fields(trace):
        for name, rails in fields(packet) if kind == 1 else ():
            for what, item in fields(rails) if name == 40 else ():
                if what == 1:
                    rail = dict(fields(item))
                    if rail.get(3, b"").decode() in PARTS:
                        names[rail.get(1, 0)] = rail[2].decode()
                elif what == 2:
                    data = dict(fields(item))
                    values.setdefault(data.get(1, 0), []).append((data[2], data[3]))
    return {names[index]: sorted(rows) for index, rows in values.items() if index in names}


def joules(rails, start, end):
    """Energy between two moments, or None without meters."""
    def at(rows, moment):
        for (t0, e0), (t1, e1) in zip(rows, rows[1:]):
            if t0 <= moment <= t1:
                return e0 + (e1 - e0) * (moment - t0) / max(1, t1 - t0)
        return None

    used = [(at(rows, start), at(rows, end)) for rows in rails.values()]
    if not used or any(None in pair for pair in used):
        return None
    return round(sum(last - first for first, last in used) / 1e6, 1)


class Meter:
    """Records while the `with` block runs. Then joules(start, end) takes times of the phone's clock in ms."""

    def __init__(self, adb, max_seconds):
        self.adb, self.max_seconds, self.rails = adb, max_seconds, {}

    def shell(self, command, text=""):
        return subprocess.run([*map(str, self.adb), "shell", command], input=text.encode(), capture_output=True).stdout.decode(errors="replace")

    def __enter__(self):
        now, uptime = self.shell("date +%s%3N; cut -d' ' -f1 /proc/uptime").split()
        self.started = int(now) - float(uptime) * 1000
        said = self.shell(f"perfetto --background --txt -c - -o {TRACE}", CONFIG % (self.max_seconds * 1000)).split()
        self.pid = said[-1] if said and said[-1].isdigit() else None
        return self

    def __exit__(self, *_):
        if self.pid:
            self.shell(f"kill -TERM {self.pid}; while [ -d /proc/{self.pid} ]; do sleep 0.2; done")
            trace = subprocess.run([*map(str, self.adb), "exec-out", "cat", TRACE], capture_output=True).stdout
            self.rails = readings(trace)
            self.shell(f"rm -f {TRACE}")

    def joules(self, start, end):
        return joules(self.rails, start - self.started, end - self.started)
