import json
import os
import shutil
import threading
import time
from pathlib import Path

import requests

OUT = Path("/app/output")


class Stop(Exception):
    pass


class Hub:
    def __init__(self, run):
        self.run = run
        self.http = requests.Session()
        self.http.headers["X-Run"] = run
        self.url = os.environ["HUB"]
        self.start = int(os.environ["START"])
        self.limit = int(os.environ["LIMIT"])
        self.lock = threading.Lock()
        self.reason = None
        self.http.headers["X-Key"] = self.post("/bootstrap", {})["key"]

    def post(self, path, data):
        for i in range(4):
            try:
                with self.lock:
                    r = self.http.post(self.url + path, json=data, timeout=7)
                    r.raise_for_status()
                    return r.json()
            except requests.RequestException:
                if i == 3:
                    raise Stop("telemetry lost") from None
                time.sleep(1 + i)

    def elapsed(self):
        return time.time() - self.start

    def guard(self):
        if self.reason:
            raise Stop(self.reason)
        if self.elapsed() >= self.limit:
            raise Stop("time limit")
        if any(shutil.disk_usage(p).free < 5 * 2**30 for p in (OUT, "/tmp")):
            raise Stop("disk limit")

    def emit(self, event, **fields):
        data = dict(event=event, elapsed_s=round(self.elapsed(), 2), **fields)
        print(json.dumps(data, allow_nan=False), flush=True)
        if self.post("/report", data)["stop"]:
            self.reason = "remote stop"
        self.guard()

    def check(self, **fields):
        self.guard()
        if self.post("/report", dict(event="poll", elapsed_s=self.elapsed(), **fields))[
            "stop"
        ]:
            self.reason = "remote stop"
        self.guard()

    def watchdog(self):
        while True:
            time.sleep(20)
            try:
                self.check()
            except Stop as e:
                self.reason = str(e)
                return
