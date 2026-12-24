"""Write one request's OpenTelemetry console output to results/telemetry/.

mock-a always fails (injected fault), so the trace shows a failed CLIENT span,
a successful fallback CLIENT span on mock-b, and the SERVER span.
Run: .venv/bin/python scripts/telemetry_sample.py
"""

import json
import shutil
import time
import urllib.request

from bench.stack import ROOT, Stack
from bench.study import gw_config

out = ROOT / "results" / "telemetry"
out.mkdir(parents=True, exist_ok=True)
cfg = gw_config(out / "gateway.yaml", telemetry={"exporter": "console", "metric_interval_s": 1.0},
                cache={"exact_enabled": False})
st = Stack(out / "logs")
try:
    st.mock("mock-a", 9001, "configs/mock-realistic.yaml", 1, extra=["--error-rate", "1.0"])
    st.mock("mock-b", 9002, "configs/mock-realistic.yaml", 1)
    st.gateway(cfg)
    body = {"model": "cheap", "max_tokens": 40, "stream": True,
            "messages": [{"role": "user", "content": "telemetry sample"}]}
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"content-type": "application/json", "x-mock-tokens": "12",
                 "traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"})
    with urllib.request.urlopen(req, timeout=30) as r:
        r.read()
    time.sleep(7)  # let the batch span processor and metric reader flush
finally:
    st.stop()
shutil.copy(out / "logs" / "gateway.log", out / "console_sample.txt")
print((out / "console_sample.txt").read_text()[:400])
