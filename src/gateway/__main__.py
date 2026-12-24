"""Run the gateway: python -m gateway --config configs/gateway.yaml --port 8080"""

from __future__ import annotations

import argparse
import logging
import os


def main() -> None:
    ap = argparse.ArgumentParser(prog="llm-gateway")
    ap.add_argument("--config", default=os.environ.get("GATEWAY_CONFIG", "configs/gateway.yaml"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--log-level", default="warning")
    args = ap.parse_args()
    os.environ["GATEWAY_CONFIG"] = args.config
    logging.basicConfig(level=args.log_level.upper())

    import uvicorn

    from .app import create_app
    from .config import load_config

    app = create_app(load_config(args.config))
    # One worker on purpose: rate limits, caches and idempotency state live in this
    # process. See README "Limitations".
    uvicorn.run(app, host=args.host, port=args.port, loop="uvloop", http="httptools",
                access_log=False, log_level=args.log_level, backlog=8192,
                timeout_keep_alive=30)


if __name__ == "__main__":
    main()
