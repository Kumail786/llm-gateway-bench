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
    ap.add_argument("--check-config", action="store_true",
                    help="validate the config file, print a summary and exit")
    ap.add_argument("--graceful-timeout", type=float, default=30.0,
                    help="on SIGTERM, seconds to wait for open streams before exiting")
    ap.add_argument("--workers", type=int, default=1,
                    help="uvicorn worker processes; >1 requires state.backend: redis")
    args = ap.parse_args()
    os.environ["GATEWAY_CONFIG"] = args.config
    logging.basicConfig(level=args.log_level.upper())

    import uvicorn

    from .config import load_config

    try:
        cfg = load_config(args.config)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"invalid config {args.config}: {e}") from e
    if args.check_config:
        print(f"config OK: {len(cfg.providers)} providers, {len(cfg.models)} models, "
              f"{len(cfg.tenants)} tenants, state={cfg.state.backend}, "
              f"telemetry={cfg.telemetry.exporter}")
        return
    if args.workers > 1 and cfg.state.backend != "redis":
        raise SystemExit("--workers > 1 needs state.backend: redis; in-memory rate limits, "
                         "caches and idempotency would differ per worker")
    common = dict(host=args.host, port=args.port, loop="uvloop", http="httptools",
                  access_log=False, log_level=args.log_level, backlog=8192,
                  timeout_keep_alive=30, timeout_graceful_shutdown=args.graceful_timeout)
    if args.workers > 1:
        uvicorn.run("gateway.app:app_from_env", factory=True, workers=args.workers, **common)
    else:
        from .app import create_app

        uvicorn.run(create_app(cfg), **common)


if __name__ == "__main__":
    main()
