"""midflight serve | collect | calibrate | probes

Every `serve` option can also be set with an environment variable (shown in --help), which is how
the Docker image is configured. Secrets can be passed as files: LARGE_API_KEY_FILE, MIDFLIGHT_API_KEY_FILE.
"""
import argparse
import json
import logging
import os
import sys

from . import __version__


def env(name, default=None):
    v = os.environ.get(name)
    if v is None and os.environ.get(name + "_FILE"):
        with open(os.environ[name + "_FILE"]) as f:
            v = f.read().strip()
    return default if v in (None, "") else v


def add_router_args(p):
    p.add_argument("--small-model", default=env("SMALL_MODEL"),
                   help="Hugging Face model id or folder (SMALL_MODEL); default: the model the probe was trained for")
    p.add_argument("--probe", default=env("PROBE", "qwen2.5-7b-math"),
                   help="built-in probe name or path to a probe.joblib (PROBE)")
    p.add_argument("--alpha", type=float, default=float(env("ALPHA", "0.05")),
                   help="error limit: share of wrong answers allowed without a flag (ALPHA)")
    p.add_argument("--max-new-tokens", type=int, default=int(env("MAX_NEW_TOKENS", "1024")),
                   help="most tokens the small model may write (MAX_NEW_TOKENS)")
    p.add_argument("--template", default=env("PROMPT_TEMPLATE"),
                   help="prompt template with {question}; default: the one the probe was trained with (PROMPT_TEMPLATE)")
    p.add_argument("--device", default=env("DEVICE"), help="cuda, mps or cpu (DEVICE); default: the best available")


def build_router(a, need_large=True):
    from .fallback import OpenAICompatible
    from .router import Router
    large = None
    if getattr(a, "large_base_url", None):
        large = OpenAICompatible(a.large_base_url, a.large_model, env("LARGE_API_KEY"))
    on_flag = getattr(a, "on_flag", "flag")
    kw = dict(alpha=a.alpha, large=large, on_flag=on_flag, max_new_tokens=a.max_new_tokens,
              flag_message=getattr(a, "flag_message", None), device=a.device)
    if a.template:
        kw["template"] = a.template
    return Router.from_pretrained(a.small_model, a.probe, **kw)


def cmd_serve(a):
    import uvicorn
    from .server import create_app
    if a.on_flag == "forward" and not (a.large_base_url and a.large_model):
        sys.exit("ON_FLAG=forward needs LARGE_BASE_URL and LARGE_MODEL (or use ON_FLAG=flag)")
    app = create_app(lambda: build_router(a), model_name=a.model_name, api_key=env("MIDFLIGHT_API_KEY"))
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


def cmd_collect(a):
    from .calibrate import collect
    a.on_flag = "flag"
    collect(build_router(a), a.requests, a.out, a.grader, a.max_new_tokens)


def cmd_calibrate(a):
    from .calibrate import calibrate
    from .router import load_probe
    probe, template = load_probe(a.probe)
    bundle = dict(probe.b)
    if template:
        bundle["template"] = template
    report = calibrate(bundle, a.scored, a.alpha, a.out)
    print(json.dumps(report, indent=1))
    if report["requests"] < 1000:
        print(f"warning: only {report['requests']} labelled requests; use a few thousand for a reliable limit",
              file=sys.stderr)
    print(f"wrote {a.out}; check it on held-out requests before you rely on it", file=sys.stderr)


def cmd_probes(a):
    from .router import BUILTIN_PROBES
    for name, spec in BUILTIN_PROBES.items():
        print(f"{name:24s} {spec['about']}")


def main(argv=None):
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO").upper(),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(prog="midflight", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"midflight {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the OpenAI-compatible server")
    add_router_args(s)
    s.add_argument("--on-flag", default=env("ON_FLAG", "forward"), choices=["forward", "flag"],
                   help="forward flagged requests to the large model, or return them flagged (ON_FLAG)")
    s.add_argument("--large-base-url", default=env("LARGE_BASE_URL"),
                   help="OpenAI-compatible base URL of the large model, e.g. https://api.openai.com/v1 (LARGE_BASE_URL)")
    s.add_argument("--large-model", default=env("LARGE_MODEL"), help="large model name (LARGE_MODEL)")
    s.add_argument("--flag-message", default=env("FLAG_MESSAGE"),
                   help="reply sent for flagged requests when ON_FLAG=flag (FLAG_MESSAGE)")
    s.add_argument("--model-name", default=env("MODEL_NAME", "midflight"), help="model name clients send (MODEL_NAME)")
    s.add_argument("--host", default=env("HOST", "127.0.0.1"))
    s.add_argument("--port", type=int, default=int(env("PORT", "8000")))
    s.set_defaults(fn=cmd_serve)

    c = sub.add_parser("collect", help="run the small model on your requests and record probe scores")
    add_router_args(c)
    c.add_argument("requests", help="JSONL: {\"messages\": [...]} or {\"prompt\": ...}, optional \"reference\"")
    c.add_argument("out", help="output JSONL with answers and scores")
    c.add_argument("--grader", choices=["boxed", "exact"], help="mark answers right or wrong against \"reference\"")
    c.set_defaults(fn=cmd_collect)

    k = sub.add_parser("calibrate", help="set thresholds for your error limits from labelled scores")
    k.add_argument("scored", help="JSONL from `midflight collect`, every row with \"correct\": true/false")
    k.add_argument("--probe", default="qwen2.5-7b-math", help="the probe used in collect")
    k.add_argument("--alpha", type=float, nargs="+", default=[0.05], help="one or more error limits")
    k.add_argument("--out", required=True, help="where to write the calibrated probe")
    k.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("probes", help="list the built-in probes")
    p.set_defaults(fn=cmd_probes)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
