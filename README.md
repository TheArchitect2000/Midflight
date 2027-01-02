# MidFlight

An LLM router that switches from a small model to a large model in the middle of an answer.

MidFlight runs your self-hosted open-weight small model and reads one layer of its hidden state at
checkpoints while it writes (32, 64, 128 and 256 tokens, and the end). A probe estimates the chance that
the answer will be wrong. When that passes a threshold, MidFlight stops the small model and sends the
request to your large model, or returns it flagged so you can send it to a person or a fallback.
Thresholds are set by calibration on your own labelled requests, for an error limit you choose.

## Install

| | |
|---|---|
| Python library | `pip install midflight` (add `[server]` for the HTTP server) |
| Docker image | `ghcr.io/thearchitect2000/midflight` |
| AWS | [`deploy/aws/deploy-aws.sh`](deploy/aws) |

Requirements: Python 3.10+, PyTorch 2.5+, a GPU with enough memory for the small model (about 16 GB
for a 7B model in bf16). CPU and Apple silicon work for testing.

## Python library

```python
from midflight import Router, OpenAICompatible

router = Router.from_pretrained(
    probe="qwen2.5-7b-math",                      # built-in probe, or a path to your own
    alpha=0.05,                                   # error limit the probe is calibrated for
    large=OpenAICompatible("https://api.openai.com/v1", "gpt-4.1", api_key="..."),
)
res = router.generate("Find the remainder when 2^100 is divided by 7.")
print(res.route, res.small_tokens, res.text)      # route: "small", "large" or "flagged"
```

`Router(model, tokenizer, probe, ...)` also takes a Hugging Face model and tokenizer you have already
loaded. Use `on_flag="flag"` instead of a large model to get flagged requests back (`route="flagged"`).

## Docker

```bash
docker run --gpus all -p 8000:8000 -v midflight-hf:/data/hf \
  -e LARGE_BASE_URL=https://api.openai.com/v1 -e LARGE_MODEL=gpt-4.1 \
  -e LARGE_API_KEY=... -e MIDFLIGHT_API_KEY=choose-a-key \
  ghcr.io/thearchitect2000/midflight:0.2.1
```

The small model downloads to `/data/hf` on first start; keep that volume between runs. Then call it
like any OpenAI-compatible endpoint:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="choose-a-key")
r = client.chat.completions.create(model="midflight", messages=[{"role": "user", "content": "..."}])
print(r.choices[0].message.content, r.model_extra["midflight"])   # {"route": "small", ...}
```

The same server runs without Docker: `pip install "midflight[server]"` then `midflight serve`.

### Endpoints

| Endpoint | |
|---|---|
| `POST /v1/chat/completions` | Chat request. The response has a `midflight` object (`route`, `small_tokens`, `checkpoint`, `score`, `alpha`) and an `x-midflight-route` header. Non-streaming only for now. |
| `GET /v1/models` | The served model name. |
| `GET /healthz` | The process is up. |
| `GET /readyz` | The small model is loaded (503 while it downloads). |
| `GET /metrics` | Prometheus counters by route. |

Requests are handled one at a time per instance. Replies are greedy (temperature 0), which is how the
probes are calibrated. Prompts and answers are not logged.

### Configuration

| Variable | Default | |
|---|---|---|
| `PROBE` | `qwen2.5-7b-math` | Built-in probe name or path to a probe file. `midflight probes` lists the built-in ones. |
| `SMALL_MODEL` | the probe's model | Hugging Face id or local folder. Must match the model the probe was trained for. |
| `ALPHA` | `0.05` | Error limit. The probe must be calibrated for it. |
| `ON_FLAG` | `forward` | `forward` to the large model, or `flag` to return a flagged reply. |
| `LARGE_BASE_URL`, `LARGE_MODEL` | | OpenAI-compatible endpoint for flagged requests. |
| `LARGE_API_KEY` | | Key for the large model. |
| `MIDFLIGHT_API_KEY` | | If set, clients must send it as a bearer token. |
| `FLAG_MESSAGE` | | Reply text for flagged requests when `ON_FLAG=flag`. |
| `PROMPT_TEMPLATE` | the probe's | Template with `{question}` applied to the last user message before the small model runs. |
| `MAX_NEW_TOKENS` | `1024` | Most tokens the small model may write. |
| `MODEL_NAME` | `midflight` | Model name reported to clients. |
| `DEVICE` | best available | `cuda`, `mps` or `cpu`. |

Any `*_API_KEY` can be given as a file instead: `LARGE_API_KEY_FILE`, `MIDFLIGHT_API_KEY_FILE`.

## AWS

Please [contact us](https://fidesinnova.io/contact.html) before you use the AWS script.

`deploy/aws/deploy-aws.sh` creates one GPU instance (default `g6.xlarge`) in your account with the
container running, a security group with no inbound rules, an encrypted disk, and Secrets Manager
secrets for the keys. You reach it through Systems Manager port forwarding. It prints the hourly price
and asks before creating anything. `deploy/aws/destroy-aws.sh` removes all of it.

```bash
cd deploy/aws
LARGE_BASE_URL=https://api.openai.com/v1 LARGE_MODEL=gpt-4.1 ./deploy-aws.sh
```

Needs the AWS CLI (signed in) and the Session Manager plugin.

## Calibration

The built-in probes are calibrated for Qwen2.5-7B-Instruct on math word problems and on
multiple-choice knowledge questions. For your own traffic, recalibrate the thresholds:

```bash
midflight collect requests.jsonl scored.jsonl --probe qwen2.5-7b-math --grader boxed
midflight calibrate scored.jsonl --probe qwen2.5-7b-math --alpha 0.05 --out my-probe.joblib
PROBE=my-probe.joblib midflight serve
```

See [docs/calibrate.md](docs/calibrate.md) for the file formats, and for training a probe for a
different small model.

## Limits

- The small model must be open-weight and run in the same process; hosted APIs don't expose hidden
  states. The large model can be anything with an OpenAI-compatible API.
- The error limit holds on average for requests like the calibration set. Recalibrate when your
  traffic, prompt or model changes.
- Hugging Face Transformers backend. No streaming and no vLLM backend yet.

## Development

```bash
pip install -e ".[dev]"
pytest
```

`escalate/` holds the probe training and evaluation pipeline.

## Support

Calibration on your traffic, integration help and support plans: [fidesinnova.io/midflight](https://fidesinnova.io/midflight).

## License

Apache License 2.0. See [LICENSE](LICENSE).
