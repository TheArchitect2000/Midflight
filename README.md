# Midflight

**Use your small LLM for most requests. Catch the answers it gets wrong.**

Midflight reads the internal state of your self-hosted, open-weight small model, on the question or
while it writes, and flags answers that are likely to be wrong before they reach your user. You decide
what happens to a flagged request: send it to your large model, send it to a person, or return a fallback.

Free and open source (Apache 2.0). Runs on your own platform, next to your own models.

- Website: [fidesinnova.io/midflight](https://fidesinnova.io/midflight)
- Calibration, support and training: [Fides Innova](https://fidesinnova.io/contact.html)

## Why Midflight

| | Typical LLM routers | Midflight |
|---|---|---|
| What "good" means | Predicted quality for this kind of request, traded against price | This answer is right, with wrong answers kept under your limit |
| When it decides | Once, before the answer starts | Before the answer, or at checkpoints while it is written |
| Can it switch mid-answer? | No | Yes, to your large model, a reviewer or a fallback |
| What it reads | The request text | Your small model's internal state |
| Where it runs | Usually a hosted service you pay per request | Your own platform, free |

- **Correctness, not predicted quality.** You choose an error limit, for example 5%. Midflight is
  calibrated on labelled requests from your own traffic so that the share of wrong answers your small
  model returns stays under that limit on average.
- **Switch mid-answer.** When an answer starts to go wrong, Midflight stops the small model and hands the
  request on at once, instead of waiting for the full answer.
- **No per-request fees.** There is no hosted API in the path. You run it.

## Quickstart

```bash
git clone https://github.com/TheArchitect2000/Midflight.git
cd Midflight
pip install -e .
python examples/quickstart.py "Find the remainder when 2^100 is divided by 7."
```

The example runs Qwen2.5-7B-Instruct token by token with the probe in `live/math_geom/`, which was
trained and calibrated for that model on math questions at a 5% error limit. It needs about 16 GB of GPU
or Apple-silicon memory. Replace `ask_large_model()` with a call to your own large model.

The core API:

```python
from midflight import Probe

probe = Probe.load("live/math_geom/probe.joblib")
rec = probe.attach(model)               # hook on the layer the probe reads
# generate token by token; call rec.record() after each step, then:
if probe.should_escalate(rec.states, alpha=0.05, finished=finished):
    ...                                 # large model, reviewer or fallback
```

## How it works

1. **Read.** A small probe reads your small model's hidden state on the question, or at 32, 64, 128 and
   256 generated tokens and at the end. It costs about 2% of generation time.
2. **Score.** The probe estimates the chance that the final answer will be wrong.
3. **Act.** If the score passes the threshold, the request is flagged at once. Otherwise the small model
   answers.
4. **Calibrate.** The thresholds are set with conformal risk control on a few thousand labelled requests
   from your own traffic, so wrong answers kept on the small model stay under your limit on average.

Two modes share the same error limit. **Question mode** decides before the small model writes anything.
**In-flight mode** decides while it writes. In our tests in-flight mode cost less when the small model was
usually right, and question mode cost less on harder requests. Calibration tells you which one to run.

## What to expect

In benchmark tests with Qwen2.5 models (0.5B to 32B) on public math and knowledge questions, at a 5% error
limit:

| Your small model is right on | Requests kept on the small model | Compute vs. always using the large model |
|---|---|---|
| about 70% of requests | about 55% | about two thirds |
| about half | about 25 to 30% | 0.80 to 0.88 |
| under a third | 5 to 16% | 0.91 to 0.97 |

Accuracy was usually 2 to 4 points below always using the large model, and in one test slightly above.
The saving depends most on how often your small model is already right, so measure that first.

## Calibrate on your own traffic

See [docs/calibrate.md](docs/calibrate.md). In short: collect a few thousand requests with the small
model's answers marked right or wrong, record the probe features, train the probe and set the thresholds
for your limit. Fides Innova can do this for you in two weeks.

## Limits

- The small model must be open-weight and self-hosted; closed APIs don't expose hidden states. The large
  model can be anything, including an API.
- Tested with the Qwen2.5 family so far. Other families need their own calibration, which checks them.
- The error limit holds on average over requests like the calibration set. Recalibrate when your traffic
  changes.
- Runs with Hugging Face Transformers today. A vLLM plugin and a LiteLLM integration are next.

## Repository layout

| Path | What is in it |
|---|---|
| `live/trajescalate/` | The `midflight` package: runtime probe, features, calibration |
| `live/*/probe.joblib` | Calibrated example probes for Qwen2.5-7B-Instruct |
| `examples/` | Quickstart |
| `escalate/` | Training and evaluation pipeline (trace, probe, calibrate, evaluate) |
| `docs/` | Calibration guide and the full benchmark pipeline |
| `results/` | Benchmark result files |

## Support

Midflight is free. If you want it calibrated on your traffic, integrated into your serving stack,
supported over time, or your team trained on it, contact
[Fides Innova](https://fidesinnova.io/contact.html).

## License

Apache License 2.0. See [LICENSE](LICENSE).
