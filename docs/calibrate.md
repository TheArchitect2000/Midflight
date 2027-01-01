# Calibrate Midflight on your own traffic

A probe only keeps its error limit on traffic like the data it was calibrated on. To use Midflight on your
own model pair and requests:

1. **Collect labelled requests.** About 2,500 to 3,000 for calibration and about as many again for
   training, each with your small model's answer marked right or wrong. Split them into train, dev, cal
   and test files (`python -m escalate.make_splits` shows the format).
2. **Fit the projection** on a sample of the small model's token states:
   `python -m escalate.trace sample splits/<name>/train.jsonl --n 800`
3. **Record the probe features** for every split:
   `python -m escalate.trace trace splits/<name>/{train,dev,cal,test}.jsonl`
4. **Get the large model's answers** for the cal and test sets (any OpenAI-compatible endpoint, set
   `LARGE_API_*`): `python -m escalate.large splits/<name>/cal.jsonl runs/<name>_cal.large.jsonl`
5. **Train the probe and set the thresholds:** `python -m escalate.probe runs <name> --group geom`
6. **Check it on held-out data:** `python -m escalate.evaluate runs <name>`. It reports accuracy, the share
   of requests sent on, compute, and the wrong-answer rate against your limit.

Set `SMALL_MODEL` to your model. `./smoke.sh` runs the whole pipeline on a laptop with Qwen2.5-0.5B and tiny
splits to check the setup; its numbers mean nothing.

Fides Innova can run this for you in two weeks: https://fidesinnova.io/contact.html
