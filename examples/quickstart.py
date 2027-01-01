"""Answer one question with Midflight.

    pip install midflight
    python examples/quickstart.py "Find the remainder when 2^100 is divided by 7."

Set LARGE_BASE_URL, LARGE_MODEL and LARGE_API_KEY to forward flagged answers to your large model;
without them, flagged answers come back with route "flagged". Needs about 16 GB of GPU or
Apple-silicon memory for the 7B small model.
"""
import os
import sys

from midflight import OpenAICompatible, Router

large = None
if os.environ.get("LARGE_BASE_URL"):
    large = OpenAICompatible(os.environ["LARGE_BASE_URL"], os.environ["LARGE_MODEL"], os.environ.get("LARGE_API_KEY"))

router = Router.from_pretrained(probe="qwen2.5-7b-math", alpha=0.05, large=large,
                                on_flag="forward" if large else "flag")
question = sys.argv[1] if len(sys.argv) > 1 else "Find the remainder when 2^100 is divided by 7."
res = router.generate(question)
print(f"route: {res.route}  small-model tokens: {res.small_tokens}  checkpoint: {res.checkpoint}")
print(res.text)
