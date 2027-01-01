"""Kaggle runner for the benchmark trace runs.

Runs a list of steps (PCA sample, then trace splits) inside one Kaggle session and stops
launching work before the session limit, so everything finished so far is kept in
/kaggle/working. trace() saves each batch, so the next job picks up where this one stopped
once the previous output is attached (see RUN_ON_KAGGLE_COLAB.md).

Usage: python run_job.py <job>  (job names are in JOBS below)
"""
import os, shutil, subprocess, sys, time

T0 = time.time()
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
BUDGET = float(os.environ.get("BUDGET_HOURS", "8.25")) * 3600   # Kaggle GPU sessions stop at 9 h
SMOKE = os.environ.get("SMOKE") == "1"

MATH = ["math/dev", "math/train:2000", "math/cal", "math/test"]
MMLU = ["mmlu_pro/dev", "mmlu_pro/train:2000", "mmlu_pro/cal", "mmlu_pro/test"]
GSM = ["gsm8k/dev", "gsm8k/train:2000", "gsm8k/cal", "gsm8k/test"]
Q05, Q15 = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"

JOBS = {
    # PCA on hidden states from 400 training questions, then the dev split, then the test split
    "job1": [("sample", "math/train", 400), ("trace", "math/dev", None), ("trace", "math/test", None)],
    "job2": [("trace", "math/cal", None)],
    "job3": [("trace", "math/train", None)],
    # large-model answers: Qwen2.5-32B-Instruct-AWQ served by vLLM on both T4s
    "large1": [("large", "math/cal", None), ("large", "math/test", None)],
    "large2": [("large", "mmlu_pro/cal", None), ("large", "mmlu_pro/test", None)],
    # two-pass trace (fasttrace.py): vLLM writes the answers, then one forward pass reads the features.
    # The split lists are fixed here so a resumed job builds the same batches.
    "fastmath": [("gen", MATH, None), ("feat", MATH, None)],
    "fastmmlu": [("gen", MMLU, None), ("feat", MMLU, None)],
    # a job stopped part way is resumed under a new name with its saved runs attached (RUNS=)
    "fastmath_resume": [("gen", MATH, None), ("feat", MATH, None)],
    # the product probe inside a token-by-token generation loop, against the offline numbers
    "livecheck": [("live", "live", 50)],
    # inputs of the baselines: state of the last prompt token (needs the splits only) and P(True), which
    # needs the answers of fastmath / fastmmlu attached (PREV= or RUNS=)
    "prompts": [("prompt", MATH, None), ("prompt", MMLU, None)],
    "verbalmath": [("verbal", ["math/dev", "math/cal", "math/test"], None)],
    "verbalmmlu": [("verbal", ["mmlu_pro/dev", "mmlu_pro/cal", "mmlu_pro/test"], None)],
    # GSM8K. A fourth item names a smaller small model; its files go to runs/<short name>/.
    # The 7B reuses the PCA basis fit on MATH (as MMLU-Pro did); the smaller models fit their own on
    # 400 GSM8K training answers, since their hidden size differs.
    "gsm7b": [("gen", GSM, None), ("feat", GSM, None)],
    "gsmsmall": [("gen", GSM, None, Q05), ("pca", ["gsm8k/train:400"], None, Q05), ("feat", GSM, None, Q05),
                 ("gen", GSM, None, Q15), ("pca", ["gsm8k/train:400"], None, Q15), ("feat", GSM, None, Q15)],
    "large3": [("large", "gsm8k/cal", None), ("large", "gsm8k/test", None)],
    # MATH and MMLU-Pro with the smaller small models; the 7B's graded answers are the large answers.
    # Each model reuses the PCA basis it fit on GSM8K (gsmsmall), as the 7B reuses its MATH basis.
    "q05mm": [("gen", MATH + MMLU, None, Q05), ("feat", MATH + MMLU, None, Q05)],
    "q15mm": [("gen", MATH + MMLU, None, Q15), ("feat", MATH + MMLU, None, Q15)],
}

# PCA basis shipped with the code: job -> (file, model whose folder gets it, or None for runs/)
PCA_FROM = {"gsm7b": ("pcas/qwen2.5-7b_math.npz", None),
            "q05mm": ("pcas/qwen2.5-0.5b_gsm8k.npz", Q05),
            "q15mm": ("pcas/qwen2.5-1.5b_gsm8k.npz", Q15)}


def short(model):
    return model.split("/")[-1].replace("-Instruct", "").lower()   # e.g. qwen2.5-0.5b

LARGE_MODEL = os.environ.get("LARGE_MODEL", "Qwen/Qwen2.5-32B-Instruct-AWQ")


def start_vllm():
    """Start an OpenAI-compatible vLLM server on localhost and wait until it answers."""
    import urllib.request
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
    log = open("/kaggle/working/vllm.log" if os.path.isdir("/kaggle/working") else "vllm.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                             "--model", LARGE_MODEL, "--tensor-parallel-size", "2", "--dtype", "half",
                             "--max-model-len", "2816", "--gpu-memory-utilization", "0.95", "--port", "8000",
                             "--enforce-eager"],   # CUDA-graph capture crashed on T4s and took KV-cache memory
                            stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):                      # model download and load take several minutes
        if proc.poll() is not None:
            sys.exit("vLLM server exited; see vllm.log")
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:
            time.sleep(10)
    else:
        sys.exit("vLLM server did not start in 30 minutes")
    os.environ.update(LARGE_API_BASE="http://localhost:8000/v1", LARGE_API_KEY="local", LARGE_MODEL=LARGE_MODEL)
    print(f"[{(time.time() - T0) / 3600:.2f} h] vLLM serving {LARGE_MODEL}", flush=True)
    return proc


def find_code():
    for root in ("/kaggle/input", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))):
        for dirpath, dirnames, filenames in os.walk(root):
            if os.path.isdir(os.path.join(dirpath, "escalate")) and os.path.isdir(os.path.join(dirpath, "splits")):
                return dirpath
    sys.exit("code folder with escalate/ and splits/ not found")


def main():
    job = sys.argv[1] if len(sys.argv) > 1 else "job1"
    src = find_code()
    work = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("kaggle_local")
    code = os.path.join(work, "code")
    if not os.path.exists(code):
        shutil.copytree(src, code, ignore=shutil.ignore_patterns(".venv", "runs", "__pycache__"))
    out = os.path.join(work, "runs")
    os.makedirs(out, exist_ok=True)

    # outputs of an earlier job, attached as an input, are copied back so finished batches are skipped
    for dirpath, dirnames, filenames in os.walk("/kaggle/input"):
        if "pca.npz" in filenames and os.path.abspath(dirpath) != os.path.abspath(out):
            shutil.copytree(dirpath, out, dirs_exist_ok=True)
            print("resumed from", dirpath, flush=True)
            break

    steps = JOBS[job]
    if job in PCA_FROM:
        src, m = PCA_FROM[job]
        dest = os.path.join(out, short(m)) if m else out
        os.makedirs(dest, exist_ok=True)
        if not os.path.exists(os.path.join(dest, "pca.npz")):
            shutil.copy(os.path.join(code, src), os.path.join(dest, "pca.npz"))
    feat_needs_pca = any(st[0] == "feat" and len(st) == 3 for st in steps)
    if feat_needs_pca and not os.path.exists(os.path.join(out, "pca.npz")):
        sys.exit("pca.npz not found: attach the earlier runs (PREV= or RUNS=) before a feat step")
    for sp in (sp for st in steps if st[0] == "verbal" for sp in st[1]):
        if not os.path.exists(os.path.join(out, sp.replace("/", "_") + ".small.jsonl")):
            sys.exit(f"answers for {sp} not found: attach the earlier runs (PREV= or RUNS=) before a verbal step")

    large = any(st[0] == "large" for st in steps)
    if large:
        server = start_vllm()
    elif any(st[0] in ("gen", "live", "prompt", "verbal") for st in steps):
        # the transformers that vllm pins loads the 7B model on two T4s; the newest one failed with a CUDA driver error
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm", "datasets>=3.0"], check=True)
        if any(st[0] == "live" for st in steps):
            # the probes were pickled with scikit-learn 1.10; 1.6 cannot load its LogisticRegression
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn==1.10.0"], check=True)
    elif os.path.isdir("/kaggle/working"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.56", "datasets>=3.0"], check=True)

    for mode, split, n, *model in steps:
        env = dict(os.environ)
        step_out = out
        if model:
            env["SMALL_MODEL"] = model[0]
            step_out = os.path.join(out, short(model[0]))
            os.makedirs(step_out, exist_ok=True)
        left = BUDGET - (time.time() - T0)
        if left < 600:
            print("time budget used up; stopping before", mode, split, flush=True)
            break
        if mode == "sample" and os.path.exists(os.path.join(out, "pca.npz")):
            print("pca.npz already there, skipping the sample step", flush=True)
            continue
        if mode in ("gen", "feat", "pca", "prompt", "verbal"):
            specs = []
            for sp in split:
                path, _, k = sp.partition(":")
                specs.append(f"splits/{path}.jsonl" + (f":{k}" if k else ""))
            step = {"prompt": ["escalate.prompt_states"], "verbal": ["escalate.verbal"]}.get(mode, ["escalate.fasttrace", mode])
            cmd = [sys.executable, "-m", *step, *specs, "--out-dir", step_out]
        elif mode == "live":
            cmd = [sys.executable, "-m", "escalate.livecheck", "live", "--n", str(n),
                   "--out", os.path.join(out, "livecheck.json")]
        elif mode == "large":
            dest = os.path.join(out, split.replace("/", "_") + ".large.jsonl")
            cmd = [sys.executable, "-m", "escalate.large", f"splits/{split}.jsonl", dest, "--workers", "48"]
        else:
            cmd = [sys.executable, "-m", "escalate.trace", mode, f"splits/{split}.jsonl", "--out-dir", out]
            if n:
                cmd += ["--n", str(n)]
            if SMOKE:
                cmd += ["--smoke", "--n", "8"] if not n else ["--smoke", "--max-states", "2000"]
            else:
                cmd += ["--batch-size", os.environ.get("BATCH", "8")]
        print(f"[{(time.time() - T0) / 3600:.2f} h] {' '.join(cmd[2:])}", flush=True)
        try:
            subprocess.run(cmd, cwd=code, check=True, timeout=left - 300, env=env)
        except subprocess.TimeoutExpired:
            print("stopped at the time budget; finished batches are saved", flush=True)
            break
    if large:
        server.terminate()
    print(f"done in {(time.time() - T0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
