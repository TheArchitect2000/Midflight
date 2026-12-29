"""Kaggle runner for the ICML trace runs.

Runs a list of steps (PCA sample, then trace splits) inside one Kaggle session and stops
launching work before the session limit, so everything finished so far is kept in
/kaggle/working. trace() saves each batch, so the next job picks up where this one stopped
once the previous output is attached (see RUN_ON_KAGGLE_COLAB.md).

Usage: python run_job.py <job>  (job names are in JOBS below)
"""
import os, shutil, subprocess, sys, time

T0 = time.time()
BUDGET = float(os.environ.get("BUDGET_HOURS", "8.25")) * 3600   # Kaggle GPU sessions stop at 9 h
SMOKE = os.environ.get("SMOKE") == "1"

JOBS = {
    # PCA on hidden states from 400 training questions, then the dev split, then the test split
    "job1": [("sample", "math/train", 400), ("trace", "math/dev", None), ("trace", "math/test", None)],
    "job2": [("trace", "math/cal", None)],
    "job3": [("trace", "math/train", None)],
}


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

    if os.path.isdir("/kaggle/working"):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.56", "datasets>=3.0"], check=True)

    for mode, split, n in JOBS[job]:
        left = BUDGET - (time.time() - T0)
        if left < 600:
            print("time budget used up; stopping before", mode, split, flush=True)
            break
        if mode == "sample" and os.path.exists(os.path.join(out, "pca.npz")):
            print("pca.npz already there, skipping the sample step", flush=True)
            continue
        cmd = [sys.executable, "-m", "escalate.trace", mode, f"splits/{split}.jsonl", "--out-dir", out]
        if n:
            cmd += ["--n", str(n)]
        if SMOKE:
            cmd += ["--smoke", "--n", "8"] if not n else ["--smoke", "--max-states", "2000"]
        else:
            cmd += ["--batch-size", os.environ.get("BATCH", "8")]
        print(f"[{(time.time() - T0) / 3600:.2f} h] {' '.join(cmd[2:])}", flush=True)
        try:
            subprocess.run(cmd, cwd=code, check=True, timeout=left - 300)
        except subprocess.TimeoutExpired:
            print("stopped at the time budget; finished batches are saved", flush=True)
            break
    print(f"done in {(time.time() - T0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
