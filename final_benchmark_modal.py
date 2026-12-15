import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import modal

from modal_runner import MODEL_DIR, paged_base_image, volume

ENGINES = "ours,vllm,sglang"

app = modal.App("inference-final-comparison")

image = (
    paged_base_image.apt_install("libnuma1", "libibverbs1")
    .pip_install("uv")
    .run_commands(
        "uv venv /opt/vllm && uv pip install --no-cache --python /opt/vllm/bin/python "
        "--torch-backend=cu130 vllm==0.34.0",
    )
    .run_commands(
        "uv venv /opt/sglang && uv pip install --no-cache --python /opt/sglang/bin/python "
        "--prerelease=allow --torch-backend=cu130 sglang==0.5.23",
    )
    .add_local_python_source(
        "final_benchmark", "modal_runner", "model", "overlap_batch", "continuous_batch", "static_batch", "generation"
    )
)


@app.function(image=image, gpu="L4", volumes={"/models": volume}, timeout=5400, cpu=8, memory=32768)
def compare(quick=False, engines=ENGINES):
    import final_benchmark

    interpreters = {
        "ours": sys.executable,
        "vllm": "/opt/vllm/bin/python", "sglang": "/opt/sglang/bin/python",
    }
    names = engines.split(",")
    if any(name not in interpreters for name in names):
        raise ValueError(f"Unknown engine selection: {engines}")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    print(f"Benchmark GPU: {gpu}", flush=True)
    report = {"gpu": gpu, "quick": quick, "results": {}, "failures": {}}
    script = final_benchmark.__file__
    with TemporaryDirectory() as directory:
        for preflight in ((True,) if quick else (True, False)):
            phase = "smoke" if preflight else "measured"
            trace = Path(directory) / f"{phase}-trace.json"
            subprocess.run(
                [sys.executable, script, "trace", str(trace)] + (["--quick"] if preflight else []),
                check=True,
            )
            results = {}
            for name in names:
                results[name] = {}
                for shared in (False, True):
                    case = f"{phase}/{name}/{'shared' if shared else 'unique'}"
                    print(f"Starting {case} on {gpu}", flush=True)
                    output = Path(directory) / f"{phase}-{name}-{shared}.json"
                    process = subprocess.run(
                        [
                            interpreters[name], script, name, str(output),
                            "--trace", str(trace), "--weights", MODEL_DIR,
                        ] + (["--shared"] if shared else []),
                        timeout=650, check=False,
                    )
                    if process.returncode:
                        report["failures"][case] = process.returncode
                    else:
                        results[name].update(json.loads(output.read_text()))
            if not preflight or quick:
                report["trace_sha256"] = hashlib.sha256(trace.read_bytes()).hexdigest()
                report["results"] = results
            if report["failures"]:
                break
    return report


@app.local_entrypoint()
def main(quick: bool = False, engines: str = ENGINES, output: str = ""):
    report = compare.remote(quick, engines)
    serialized = json.dumps(report, indent=2)
    if output:
        Path(output).write_text(serialized + "\n")
    print(serialized)
    if report["failures"]:
        raise SystemExit(1)
