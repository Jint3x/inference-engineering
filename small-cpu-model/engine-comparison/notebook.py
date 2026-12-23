"""Compare CPU engines on one Kaggle CPU machine. build_notebook.py adds the two bench scripts."""
import os
print(os.environ.get("KAGGLE_CONTAINER_NAME", "no container name"), flush=True)
import json, re, statistics, subprocess, threading, time, traceback, urllib.request
from pathlib import Path

FILES = {}  # filled in by build_notebook.py
OUT, WORK = Path("/kaggle/working"), Path("/tmp/work")
MODELS, BIN = WORK / "models", OUT / "bin"
HF = "https://huggingface.co"
IK_COMMIT = "025ea70"
AVX2 = "-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON"
START, results = time.time(), []


def say(*parts):
    print(f"[{time.time() - START:6.0f}s]", *parts, flush=True)


def sh(command, timeout=600):
    try:
        done = subprocess.run(command, shell=True, text=True, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return done.returncode, done.stdout
    except subprocess.TimeoutExpired as error:
        return 124, (error.stdout or b"").decode(errors="replace")


def must(command, timeout=600):
    code, text = sh(command, timeout)
    if code:
        raise RuntimeError(f"exit {code}: {command}\n{text[-1500:]}")
    return text


def section(function, *args):
    say("==", function.__name__, *args)
    try:
        function(*args)
    except Exception:
        say("FAILED", traceback.format_exc()[-2500:])


def record(engine, model, settings, test, values):
    row = {"engine": engine, "model": model, "settings": settings, "test": test,
           "median": round(statistics.median(values), 2), "values": [round(v, 2) for v in values]}
    results.append(row)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    say(json.dumps(row))


def fetch(repo, name, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    must(f"curl -sSfL --retry 3 -o {target} {HF}/{repo}/resolve/main/{name}", 1500)


def fetch_folder(repo, target):
    with urllib.request.urlopen(f"{HF}/api/models/{repo}/tree/main", timeout=60) as reply:
        for item in json.load(reply):
            if item["type"] == "file":
                fetch(repo, item["path"], target / item["path"])


def downloads():
    jobs = [
        lambda: fetch("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-QAD-Q4_0.gguf", MODELS / "lfm3-q4_0.gguf"),
        lambda: fetch("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-Q4_K_M.gguf", MODELS / "lfm3-q4_k_m.gguf"),
        lambda: fetch("Nanbeige/Nanbeige4.3-3B-GGUF", "Nanbeige4.3-3B-Q4_K_M.gguf", MODELS / "nanbeige-q4_k_m.gguf"),
        lambda: fetch("Nanbeige/Nanbeige4.3-3B-GGUF", "Nanbeige4.3-3B-BF16.gguf", MODELS / "nanbeige-bf16.gguf"),
        lambda: fetch_folder("OpenVINO/LFM3-1.7B-int4-ov", MODELS / "lfm3-ov"),
        lambda: fetch("LiquidAI/LFM3-1.7B-ONNX", "onnx/model_q4.onnx", MODELS / "onnx/model_q4.onnx"),
        lambda: fetch("LiquidAI/LFM3-1.7B-ONNX", "onnx/model_q4.onnx_data", MODELS / "onnx/model_q4.onnx_data"),
        lambda: fetch("litert-community/LFM3-1.7B-LiteRT", "LFM3-1.7B_mixed_int4_ekv4096.litertlm", MODELS / "lfm3.litertlm"),
        lambda: must(f"curl -sSfL https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-x64.tar.gz"
                     f" -o {WORK}/l.tgz && mkdir -p {WORK}/main && tar xzf {WORK}/l.tgz -C {WORK}/main"),
        lambda: must(f"python3 -m venv {WORK}/ov || (pip install -q virtualenv && virtualenv -q {WORK}/ov); {WORK}/ov/bin/pip install -q --pre openvino-genai==2027.0.0.0.dev20261222"
                     " --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly", 900),
        lambda: must(f"python3 -m venv {WORK}/rt || (pip install -q virtualenv && virtualenv -q {WORK}/rt); {WORK}/rt/bin/pip install -q onnxruntime==1.32.0 numpy litert-lm==0.21.0", 900),
    ]
    threads = [threading.Thread(target=section, args=(job,)) for job in jobs]
    for t in threads:
        t.start()
    return threads


def build_ik():
    source = WORK / "ik"
    must(f"git clone -q https://github.com/ikawrakow/ik_llama.cpp {source} && git -C {source} checkout -q {IK_COMMIT}")
    must(f"cmake -S {source} -B {source}/build -DCMAKE_BUILD_TYPE=Release {AVX2} -DCMAKE_C_FLAGS=-mtune=znver2 -DCMAKE_CXX_FLAGS=-mtune=znver2"
         " -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF")
    must(f"cmake --build {source}/build -j4 --target llama-bench llama-quantize llama-server", 2700)
    BIN.mkdir(exist_ok=True)
    must(f"cp {source}/build/bin/llama-bench {source}/build/bin/llama-quantize {source}/build/bin/llama-server {BIN}/")


def llama_bench(engine, binary, model, prompts, new, threads=4, extra=""):
    text = must(f"{binary} -m {MODELS}/{model}.gguf -p {prompts} -n {new} -r 3 -t {threads} -o json {extra} 2>/dev/null", 900)
    for run in json.loads(text[text.index("["):]):
        test = f"prefill {run['n_prompt']}" if run["n_prompt"] else f"decode {run['n_gen']}"
        record(engine, model, f"t{threads} {extra}".strip(), test, run["samples_ts"])


def script_bench(engine, model, settings, command, sizes=((512, 256), (4096, 16))):
    for prompt, new in sizes:
        code, text = sh(command.format(prompt=prompt, new=new), 700)
        rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"prefill"')]
        if not rows:
            raise RuntimeError(f"exit {code}: {text[-1500:]}")
        record(engine, model, settings, f"prefill {prompt}", [r["prefill"] for r in rows])
        record(engine, model, settings, f"decode {new} after {prompt}", [r["decode"] for r in rows])


def litert_bench():
    values = {"Prefill": [], "Decode": []}
    for _ in range(3):
        text = must(f"{WORK}/rt/bin/litert-lm benchmark {MODELS}/lfm3.litertlm --backend cpu --cpu-thread-count 4"
                    " --prefill-tokens 512 --decode-tokens 256", 400)
        for name, found in values.items():
            found.append(float(re.search(name + r" speed:\s+([\d.]+)", text)[1]))
    record("LiteRT-LM 0.21.0", "lfm3-mixed-int4", "t4", "prefill 512", values["Prefill"])
    record("LiteRT-LM 0.21.0", "lfm3-mixed-int4", "t4", "decode 256 after 512", values["Decode"])


def ask(engine, binary, model, port, extra=""):
    """Check that the answers make sense, and measure speed on real text. Each server needs its own port."""
    log = open(WORK / "server.log", "w")
    server = subprocess.Popen(f"exec {binary} -m {MODELS}/{model}.gguf -t 4 -c 8192 -np 1 --jinja --port {port} {extra}",
                              shell=True, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(90):
            if sh(f"curl -sf http://127.0.0.1:{port}/health")[0] == 0:
                break
            time.sleep(1)
        weather = {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
        for question, tools in (("A train leaves at 14:35 and arrives at 17:10. How many minutes is the trip?", None),
                                ("What is the weather in Paris right now?", [weather])):
            body = {"messages": [{"role": "user", "content": question}], "temperature": 0, "max_tokens": 700}
            if tools:
                body["tools"] = tools
            request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
            reply = json.load(urllib.request.urlopen(request, timeout=400))
            say(engine, model, json.dumps({"message": reply["choices"][0]["message"], "timings": reply.get("timings")})[-1800:])
    except Exception:
        say(Path(WORK / "server.log").read_text()[-1500:])
        raise
    finally:
        server.terminate()
        server.wait()


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    (OUT / "lscpu.txt").write_text(sh("lscpu; free -g; df -h /tmp /kaggle/working")[1])
    print((OUT / "lscpu.txt").read_text(), flush=True)
    for name, text in FILES.items():
        (WORK / name).write_text(text)
    waiting = downloads()
    section(build_ik)
    for t in waiting:
        t.join()
    main_dir = next((WORK / "main").rglob("llama-bench")).parent
    ik, reference = "ik_llama.cpp 025ea70", "llama.cpp b13368"

    # LFM3 on every engine
    section(llama_bench, reference, main_dir / "llama-bench", "lfm3-q4_0", "512,4096", 256)
    section(llama_bench, ik, BIN / "llama-bench", "lfm3-q4_0", "512,4096", 256, 4, "-rtr 1")
    section(llama_bench, ik, BIN / "llama-bench", "lfm3-q4_0", "512", 128, 4, "-rtr 0")
    for threads in (2, 3):
        section(llama_bench, ik, BIN / "llama-bench", "lfm3-q4_0", "512", 128, threads, "-rtr 1")
    section(llama_bench, ik, BIN / "llama-bench", "lfm3-q4_k_m", "512", 128, 4, "-rtr 1")
    for backend in ("PA", "SDPA"):
        section(script_bench, "OpenVINO 2027.0 nightly", "lfm3-int4-ov", f"t4 {backend}",
                f"{WORK}/ov/bin/python {WORK}/openvino_bench.py {MODELS}/lfm3-ov 4 {{prompt}} {{new}} 3 {backend}")
    section(script_bench, "ONNX Runtime 1.32.0", "lfm3-onnx-q4", "t4",
            f"{WORK}/rt/bin/python {WORK}/onnx_bench.py {MODELS}/onnx/model_q4.onnx 4 {{prompt}} {{new}} 3")
    section(litert_bench)

    # Nanbeige on the two llama.cpp relatives
    section(must, f"{BIN}/llama-quantize {MODELS}/nanbeige-bf16.gguf {MODELS}/nanbeige-q4_0.gguf Q4_0 4", 900)
    for model in ("nanbeige-q4_k_m", "nanbeige-q4_0"):
        section(llama_bench, reference, main_dir / "llama-bench", model, "512", 64)
        section(llama_bench, ik, BIN / "llama-bench", model, "512", 64, 4, "-rtr 1")

    section(ask, reference, main_dir / "llama-server", "lfm3-q4_0", 8101)
    section(ask, ik, BIN / "llama-server", "lfm3-q4_0", 8102, "-rtr")
    section(ask, ik, BIN / "llama-server", "nanbeige-q4_0", 8103, "-rtr")
    say("done")


main()
