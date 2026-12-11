# llm_finetune: offline MVE assistant (QLoRA + LangGraph)

An experiment in teaching a small open model (Qwen2.5-1.5B-Instruct) to work as MVE's AI assistant offline, plus a LangGraph version of the assistant's tool loop. Results and analysis: [report/REPORT.md](report/REPORT.md) (PDF: `report/REPORT.pdf`).

**The training data is synthetic.** It is generated from templates using MVE's real system prompt, tool definitions and database schema, with simulated tool results. No customer data was used.

This folder is separate from MVE. Nothing here changes `vision_engine/`; production still uses the tool loop in `vision_engine/routers/ai.py`.

## Files

| File | Purpose |
|---|---|
| `mve_prompt.py` | Reads the real system prompt and tool list out of `vision_engine/routers/ai.py` (no MVE imports). |
| `gen_data.py` | Writes `data/train.jsonl` (1,600), `val.jsonl` (80), `test.jsonl` (150). Fixed seeds; test phrasings are held out. |
| `eval.py` | Scores a model (optionally with a LoRA adapter): first tool, SQL safety/validity/schema, numbers copied, Persian replies. |
| `eval_questions.jsonl` | 40 hand-written test questions. |
| `train.py` | QLoRA training (nf4, rank 16, all linear layers, loss on assistant turns only, fp16 for Turing GPUs). |
| `merge.py` | Folds the adapter into the base weights (fp16). |
| `Modelfile` | Ollama recipe for the exported GGUF. |
| `langgraph_agent.py` | LangGraph agent: memory per operator (`thread_id`), approval pause before `propose_config_change`, max 5 model calls. |
| `hand_loop.py` | Copy of the production tool loop, used as the comparison baseline. |
| `agent_eval.py` | Hand loop vs LangGraph, for each Ollama model, on the test set with recorded tool results. |
| `rerun_failed.py` | Re-asks questions that failed for infrastructure reasons (server down), once. |
| `test_langgraph_agent.py` | Offline tests for the agent with a scripted fake model. |
| `make_report_assets.py` | Builds the report charts and `report/results_summary.json` from the result files. |
| `Dockerfile` | Training/eval image (`FROM anomaly-patchcore:1`, torch 2.5.1 + CUDA 12.4). |

## Run it

Everything runs in Docker objects named `mve-qlora*`. From the repo root (Git Bash on Windows needs `MSYS_NO_PATHCONV=1` in front of `docker run`):

```bash
# image + volumes
docker build -t mve-qlora:1 llm_finetune
docker volume create mve-qlora-hf; docker volume create mve-qlora-out
RUN="docker run --rm --gpus all -v mve-qlora-hf:/hf -v mve-qlora-out:/out -v $PWD:/repo -w /repo/llm_finetune mve-qlora:1"

$RUN python gen_data.py                                   # data
$RUN python test_langgraph_agent.py                       # agent unit tests (no GPU needed)
$RUN python eval.py --out /out/eval_base.json             # baseline, ~17 min
$RUN python train.py --epochs 1 --out /out/adapter        # ~1 h 48 min on an RTX 2070 8 GB
$RUN python eval.py --adapter /out/adapter --out /out/eval_ft.json
$RUN python merge.py --adapter /out/adapter --out /out/merged
```

Export to Ollama. The GGUF converter comes from the llama.cpp project and is downloaded into the outputs volume:

```bash
$RUN sh -c "cd /out && mkdir -p llama.cpp && python -c \"import urllib.request;urllib.request.urlretrieve('https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/heads/master','/out/llama.tgz')\" && tar xzf llama.tgz -C llama.cpp --strip-components=1 && pip install -q ./llama.cpp/gguf-py && python llama.cpp/convert_hf_to_gguf.py /out/merged --outtype q8_0 --outfile /out/mve-assistant-q8_0.gguf"

docker network create mve-qlora-net
docker run -d --name mve-qlora-ollama --gpus all --network mve-qlora-net -v mve-qlora-ollama:/root/.ollama -v mve-qlora-out:/out -v $PWD:/repo:ro ollama/ollama:latest
docker exec mve-qlora-ollama ollama create mve-assistant -f /repo/llm_finetune/Modelfile
```

(For the base model, convert the original Qwen weights the same way and import them as `mve-base`.)

Compare the loops:

```bash
docker run --rm --network mve-qlora-net -v mve-qlora-out:/out -v $PWD:/repo -w /repo/llm_finetune mve-qlora:1 \
  python agent_eval.py --base http://mve-qlora-ollama:11434/v1 --models mve-base mve-assistant --out /out/agents.json
```

### Notes from doing this

- The pinned `trl` has no "train on assistant turns only" option, so `train.py` masks the labels itself. The wrong first query in the SQL-retry examples is masked too, so the model learns the recovery, not the mistake.
- `device_map="cuda"` crashes Accelerate during training; use `{"": 0}`.
- Ollama 0.40 cannot import Qwen2 safetensors (MLX engine only) and cannot quantize a GGUF while importing it. Hence the llama.cpp converter, writing Q8_0 directly.
- LangGraph 0.2 does not return the interrupt from `invoke()`; the agent reads it from the checkpoint (`get_state().tasks`).

## Remove everything

```bash
docker rm -f mve-qlora-ollama
docker rmi mve-qlora:1
docker volume rm mve-qlora-hf mve-qlora-out mve-qlora-ollama
docker network rm mve-qlora-net
```
