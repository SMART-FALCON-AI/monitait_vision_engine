# QLoRA training image for the MVE assistant model.
# Base already has Python 3.11 + torch 2.5.1 (CUDA 12.4) working on the RTX 2070.
# Everything this project creates lives in Docker objects named mve-qlora*,
# so `docker rmi mve-qlora:1 && docker volume rm mve-qlora-hf mve-qlora-out` removes it all.
FROM anomaly-patchcore:1

RUN pip install --no-cache-dir \
        transformers==4.46.3 \
        peft==0.13.2 \
        trl==0.12.2 \
        bitsandbytes==0.45.0 \
        accelerate==1.1.1 \
        datasets==3.1.0 \
        sqlglot==25.32.1 \
        sentencepiece protobuf

ENV HF_HOME=/hf \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false
WORKDIR /work

# Part 2: LangGraph agent + OpenAI-compatible client (separate layer so the training layer stays cached)
RUN pip install --no-cache-dir \
        "langgraph>=0.2.70,<0.3" \
        "langchain-openai>=0.3,<0.4" \
        "langchain-core>=0.3,<0.4" \
        "openai>=1.60"
