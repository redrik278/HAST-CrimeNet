FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive     PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends     python3.11 python3.11-venv python3-pip git build-essential     && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY requirements.txt pyproject.toml README.md ./
RUN python3.11 -m pip install --upgrade pip &&     python3.11 -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124 &&     python3.11 -m pip install -r requirements.txt

COPY src ./src
RUN python3.11 -m pip install -e . --no-deps

ENTRYPOINT ["hast-crimenet"]
CMD ["--help"]
