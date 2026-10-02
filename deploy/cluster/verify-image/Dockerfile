# T0b verify image: torch GPU/CPU verification for the nano-stack cluster.
# Build:  docker build -t nano-stack/verify:gpu .
# Load:   minikube -p nano-stack image load nano-stack/verify:gpu
FROM nvcr.io/nvidia/cuda:12.4.1-base-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu126

COPY verify.py /verify.py
ENTRYPOINT ["python3", "/verify.py"]
