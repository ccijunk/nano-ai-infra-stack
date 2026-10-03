# T0b 自检镜像（L2）：FROM 共享 base（C4），消除旧版 cu126/py3.10 与共享 base 的漂移。
# 构建上下文 = stack 根（与其余镜像一致）：
#   docker build -f deploy/cluster/verify-image/Dockerfile -t nano-stack/verify:gpu .
#   minikube -p nano-stack image load nano-stack/verify:gpu
FROM nano-stack/base:torch-cu13-py312

COPY deploy/cluster/verify-image/verify.py /verify.py
ENTRYPOINT ["python3", "/verify.py"]
