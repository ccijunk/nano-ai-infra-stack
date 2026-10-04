# T5 L2 gateway image (C4 §3: nano-stack/gateway:t5).
# Base landed 2026-10-04 (root/018). Build context = stack root (C4 R4):
#   docker build -f nano-aibrix/Dockerfile -t nano-stack/gateway:t5 .
FROM nano-stack/base:py312-slim

# pip 源沿用 C4 §2.1 容器内实测结论（TUNA）。hatchling：pyproject 构建后端，
# slim base 未含（C4 表格附加内容 = —），由本 L2 自装 + --no-build-isolation；
# pytest：LV1-b 要在容器内跑全量测试（C5 R3 挂载树形态）。
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
COPY nano-aibrix /w/nano-aibrix
RUN pip install --no-cache-dir --break-system-packages \
      --index-url ${PIP_INDEX} --retries 10 --timeout 180 \
      fastapi uvicorn httpx prometheus-client hatchling pytest \
 && pip install --no-cache-dir --break-system-packages --no-build-isolation --no-deps /w/nano-aibrix

# C4 R6 image self-check
CMD ["python3", "-c", "import nano_aibrix, nano_aibrix.router, nano_aibrix.autoscaler, nano_aibrix.metrics, nano_aibrix.mock_engine, nano_aibrix.gateway; print('nano-aibrix gateway image ok')"]
