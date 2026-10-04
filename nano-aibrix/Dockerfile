# T5 L2 gateway image (C4 §3: nano-stack/gateway:t5).
# BUILD BLOCKED until root lands `nano-stack/base:py312-slim` (C4 §3 "T5 前落盘",
# docker/ is root-line write domain — platform line must not create it).
# Build context = stack root (C4 R4):
#   docker build -f nano-aibrix/Dockerfile -t nano-stack/gateway:t5 .
FROM nano-stack/base:py312-slim

COPY nano-aibrix /w/nano-aibrix
RUN pip install --no-cache-dir --break-system-packages \
      fastapi uvicorn httpx prometheus-client \
 && pip install --no-cache-dir --break-system-packages --no-deps /w/nano-aibrix

# C4 R6 image self-check
CMD ["python3", "-c", "import nano_aibrix, nano_aibrix.router, nano_aibrix.autoscaler, nano_aibrix.metrics, nano_aibrix.mock_engine; print('nano-aibrix gateway image ok')"]
