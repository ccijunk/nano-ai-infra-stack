# T5c · nano-kvcache L2 镜像（C4：L2 FROM slim，只加自身依赖）。
# 构建上下文 = stack 根：
#   docker build -f nano-kvcache/Dockerfile -t nano-stack/kvcache:t5c .
# 消费形态：库（被引擎镜像 pip install / 挂载），镜像本体用于 LV1-a 测试与 T6 交付。
# LV1-a：docker run --rm -v .../nano-kvcache:/app -w /app nano-stack/kvcache:t5c pytest -q
FROM nano-stack/base:py312-slim

# numpy（核心唯一依赖；TUNA 源沿 Dockerfile.base §2.1 实测结论）
# pin = 镜像 pip freeze 现状（issue #7 pin 纪律：防漂移，非升级）
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
      numpy==2.5.3 pytest==9.1.1

COPY nano-kvcache/pyproject.toml /tmp/build/pyproject.toml
COPY nano-kvcache/src /tmp/build/src
RUN pip install --no-cache-dir /tmp/build && rm -rf /tmp/build

# R6 自检：库可导入 + C6 头编解码 smoke
RUN python3 -c "import nano_kvcache; import numpy as np; \
    from nano_kvcache.format import encode, decode; \
    a=np.ones((2,2),dtype=np.float16); assert decode(encode(a)).tobytes()==a.tobytes(); \
    print('nano-kvcache ok', nano_kvcache.__version__)"
