# t6 · 压测镜像（PLAN：demos/ = 压测工具源码 + Dockerfile → 压测镜像，Job 引用）。
# 构建上下文 = stack 根：
#   docker build -f demos/Dockerfile -t nano-stack/loadgen:t6 .
# loadgen stdlib-only（doc/topics/t6_e2e_demo.md §3）→ slim 基座零附加依赖。
FROM nano-stack/base:py312-slim

COPY demos/loadgen.py /app/loadgen.py
# R6 自检：--help 可跑即入口完好
RUN python3 /app/loadgen.py --help >/dev/null && echo "loadgen ok"
ENTRYPOINT ["python3", "/app/loadgen.py"]
