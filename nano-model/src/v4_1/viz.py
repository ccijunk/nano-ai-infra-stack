"""DeepSeek-V4.1-Flash 三引擎实现可视化管线（issue #29 的全部代码）。

产出：对 vLLM / SGLang / DeepInfer 三个参照仓的 V4.1 实现做**静态类图**
（pyreverse ⇄ astroid，纯 AST 解析，不 import 任何引擎、不需要 torch、不下载权重），
再由 graphviz 渲染成 SVG。

用法（依赖只有 pylint + graphviz，容器内跑，C5 LV1）：

    docker run --rm \
      -v <harness>/repos:/repos:ro \
      -v <stack>/nano-model:/pkg \
      python:3.12-slim bash -c \
      'apt-get update -qq && apt-get install -y -qq graphviz && pip install -q pylint && \
       PYTHONPATH=/pkg/src python -m v4_1.viz --repos /repos --out /pkg/src/v4_1/figures'

    # 只画某一个引擎
    ... python -m v4_1.viz --engine sglang ...

产物命名：`classes_{vllm_v41,sglang_v4,deepinfer_v41}.svg`，节点数见 `--print-counts`。
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# 每个引擎的 V4.1 实现文件（相对 repos 根）。来源与行号见
# doc/topics/issue29_v41_flash_arch.md §3。
def _vllm_files(repos: Path) -> list[Path]:
    d = repos / "vllm/vllm/models/deepseek_v41"
    return [
        d / "nvidia/model.py",
        d / "nvidia/vl_model.py",
        d / "nvidia/dspark.py",
        d / "nvidia/engram.py",
        d / "attention.py",
        d / "compressor.py",
        d / "sparse_mla.py",
        d / "common/engram.py",
    ]


def _sglang_files(repos: Path) -> list[Path]:
    d = repos / "sglang/python/sglang/srt/models"
    return [
        d / "deepseek_v4.py",
        d / "deepseek_v4_nextn.py",
        d / "deepseek_v4_dspark.py",
    ]


def _deepinfer_files(repos: Path) -> list[Path]:
    d = repos / "DeepInfer/deepinfer/model_executor/models"
    return [d / "deepseek.py", *sorted((d / "v4_modules").glob("*.py"))]


ENGINES: dict[str, tuple[str, Callable[[Path], list[Path]]]] = {
    "vllm": ("vllm_v41", _vllm_files),
    "sglang": ("sglang_v4", _sglang_files),
    "deepinfer": ("deepinfer_v41", _deepinfer_files),
}

# pyreverse 会把 TypedDict 里的 dynamic_dims={'np'} 原样写进 record label，
# dot 解析失败（bad label format）。渲染前统一把内层花括号换成圆括号。
_BAD_LABEL = re.compile(r"\{'([A-Za-z_]+)'\}")


@dataclass
class Result:
    engine: str
    project: str
    dot: Path | None = None
    svg: Path | None = None
    nodes: int = 0
    errors: list[str] = field(default_factory=list)


def _which(tool: str) -> None:
    if shutil.which(tool) is None:
        raise SystemExit(f"缺少依赖 `{tool}`：pyreverse 属于 pylint，graphviz 提供 dot")


def run_pyreverse(project: str, files: list[str], out: Path) -> Path:
    _which("pyreverse")
    cmd = ["pyreverse", "-o", "dot", "-p", project, "-d", str(out), *files]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    dot = out / f"classes_{project}.dot"
    if not dot.exists():
        raise SystemExit(f"pyreverse 失败：\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    return dot


def sanitize(dot: Path) -> None:
    text = dot.read_text()
    dot.write_text(_BAD_LABEL.sub(lambda m: f"('{m.group(1)}')", text))


def count_nodes(dot: Path) -> int:
    return sum(
        1
        for line in dot.read_text().splitlines()
        if 'color="black"' in line and "label=" in line
    )


def render(dot: Path) -> Path:
    _which("dot")
    svg = dot.with_suffix(".svg")
    proc = subprocess.run(["dot", "-Tsvg", str(dot), "-o", str(svg)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"graphviz 渲染失败：{proc.stderr[-1000:]}")
    return svg


def visualize(repos: Path, out: Path, engine: str | None) -> list[Result]:
    out.mkdir(parents=True, exist_ok=True)
    names = [engine] if engine else list(ENGINES)
    results: list[Result] = []
    for name in names:
        project, file_fn = ENGINES[name]
        files = [str(p) for p in file_fn(repos)]
        missing = [f for f in files if not Path(f).exists()]
        if missing:
            results.append(Result(name, project, errors=[f"缺文件：{m}" for m in missing]))
            continue
        dot = run_pyreverse(project, files, out)
        sanitize(dot)
        svg = render(dot)
        results.append(Result(name, project, dot, svg, count_nodes(dot)))
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V4.1 三引擎实现类图")
    ap.add_argument("--repos", type=Path, default=Path("repos"), help="harness repos 根目录")
    ap.add_argument("--out", type=Path, default=Path("figures"), help="产物目录")
    ap.add_argument("--engine", choices=list(ENGINES), default=None, help="只画一个引擎")
    ap.add_argument("--print-counts", action="store_true", help="打印节点数")
    args = ap.parse_args(argv)

    results = visualize(args.repos, args.out, args.engine)
    status = 0
    for r in results:
        if r.errors:
            status = 1
            print(f"[{r.engine}] FAILED: {'; '.join(r.errors)}")
        elif args.print_counts:
            print(f"[{r.engine}] nodes={r.nodes} dot={r.dot} svg={r.svg}")
    return status


if __name__ == "__main__":
    sys.exit(main())
