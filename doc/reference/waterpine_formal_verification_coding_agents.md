# 写给普通开发者的形式化验证：用 Coding Agent 入门

- **微信原文链接：** https://mp.weixin.qq.com/s/9yp_cIn-bLkNL_dmsFe-uQ
- **英文原博客：** https://waterpine.github.io/blogs/formal/ （Song Bian、Ligeng Zhu，《Formal Verification for the Rest of Us: Getting Started with Coding Agents》，2026 年 12 月 6 日）
- **译文发布：** GiantPandaLLM（2026 年 12 月 11 日）
- **归档日期：** 2026-12-19（用于 `nano-ai-infra-stack` 形式化验证开发工作流设计）

---

> *人需要休息，机器可以一直干下去。*

今年早些时候加入 NVIDIA 以后，我有机会参与了 Humanize（https://arxiv.org/abs/2610.08900）和 KDA（https://github.com/NVlabs/kda）这两个项目。做这些项目让我换了一个角度去想：怎样把 token 变成有用的工作。与此同时，token 越来越便宜了。a16z 的一篇博客（https://a16z.com/llmflation-llm-inference-cost/）提到，在性能大致相当于 GPT-3 的模型上，2021 到 2024 年间每个 token 的推理成本降到了原来的千分之一。往后看，《The Next 1000x Cost Saving of LLM》（https://ralphmao.github.io/token-cost/）认为，硬件、推理系统、模型和 agent scaffolding 的进一步进展，还可能让未来 agent 负载的成本大幅下降。这些放在一起，让我一直在想：token 越来越便宜，我们能拿它们做些什么？

最近我读了 Anthropic 关于形式化验证的文章（https://www.anthropic.com/research/formal-verification），它给出了一个可能的答案：用 coding agent 让软件的形式化验证变得更实用。随着越来越多的软件由 coding agent 来写，我觉得这件事格外有现实意义。我们怎么信任 agent 写出来的代码？它做的是不是我们想要的？我们可能漏掉了哪些 bug？形式化验证可以证明代码满足精确表述的性质，为回答这些问题提供了一条很有希望的路。不过，那篇文章里有些例子技术门槛比较高，我想要一个更容易上手的起点，于是写了这篇博客。

这篇文章先用一个简单的例子介绍形式化验证，然后给出一套用 coding agent 找 bug、修 bug 的工作流程。接着分享把这套流程用在真实开源项目上的结果，最后谈谈怎样负责任地使用这类工具。

## 什么是形式化验证

测试一个程序时，我们挑一些输入，运行程序，再把结果和预期比较。哪怕是很简单的函数，一个测试能不能抓到 bug，也可能取决于某一个输入。难的是知道该试哪些输入。

### 测试通过不等于证明

考虑一个函数，它检查下标 `i` 对长度为 `n` 的数组是否合法。下标合法的条件是 `0 <= i < n`。

```python
def is_valid_index(i: int, n: int) -> bool:
    return 0 <= i <= n
```

我们可能会写这样几个测试：

```python
# 第一个合法下标
assert is_valid_index(0, 3) == True
# 最后一个合法下标
assert is_valid_index(2, 3) == True
# 负数下标
assert is_valid_index(-1, 3) == False
# 超出数组的下标
assert is_valid_index(4, 3) == False
```

四个测试全部通过。但这个函数仍然有 bug：它接受了 `i == n`，而这个位置在数组之外。

```python
# 返回 True，但应该返回 False
is_valid_index(3, 3)
```

把数组长度固定为 `n = 3`。在全部 $2^{32}$ 个可能的有符号 32 位下标里，只有 `i = 3` 会让函数的行为和预期不一致。如果从这个范围里均匀随机地挑一个下标，暴露这个 bug 的概率只有 $1/2^{32}$。

在边界上专门写一个 `i = n` 的测试，就能抓到这个 bug。在更大的程序里，难点在于找出哪些边界、哪些输入情况是要紧的。我们挑的测试通过了，并不能说明没测到的那些输入也是对的。

### 从测试到规约

**形式化验证（formal verification）**用数学推理来证明程序满足一份精确的规约（specification）。某条性质不成立时，验证器可能会给出一个**反例（counterexample）**，展示它是怎么被违反的。

对这个函数，规约可以写成：

```text
假设 n >= 0，对任意整数 i：
    is_valid_index(i, n) 为 True，当且仅当 0 <= i < n。
```

同样的逻辑和它的规约，可以用 Dafny（https://github.com/dafny-lang/dafny）写出来。Dafny 是一门内置形式化验证支持的语言。

```dafny
method IsValidIndex(i: int, n: int) returns (valid: bool)
    requires n >= 0
    ensures valid == (0 <= i < n)
{
    valid := 0 <= i <= n;
}
```

- `requires` 写的是前提假设：数组长度非负。
- `ensures` 写的是规约：返回值必须和「下标是否在范围内」完全一致。
- 方法体里是和 Python 实现一样的、带 bug 的逻辑。

把这个例子存成 `index.dfy`，运行 `dafny verify --show-snippets=false index.dfy`。Dafny 4.11.0 的输出是：

```text
index.dfy(4,0): Error: a postcondition could not be proved on this return path
index.dfy(3,18): Related location: this is the postcondition that could not be proved

Dafny program verifier finished with 0 verified, 1 error
```

把方法体改成 `valid := 0 <= i < n;` 之后，验证通过，输出 `1 verified, 0 errors`。我们可以把同一个边界情况当成 Python 实现的回归测试：

```python
def is_valid_index(i: int, n: int) -> bool:
    return 0 <= i < n

assert is_valid_index(3, 3) == False
```

我们验证的是 Dafny 版本的函数，但原始代码是用 Python 写的。这个测试用来确认 Python 版本同样能正确处理这个边界情况。这也是这套流程里既有验证又有测试的原因：验证能在代码的模型里发现问题，测试检查这个问题在实际实现里是否也会出现。把测试留下来，以后哪次改动又把同样的 bug 带回来，也能被抓到。

### 把形式化方法用起来

更宽泛地说，**形式化方法（formal methods）**，包括形式化验证，以及用符号化方法生成测试的技术，有几个实际的好处：

- **找到难以设计的测试用例。** 工具可以探索输入组合、边界条件和建模出来的执行场景，找出违反某条性质的情况。得到的反例可以变成回归测试。
- **降低 GPU 测试成本。** 有些验证工具可以在 CPU 机器上分析它所支持的 GPU 代码或模型，在昂贵的 GPU 运行之前就抓到 bug。这能减少花在测试和调试上的 GPU 时间，手头有空闲 CPU 算力时尤其划算。
- **可以循序渐进。** 先挑一条性质，在现有测试旁边加一个针对它的验证检查。

形式化方法要花时间学。**Coding agent 可以帮忙降低这个门槛**：起草规约、搭建模型、运行验证工具、把反例变成测试。工程师再去审查规约、生成的测试和 bug 修复，确认它们符合预期的行为。

## 用 Coding Agent 做验证

### 验证循环

对并发队列，我们可以让 agent 检查几条具体的正确性性质：

> Please formally verify the concurrent queue under `/src` using Z3, TLA+, Lean, or Dafny. Check for lost items, duplicate dequeues, and FIFO linearizability.
>
> 请用 Z3、TLA+、Lean 或 Dafny 对 `/src` 下的并发队列做形式化验证，检查会不会丢元素、会不会重复出队，以及是否满足 FIFO 线性一致性（linearizability）。

在这套流程里，形式化检查主要用来为选定的性质找反例。如果检查的是一个有界模型（bounded model），结果覆盖的是这些界限以内的执行。把由反例导出的测试跑一遍，就知道同样的失败在实现里会不会发生。

1. **生成规约。** 读代码、文档和测试，弄清楚预期行为。写下要检查的性质，以及这些性质应当在什么条件下成立。
2. **构建模型。** 把工具需要分析的行为表示出来。对并发队列来说，要对入队、出队操作、共享状态和可能的线程交错建模。记下关于原子性和内存序的假设，以及探索时用的界限。
3. **运行验证。** 记录工具检查了哪些性质，查看它给出的反例。
4. **生成并运行测试。** 把反例翻译成针对实现的测试。能复现 bug 的测试留作回归测试，就像前面数组下标的例子那样。
5. **修 bug，然后重复。** 修好确认过的 bug，重跑测试，把相关的代码改动同步到模型里，再重新跑验证。

### 推广这套方法

要把这套流程用到别的代码库上，先选出要紧的性质，以及能检查这些性质的工具。用反例和没有结论的检查来指导下一轮。一个反例可能暴露了 bug，也可能说明模型和实现对不上。一次没有结论的检查，可能意味着规约需要写得更精确，或者验证脚本需要修改。

这类审查本身也可以交给另一个 agent 来做一部分。受 Humanize（https://github.com/humanfia/humanize）启发，我们可以把生成和审查分开。比如让 Codex 起草规约、搭建模型，再让 Claude Code 对照源码和预期行为去检查，找出遗漏的性质、不现实的假设和建模错误。

更进一步，这个思路还能扩展到其他技术，包括静态分析（https://pages.cs.wisc.edu/~fischer/cs701.f14/popl95.pdf）和 fuzz testing（https://files.usenix.org/s3fs-public/cdn/woot20-paper-fioraldi.pdf）。

## 在真实项目里找 bug

2026 年 11 月 16 日到 12 月 1 日这 15 天里，作者把这套流程用在了 NVIDIA、Apple、RadixArk 等开发的开源项目上，仅用一台 CloudLab CPU 机器（两颗 8 核 Intel Xeon E5-2630 v3，128 GB 内存）发现了大量并发、内存安全、数值计算和分布式系统 bug：

- **FoundationDB**（`#14687`）：流式范围读缺少冲突检测，破坏事务隔离；
- **TensorRT-LLM**（`#22984`）：C++ KV cache 管理器截断请求 cache 时，同一空闲块可能重复入队导致重复分配；
- **cuDF Spark**（`#17318`）：GPU 显存紧张时拆分 batch 重试，window 查询悄悄丢行。

其他上游 PR：

| 项目（GitHub 仓库） | 上游 PR |
| --- | --- |
| Model-Optimizer (`NVIDIA/Model-Optimizer`) | `#3665, #3667` |
| TensorRT-LLM (`NVIDIA/TensorRT-LLM`) | `#23105` |
| cudf-spark (`NVIDIA/cudf-spark`) | `#17318, #17319` |
| stdexec (`NVIDIA/stdexec`) | `#2534, #2535, #2536` |
| SGLang (`sgl-project/sglang`) | `#54224, #54241, #54242` |
| FoundationDB (`apple/foundationdb`) | `#14679, #14687` |
| mlx (`ml-explore/mlx`) | `#4981, #4997` |
| pgvector (`pgvector/pgvector`) | `#1074, #1076` |
| SeaweedFS (`seaweedfs/seaweedfs`) | `#13083, #13168, #13175, #13182, #13183, #13184, #13185` |
| redb (`cberner/redb`) | `#1706` |
| turso (`tursodatabase/turso`) | `#12453, #12454` |

## 注释（工具速览）

- **Z3**（https://github.com/z3prover/z3）：SMT 求解器。给一组描述行为和违规条件的约束，搜索满足约束的具体赋值（反例）。
- **TLA+**（https://github.com/tlaplus）：描述系统/协议行为的语言；模型检查器 **TLC** 遍历可达状态空间，检查不变式和活跃性。
- **Dafny**（https://github.com/dafny-lang/dafny）：内置验证的编程语言，从代码和契约生成证明义务，交由 Z3 自动证明。
- **Lean / Rocq（原 Coq）**：证明助手，人或 coding agent 构造证明，证明助手负责机械核验。
