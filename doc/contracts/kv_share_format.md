# C6 · KV 共享存储格式契约（v1.0，2026-10-07 冻结）

状态：**冻结** ｜ 产出 Topic：T5c（root/017 预授权"T5c DESIGN 时定稿"）｜ 消费方：T3 stretch（引擎侧 offload）、T5b（PD 标记）、T6（demo）

## §1 范围

本契约锁 **L2 共享存储的磁盘格式**：路径命名、文件字节布局、原子性、PD 标记预留。
不锁：hash 算法（由调用方声明并保证一致，nano-vllm 侧 = `BlockManager.compute_hash` xxh64）、L1 形态（进程内私有，无跨进程语义）、传输方式（无网络协议——P/D 之间无直连，root/017 §4）。

## §2 路径命名

```text
<root>/<model_id>/<block_hash:016x>.bin
```

- `<root>`：PVC 挂载点（C5 PVC 共享模式）
- `<model_id>`：C1 模型名，字节集约束 `[a-z0-9-]`（路径安全；其余字符必须先映射）
- `<block_hash:016x>`：64-bit 块哈希的小写 16 位十六进制（xxh64 digest 零填充）

## §3 文件字节布局（自描述头 + payload，全部小端）

```text
偏移  大小      字段
0     4        magic = "NVKV"
4     1        version = 0x01
5     1        dtype：0x00=f32, 0x01=f16, 0x02=bf16
6     1        ndim（1..8）
7     1        reserved（0）
8     4×ndim   dims[ndim]，各 u32 LE
8+4n  ...      payload：ndarray 原始字节（C 序，LE）
```

- **bf16 约定**：payload = bf16 位模式原样存储；numpy 消费方以 `uint16` 容器读取（`np.frombuffer(dtype=np.uint16)`）；torch 消费方 `torch.from_numpy(...).view(torch.bfloat16)` 还原。numpy 无 bf16 是选 uint16 容器的唯一原因，不改变字节布局。
- shape/dtype 在头内自描述——reader 不需要引擎配置即可解出形状；语义正确性（这块是不是你以为的块）由 hash 寻址保证。

## §4 原子性与一致性

- 写入方必须先写 `<hash>.bin.tmp` 再 `os.replace` 到目标名——崩溃不留半截 `.bin`。
- reader 遇 magic/version/ndim/dims 非法或文件截断 → 视为 miss（返回空），不抛异常不重试。
- 并发写同名块：两 writer 内容同 hash 语义等价（同 token 前缀），replace 原子性保证 reader 只见完整文件。

## §5 PD 标记（预留，T5b 消费）

Sidecar 约定（T5c 不实现）：

```text
<root>/<model_id>/<block_hash:016x>.pd.json
{ "writer": "<pod名>", "role": "prefill", "ts": <unix秒> }
```

gateway 永不读写 `.bin` 字节；标记只经此 sidecar 与请求头传递（root/017 §5 穿边界的只有 hash/标记/metrics）。

## §6 互通判据（验收用）

无共享内存的两个进程：writer put 块 → reader get 同 hash → 逐元素相等、dtype/shape 语义一致。跨容器（PVC 共享）同理 = LV2 判据。
