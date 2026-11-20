// probe.cu — SMEM 空闲分配探针（issue #33 / DESIGN: doc/topics/issue33_smem_block_hole.md）
//
// 目的：判定「同 SM 上不同 SMEM 尺寸的 block 交错申请/释放，是否会留下无法复用的空洞」。
// 方法：每个 block 启动与退出各写一条 (smid, %globaltimer) 记录；host 侧按 SM 重排出
//       「空闲字节 / 未启动 block 数」时间线，再用 occupancy API 的 N_max 作为对照上界。
//
// 观测是只读的：不写 SMEM 内容（只 touch 一个字节确认分配生效），不改变被测分配行为。

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <map>
#include <algorithm>
#include <thread>
#include <chrono>
#include <cuda_runtime.h>

#define CUDA_CHECK(x)                                                        \
  do {                                                                       \
    cudaError_t e_ = (x);                                                    \
    if (e_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, \
              cudaGetErrorString(e_));                                       \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

// ---------------------------------------------------------------- 记录结构
// kid_phase：低 16 位 = kid，bit16 = phase(0 启动/1 退出)
// off = dynamic smem 在 SMEM 窗口内的偏移（__cvta_generic_to_shared），用于直接观察放置位置
struct Rec {
  unsigned long long t;
  unsigned int       smid;
  unsigned int       kid_phase;
  unsigned int       off;
};

static const int KID_A = 0, KID_B = 1, KID_C = 2, KID_D = 3;
static const int SMEM_B[4] = {64 * 1024, 32 * 1024, 16 * 1024, 24 * 1024};
static const int THREADS   = 128;

// ---------------------------------------------------------------- 探针 kernel
__global__ void probe(Rec *rec, unsigned int *slot, int kid,
                      unsigned long long spin_ns, unsigned int stagger_ns) {
  extern __shared__ char smem[];
  smem[threadIdx.x] = (char)kid;  // 确认动态 SMEM 确实被分配（其余不碰）

  unsigned long long t0, t1, now;
  unsigned int smid;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));

  // 只有 lane 0 写记录：每 block 两条，槽位由全局计数器分配
  if (threadIdx.x == 0) {
    unsigned int i = atomicAdd(slot, 1u);
    rec[i].t         = t0;
    rec[i].smid      = smid;
    rec[i].kid_phase = (unsigned int)kid;
    rec[i].off       = (unsigned int)__cvta_generic_to_shared(smem);
  }

  // 驻留：spin_ns + stagger_ns × (blockIdx & 7)，使退出时刻可预测地错开
  unsigned long long until = t0 + spin_ns + (unsigned long long)stagger_ns * (blockIdx.x & 7u);
  now = t0;
  while (now < until) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));

  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (threadIdx.x == 0) {
    unsigned int i = atomicAdd(slot, 1u);
    rec[i].t         = t1;
    rec[i].smid      = smid;
    rec[i].kid_phase = (unsigned int)kid | (1u << 16);
    rec[i].off       = (unsigned int)__cvta_generic_to_shared(smem);
  }
}

// E4 用：按「本 SM 内的到达序号 ord」决定退出时刻，不依赖 blockIdx→SM 的映射。
// kid_phase 的 bit17 起存 ord，便于 host 侧重建每 SM 的局部布局。
__global__ void probe_ord(Rec *rec, unsigned int *slot, unsigned int *smcnt,
                          unsigned long long long_ns, unsigned long long short_ns,
                          unsigned int early_mask) {
  extern __shared__ char smem[];
  smem[threadIdx.x] = 1;
  unsigned long long t0, t1, now;
  unsigned int smid;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  __shared__ int myord;
  if (threadIdx.x == 0) {
    myord = (int)atomicAdd(&smcnt[smid], 1u);
    unsigned int i = atomicAdd(slot, 1u);
    rec[i].t         = t0;
    rec[i].smid      = smid;
    rec[i].kid_phase = (unsigned int)KID_C | ((unsigned int)myord << 17);
    rec[i].off       = (unsigned int)__cvta_generic_to_shared(smem);
  }
  __syncthreads();

  bool early = ((early_mask >> (myord & 31)) & 1u) != 0;   // 由 host 指定哪几个 ord 先走
  unsigned long long until = t0 + (early ? short_ns : long_ns);
  now = t0;
  while (now < until) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));

  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (threadIdx.x == 0) {
    unsigned int i = atomicAdd(slot, 1u);
    rec[i].t         = t1;
    rec[i].smid      = smid;
    rec[i].kid_phase = (unsigned int)KID_C | (1u << 16) | ((unsigned int)myord << 17);
    rec[i].off       = (unsigned int)__cvta_generic_to_shared(smem);
  }
}

// 提交时刻打点：与后续 kernel 同 stream 入队，两者之差 = 「提交→启动」的排队延迟（GPU 时钟）
__global__ void stamp(unsigned long long *out) {
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*out));
}

// ---------------------------------------------------------------- host 侧
struct Dev {
  int    sms;
  size_t cap;  // 每 SM 可分给 block 的 SMEM 上限（字节）
};

static Dev dev_info() {
  Dev d{};
  int v = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0));
  d.sms = v;
  CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
  d.cap = (size_t)v;
  return d;
}

// E0：三个尺寸的 N_max 与剩余可用量（判据的分母）
static void occ_table() {
  printf("== E0 occupancy table (threads=%d) ==\n", THREADS);
  for (int k = 0; k < 3; ++k) {
    CUDA_CHECK(cudaFuncSetAttribute((const void *)probe,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    SMEM_B[KID_A]));
    int nmax = 0;
    size_t avail = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nmax, (const void *)probe,
                                                             THREADS, SMEM_B[k]));
    CUDA_CHECK(cudaOccupancyAvailableDynamicSMemPerBlock(&avail, (const void *)probe,
                                                         nmax, THREADS));
    printf("VERIFY_JSON {\"kid\":%d,\"smem_b\":%d,\"nmax\":%d,\"avail_b\":%zu}\n",
           k, SMEM_B[k], nmax, avail);
  }
}

// ---------------------------------------------------------------- launch 三段式
// alloc_job → submit（只入队，不同步）→ 全部提交后再 sync → collect
// 这样 E2 的两个 kernel 才真正并发；在 submit 之间同步会把 A/B 拆成串行。
struct Job {
  Rec          *rec  = nullptr;
  unsigned int *slot = nullptr;
  size_t        cap  = 0;
};

static Job alloc_job(int grid) {
  Job j;
  j.cap = (size_t)grid * 2;  // 每 block 两条记录
  CUDA_CHECK(cudaMalloc(&j.rec, j.cap * sizeof(Rec)));
  CUDA_CHECK(cudaMalloc(&j.slot, sizeof(unsigned int)));
  return j;
}

static void submit(Job &j, int kid, int grid, cudaStream_t st,
                   unsigned long long spin_ns, unsigned int stagger_ns) {
  CUDA_CHECK(cudaFuncSetAttribute((const void *)probe,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  SMEM_B[KID_A]));  // 允许 64 KB
  CUDA_CHECK(cudaMemsetAsync(j.slot, 0, sizeof(unsigned int), st));
  probe<<<grid, THREADS, SMEM_B[kid], st>>>(j.rec, j.slot, kid, spin_ns, stagger_ns);
  CUDA_CHECK(cudaGetLastError());
}

static std::vector<Rec> collect(Job &j) {
  unsigned int used = 0;
  CUDA_CHECK(cudaMemcpy(&used, j.slot, sizeof(unsigned int), cudaMemcpyDeviceToHost));
  std::vector<Rec> out(used);
  if (used) CUDA_CHECK(cudaMemcpy(out.data(), j.rec, used * sizeof(Rec), cudaMemcpyDeviceToHost));
  cudaFree(j.rec);
  cudaFree(j.slot);
  std::sort(out.begin(), out.end(), [](const Rec &a, const Rec &b) { return a.t < b.t; });
  return out;
}

struct Sample {
  long long t_us;
  int       pending;     // 全局尚未启动的 block 数
  size_t    free_min;    // 所有 SM 中最小的空闲字节
  size_t    free_max;    // 所有 SM 中最大的空闲字节
  int       smid_max;    // free_max 所属 SM
  long long used_max;    // smid_max 上的在用字节（用于判「窗口内该 SM 是否收到过 block」）
};

// 把记录重排成时间线：按 1 µs 采样
static std::vector<Sample> timeline(const std::vector<std::vector<Rec>> &runs,
                                   const std::vector<int> &grids,
                                   const Dev &d) {
  // 事件：(t, smid, delta_blocks, delta_bytes)
  struct Ev { unsigned long long t; int smid; int db; long long dby; };
  std::vector<Ev> ev;
  long long total_blocks = 0;
  for (size_t r = 0; r < runs.size(); ++r) {
    total_blocks += grids[r];
    for (const Rec &x : runs[r]) {
      int kid = (int)(x.kid_phase & 0xffff);
      bool end = (x.kid_phase >> 16) & 1u;
      ev.push_back({x.t, (int)x.smid, end ? -1 : +1,
                    end ? -(long long)SMEM_B[kid] : +(long long)SMEM_B[kid]});
    }
  }
  std::sort(ev.begin(), ev.end(), [](const Ev &a, const Ev &b) { return a.t < b.t; });

  std::vector<long long> used(d.sms, 0);
  std::vector<int> active(d.sms, 0);
  std::vector<Sample> out;
  long long launched = 0;
  size_t p = 0;
  if (ev.empty()) return out;
  unsigned long long t0 = ev.front().t, t1 = ev.back().t;
  for (unsigned long long t = t0; t <= t1; t += 1000) {  // 1 µs
    while (p < ev.size() && ev[p].t <= t) {
      used[ev[p].smid] += ev[p].dby;
      active[ev[p].smid] += ev[p].db;
      launched += (ev[p].db > 0) ? 1 : 0;
      ++p;
    }
    size_t fmin = (size_t)-1, fmax = 0;
    int smax = -1;
    for (int s = 0; s < d.sms; ++s) {  // %smid 从 0 开始编号
      size_t f = d.cap > (size_t)used[s] ? d.cap - (size_t)used[s] : 0;
      if (f < fmin) fmin = f;
      if (f > fmax) { fmax = f; smax = s; }
    }
    out.push_back({(long long)((t - t0) / 1000), (int)(total_blocks - launched),
                   fmin, fmax, smax, smax >= 0 ? used[smax] : 0});
  }
  return out;
}

// Q2：连续 ≥ T 的窗口里同时满足
//   (a) 仍有未启动 block；(b) 某 SM 空闲 ≥ 32 KB；(c) 窗口内该 SM 的在用字节没变（说明它没收到 block）
// 注意：即使 (a)(b)(c) 全成立，也只能说明「分配器/调度器没有利用这块空间」，
// 不能区分「洞」与「调度策略不打包」。HIT 只作为 E3 的触发条件，不构成洞的证据。
static bool verdict(const std::vector<Sample> &tl, long long T_us, const char *tag) {
  const size_t need = (size_t)SMEM_B[KID_B];
  long long run = 0;
  size_t peak_free = 0;
  int peak_sm = -1;
  long long base_used = -1;
  bool hit = false;
  auto flush = [&](long long len) {
    if (len >= T_us) {
      printf("Q2=HIT(suspect) [%s] window=%lld us  smid=%d  free_peak=%zu B  used=const %lld\n",
             tag, len, peak_sm, peak_free, base_used);
      hit = true;
    }
  };
  for (size_t i = 0; i < tl.size(); ++i) {
    bool ok = tl[i].pending > 0 && tl[i].free_max >= need;
    if (ok && run == 0) { peak_free = tl[i].free_max; peak_sm = tl[i].smid_max; base_used = tl[i].used_max; }
    if (ok && tl[i].used_max != base_used) ok = false;  // 该 SM 收到过 block → 不算
    if (ok) { peak_free = std::max(peak_free, tl[i].free_max); ++run; }
    else { flush(run); run = 0; peak_free = 0; peak_sm = -1; base_used = -1; }
  }
  flush(run);
  if (!hit)
    printf("Q2=MISS [%s] 未发现「有未启动 block + 某 SM 空闲 >= %zu B + 该 SM 期间零分配」持续 >= %lld us\n",
           tag, need, T_us);
  return hit;
}

static void dump_csv(const std::vector<std::vector<Rec>> &runs, const char *path) {
  FILE *f = fopen(path, "w");
  if (!f) { fprintf(stderr, "无法写 %s\n", path); return; }
  fprintf(f, "kernel,smid,t_ns,phase,smem_b,off\n");
  for (size_t r = 0; r < runs.size(); ++r) {
    for (const Rec &x : runs[r]) {
      int kid = (int)(x.kid_phase & 0xffff);
      int ph  = (int)((x.kid_phase >> 16) & 1u);
      fprintf(f, "%d,%u,%llu,%d,%d,%u\n", kid, x.smid, x.t, ph, SMEM_B[kid], x.off);
    }
  }
  fclose(f);
}

int main() {
  Dev d = dev_info();
  printf("GPU=%d SMs  smem_per_sm=%zu B\n", d.sms, d.cap);
  occ_table();

  const long long T_US = 50;
  const unsigned long long SPIN = 300000;   // 300 µs 驻留
  const unsigned int STAGGER = 40000;       // 每档 +40 µs，8 档

  // ---------------- E1：单尺寸基线 ----------------
  printf("\n== E1 baseline: A(64KB) only, grid=%d ==\n", d.sms * 4);
  {
    Job ja = alloc_job(d.sms * 4);
    submit(ja, KID_A, d.sms * 4, 0, SPIN, STAGGER);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::vector<Rec>> runs{collect(ja)};
    std::vector<int> grids{d.sms * 4};
    auto tl = timeline(runs, grids, d);
    long long bad = 0, frames = 0;
    for (const Sample &s : tl) {
      if (s.pending == 0) continue;  // 尾部收尾帧不计
      ++frames;
      // 判据用「够放下同尺寸另一个 block」（而不是 > 0）：
      // 64 KB block 与 100 KB 容量之间本来就有 36 KB 余量，> 0 会全是假阳性
      if (s.free_min >= (size_t)SMEM_B[KID_A]) ++bad;
    }
    printf("E1 frames=%lld  frames_with_room_for_another=%lld\n", frames, bad);
    dump_csv(runs, "out/e1.csv");
  }

  // ---------------- E2：双尺寸交错（真正并发：两个 stream 先后入队，再统一 sync） ----------------
  printf("\n== E2 interleaved: A(64KB)+B(32KB), grid=%d each ==\n", d.sms * 4);
  {
    cudaStream_t s1, s2;
    CUDA_CHECK(cudaStreamCreate(&s1));
    CUDA_CHECK(cudaStreamCreate(&s2));

    Job ja = alloc_job(d.sms * 4);
    Job jb = alloc_job(d.sms * 4);
    // A、B 用不同驻留时长，制造 A 退出 / B 申请重叠的窗口
    submit(ja, KID_A, d.sms * 4, s1, SPIN, STAGGER);
    submit(jb, KID_B, d.sms * 4, s2, SPIN / 2, STAGGER);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<std::vector<Rec>> runs{collect(ja), collect(jb)};
    std::vector<int> grids{d.sms * 4, d.sms * 4};
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);

    auto tl = timeline(runs, grids, d);
    printf("E2 samples=%zu\n", tl.size());
    dump_csv(runs, "out/e2.csv");
    FILE *f = fopen("out/timeline.csv", "w");
    if (f) {
      fprintf(f, "t_us,pending,free_min_b,free_max_b,smid_max\n");
      for (const Sample &s : tl)
        fprintf(f, "%lld,%d,%zu,%zu,%d\n", s.t_us, s.pending, s.free_min, s.free_max, s.smid_max);
      fclose(f);
    }
    verdict(tl, T_US, "E2");
  }

  printf("\n注意：free_bytes = maxSharedMemoryPerMultiprocessor - 在用字节，是**上界**"
         "（未扣每 block 的保留量与对齐）。因此：\n"
         "  Q2=MISS 是较强证据（连上界都腾不出空间）\n"
         "  Q2=HIT  只说明「某 SM 有空间却零分配」，无法区分「洞」与「调度器不打包」——"
         "仅作为 E3 的触发条件\n");

  // ---------------- E3：决定性实验（LIFO/栈 vs 可复用） ----------------
  // 布局假设：A(64KB) 先占低位，C(16KB) 紧随其上 → 尾部剩 20KB。
  // A 在 600 µs 退出后，若分配器能复用低位的 64KB 洞，B(32KB) 应立即进入；
  // 若只能在「高水位之上」分配（栈式），B 要等 C 退出（1400 µs）。
  // 此时 SM 上空闲 84KB > 32KB，是命题 P 要求的条件，且 A/C 两个 grid 早已派发完，
  // 不存在 E2 里「等前一个 grid 派发完」的混淆。
  printf("\n== E3 stack test: A(64KB,600us) + C(16KB,1400us) -> B(32KB) submitted at +700us ==\n");
  {
    cudaStream_t s1, s2, s3;
    CUDA_CHECK(cudaStreamCreate(&s1));
    CUDA_CHECK(cudaStreamCreate(&s2));
    CUDA_CHECK(cudaStreamCreate(&s3));

    Job ja = alloc_job(d.sms);
    Job jc = alloc_job(d.sms);
    Job jb = alloc_job(d.sms);

    submit(ja, KID_A, d.sms, s1, 600000ULL, 0);    // 600 µs
    submit(jc, KID_C, d.sms, s2, 1400000ULL, 0);   // 1400 µs
    std::this_thread::sleep_for(std::chrono::microseconds(700));
    submit(jb, KID_B, d.sms, s3, 100000ULL, 0);    // 100 µs

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
    cudaStreamDestroy(s3);

    std::vector<std::vector<Rec>> runs{collect(ja), collect(jc), collect(jb)};
    std::vector<int> grids{d.sms, d.sms, d.sms};
    dump_csv(runs, "out/e3.csv");

    unsigned long long t0 = ~0ULL;
    for (const auto &r : runs)
      for (const Rec &x : r) t0 = std::min(t0, x.t);
    auto starts = [&](size_t r, int ph) {
      std::vector<double> v;
      for (const Rec &x : runs[r])
        if (((x.kid_phase >> 16) & 1u) == (unsigned)ph) v.push_back((x.t - t0) / 1000.0);
      std::sort(v.begin(), v.end());
      return v;
    };
    auto bs = starts(2, 0), ces = starts(1, 1);
    printf("E3 A_end_last=%.1f us  C_end_last=%.1f us\n",
           starts(0, 1).back(), ces.back());
    if (!bs.empty()) {
      printf("E3 B_start_first=%.1f us  B_start_last=%.1f us\n", bs.front(), bs.back());
      bool reused = bs.front() < ces.front() - 50.0;  // 在 C 仍有 block 驻留时 B 就进来了
      printf("E3 verdict=%s  （%s）\n", reused ? "REUSE" : "NO_REUSE",
             reused ? "A 退出后 B 进入，低位空洞可复用"
                    : "B 等到 C 退出才进入，未复用 A 留下的低位空洞");
    }
    auto tl3 = timeline(runs, grids, d);
    verdict(tl3, 50, "E3");
  }

  // ---------------- E4：真碎片测试 ----------------
  // 每个 SM 用 5×16KB 填到 nmax（5 是 E0 实测值，6 个装不下：6×16KB + 每 block 1KB 保留 > 100KB）。
  // 让每 SM 的第 2、4 个 block（ord=1,3）在 600 µs 退出，其余 3 个留到 1400 µs。
  // 形状：16K(活) 16K(洞) 16K(活) 16K(洞) 16K(活) + 20K 尾。
  // 此时总空闲 = 16+16+20 = 52 KB ≥ 32 KB，但最大连续只有 20 KB（尾部），
  // 且两个洞互不相邻、也不与尾部相邻 ⇒ B(32KB) 若在 1400 µs 前进入，
  // 只能是分配器做了合并/搬移；否则被卡住就是「总空闲够、无连续区间够」的确证。
  printf("\n== E4 fragmentation: 5x16KB/SM, ord 1&3 exit at 600us -> B(32KB) at +700us ==\n");
  {
    const int PER_SM = 5;
    const int grid   = d.sms * PER_SM;
    cudaStream_t s1, s2;
    CUDA_CHECK(cudaStreamCreate(&s1));
    CUDA_CHECK(cudaStreamCreate(&s2));

    Job jc = alloc_job(grid);
    Job jb = alloc_job(d.sms);
    unsigned int *smcnt = nullptr;
    CUDA_CHECK(cudaMalloc(&smcnt, sizeof(unsigned int) * d.sms));
    CUDA_CHECK(cudaMemsetAsync(smcnt, 0, sizeof(unsigned int) * d.sms, s1));
    CUDA_CHECK(cudaFuncSetAttribute((const void *)probe_ord,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    SMEM_B[KID_C]));
    probe_ord<<<grid, THREADS, SMEM_B[KID_C], s1>>>(jc.rec, jc.slot, smcnt, 1400000ULL, 600000ULL, 0xAu);
    CUDA_CHECK(cudaGetLastError());

    std::this_thread::sleep_for(std::chrono::microseconds(700));
    unsigned long long *st = nullptr;
    CUDA_CHECK(cudaMalloc(&st, sizeof(unsigned long long)));
    stamp<<<1, 1, 0, s2>>>(st);              // 记录 B 的提交时刻（GPU 时钟）
    submit(jb, KID_B, d.sms, s2, 100000ULL, 0);   // B(32KB)

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);

    std::vector<std::vector<Rec>> runs{collect(jc), collect(jb)};
    dump_csv(runs, "out/e4.csv");
    cudaFree(smcnt);
    unsigned long long sv = 0;
    CUDA_CHECK(cudaMemcpy(&sv, st, sizeof(sv), cudaMemcpyDeviceToHost));
    cudaFree(st);

    unsigned long long t0 = ~0ULL;
    for (const auto &r : runs)
      for (const Rec &x : r) t0 = std::min(t0, x.t);

    // 每 SM 的 5 个 ord 是否齐全，以及长驻 block 的最早退出时刻
    std::vector<int> seen(d.sms, 0);
    double long_end_min = 1e30;
    for (const Rec &x : runs[0]) {
      int ord  = (int)(x.kid_phase >> 17);
      bool end = (x.kid_phase >> 16) & 1u;
      if (!end) seen[x.smid] |= (1 << (ord & 31));
      else if (!(ord == 1 || ord == 3)) long_end_min = std::min(long_end_min, (x.t - t0) / 1000.0);
    }
    int full = 0;
    for (int s = 0; s < d.sms; ++s) full += (seen[s] == 0x1f);   // 0..4 全到
    printf("E4 sms_with_5_blocks=%d/%d  long_end_min=%.1f us\n", full, d.sms, long_end_min);

    double bfirst = 1e30;
    unsigned long long bfirst_abs = ~0ULL;
    for (const Rec &x : runs[1])
      if (((x.kid_phase >> 16) & 1u) == 0 && x.t < bfirst_abs) {
        bfirst_abs = x.t;
        bfirst = (x.t - t0) / 1000.0;
      }
    if (bfirst > 1e29) printf("E4 B_never_started\n");
    else {
      printf("E4 B_start_first=%.1f us（相对首个 16KB block）  submit_to_start=%.1f us\n",
             bfirst, (double)(bfirst_abs - sv) / 1000.0);
    }

    // 判据用「提交→启动」延迟：不受 host sleep 与 GPU 时钟换算误差影响。
    // 未被阻塞时应为数十 µs；被阻塞则要等到长驻 block 退出（约 800 µs 后）。
    bool can_reuse = bfirst_abs != ~0ULL && (bfirst_abs - sv) < 500000ULL;
    printf("E4 verdict=%s （%s）\n", can_reuse ? "NOT_BLOCKED" : "BLOCKED",
           can_reuse ? "B 在提交后立即进入 → 空闲区（洞/尾）能被利用，未见不可复用空洞"
                     : "B 被卡住到长驻 block 退出 → 待复核");

    // 直读偏移的尝试（结论：不可行）
    // __cvta_generic_to_shared 给的是 CTA 相对地址：同一 SM 上 5 个 block 若报同一个值，
    // 说明它只是「静态 smem 之后的 dynamic 基址」，硬件访存时才加该 CTA 的 SMEM 基址。
    // 物理放置（谁占 [16K,32K)）在软件侧没有任何可读接口。
    std::map<int, std::map<unsigned int, int>> offs;
    for (const Rec &x : runs[0])
      if (((x.kid_phase >> 16) & 1u) == 0) offs[x.smid][x.off]++;
    int distinct_ok = 0;
    unsigned int sample = 0;
    for (auto &kv : offs) {
      if (kv.second.size() > 1) ++distinct_ok;
      if (!sample) sample = kv.second.begin()->first;
    }
    printf("E4 off_values_per_sm=%d/%zu  sample_off=+%u  ⇒ %s\n",
           distinct_ok, offs.size(), sample,
           distinct_ok ? "每 SM 报多个值（物理偏移可观测）"
                       : "全 SM 同值：CTA 相对地址，物理放置不可观测");
    if (bfirst_abs != ~0ULL) {
      for (const Rec &x : runs[1])
        if (((x.kid_phase >> 16) & 1u) == 0 && x.t == bfirst_abs) {
          printf("E4 B_first smid=%u off=+%u（同为 CTA 相对值，无法判定落在哪个物理区）\n",
                 x.smid, x.off);
          break;
        }
    }

    std::vector<int> g4{grid, d.sms};
    auto tl4 = timeline(runs, g4, d);
    verdict(tl4, 50, "E4");
  }

  // ---------------- E4b：单洞版（去掉「两个洞是否相邻」这个混淆） ----------------
  // 5×16KB，只让每 SM 的 ord=2（按到达序在中间）退出 → 只剩 1 个洞。
  // 记账（含每 block 1KB 保留）：5×17408=87040，剩 15360；一个退出后总空闲 31744 B。
  // 请求 24KB：总量够，但最大连续只有 16384（洞）或 15360（尾），且二者不相邻
  // （前提：放置按到达序，ord2 不在最顶端）。
  // 若仍被卡到 1400 µs，即「总空闲 ≥ 请求、无连续区间」的确证；若提前进入，
  // 说明分配器会合并/搬移，或放置顺序与到达序不符。
  printf("\n== E4b single-hole: 5x16KB/SM, only ord 2 exits -> D(24KB) at +700us ==\n");
  {
    const int PER_SM = 5;
    const int grid   = d.sms * PER_SM;
    cudaStream_t s1, s2;
    CUDA_CHECK(cudaStreamCreate(&s1));
    CUDA_CHECK(cudaStreamCreate(&s2));

    Job jc = alloc_job(grid);
    Job jd = alloc_job(d.sms);
    unsigned int *smcnt = nullptr;
    CUDA_CHECK(cudaMalloc(&smcnt, sizeof(unsigned int) * d.sms));
    CUDA_CHECK(cudaMemsetAsync(smcnt, 0, sizeof(unsigned int) * d.sms, s1));
    CUDA_CHECK(cudaFuncSetAttribute((const void *)probe_ord,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    SMEM_B[KID_C]));
    probe_ord<<<grid, THREADS, SMEM_B[KID_C], s1>>>(jc.rec, jc.slot, smcnt, 1400000ULL, 600000ULL, 0x4u);
    CUDA_CHECK(cudaGetLastError());

    std::this_thread::sleep_for(std::chrono::microseconds(700));
    unsigned long long *st = nullptr;
    CUDA_CHECK(cudaMalloc(&st, sizeof(unsigned long long)));
    stamp<<<1, 1, 0, s2>>>(st);              // 记录 D 的提交时刻（GPU 时钟）
    submit(jd, KID_D, d.sms, s2, 100000ULL, 0);   // D(24KB)

    CUDA_CHECK(cudaDeviceSynchronize());
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);

    std::vector<std::vector<Rec>> runs{collect(jc), collect(jd)};
    dump_csv(runs, "out/e4b.csv");
    cudaFree(smcnt);
    unsigned long long sv = 0;
    CUDA_CHECK(cudaMemcpy(&sv, st, sizeof(sv), cudaMemcpyDeviceToHost));
    cudaFree(st);

    unsigned long long t0 = ~0ULL;
    for (const auto &r : runs)
      for (const Rec &x : r) t0 = std::min(t0, x.t);

    double long_end_min = 1e30;
    int early_end = 0;
    for (const Rec &x : runs[0]) {
      int ord  = (int)(x.kid_phase >> 17);
      bool end = (x.kid_phase >> 16) & 1u;
      if (end && ord != 2) long_end_min = std::min(long_end_min, (x.t - t0) / 1000.0);
      if (end && ord == 2) ++early_end;
    }
    printf("E4b early_ends=%d  long_end_min=%.1f us\n", early_end, long_end_min);

    double dfirst = 1e30;
    unsigned long long dfirst_abs = ~0ULL;
    for (const Rec &x : runs[1])
      if (((x.kid_phase >> 16) & 1u) == 0 && x.t < dfirst_abs) {
        dfirst_abs = x.t;
        dfirst = (x.t - t0) / 1000.0;
      }

    const long long free_total = 15360 + 16384;   // 尾 + 一个洞
    printf("E4b free_total=%lld B（尾 15360 + 洞 16384） request=%d B  max_contig<=16384 B\n",
           free_total, SMEM_B[KID_D]);
    if (dfirst > 1e29) printf("E4b D_never_started\n");
    else printf("E4b D_start_first=%.1f us  submit_to_start=%.1f us\n",
                dfirst, (double)(dfirst_abs - sv) / 1000.0);

    // 与 E4 同一判据：提交→启动延迟 < 500 µs 视为立即进入。
    bool blocked = !(dfirst_abs != ~0ULL && (dfirst_abs - sv) < 500000ULL);
    printf("E4b verdict=%s （%s）\n", blocked ? "BLOCKED" : "NOT_BLOCKED",
           blocked ? "总空闲 >= 24KB 但无 24KB 连续区间，D 被卡住 → 碎片成立（前提：放置按到达序）"
                   : "D 提交后立即进入 → 分配器可合并/搬移，或放置顺序与到达序不符");

    // 偏移同样不可观测（见 E4 说明）；D 报出的是 CTA 相对值
    if (dfirst_abs != ~0ULL) {
      for (const Rec &x : runs[1])
        if (((x.kid_phase >> 16) & 1u) == 0 && x.t == dfirst_abs) {
          printf("E4b D_first smid=%u off=+%u（CTA 相对值；洞径 16KB < 请求 24KB，"
                 "进入即证明 24KB 连续区存在）\n", x.smid, x.off);
          break;
        }
    }
  }

  return 0;
}
