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
// 16 B，便于 coalesced 回读。kid_phase：低 16 位 = kid，bit16 = phase(0 启动/1 退出)
struct Rec {
  unsigned long long t;
  unsigned int       smid;
  unsigned int       kid_phase;
};

static const int KID_A = 0, KID_B = 1, KID_C = 2;
static const int SMEM_B[3] = {64 * 1024, 32 * 1024, 16 * 1024};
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
  }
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
  fprintf(f, "kernel,smid,t_ns,phase,smem_b\n");
  for (size_t r = 0; r < runs.size(); ++r) {
    for (const Rec &x : runs[r]) {
      int kid = (int)(x.kid_phase & 0xffff);
      int ph  = (int)((x.kid_phase >> 16) & 1u);
      fprintf(f, "%d,%u,%llu,%d,%d\n", kid, x.smid, x.t, ph, SMEM_B[kid]);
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

  return 0;
}
