// Paged attention of a few query tokens per sequence (kernels/paged_attention.cu): accuracy against an fp64 reference,
// the bit-level properties the kernel claims, and timing.
//   test_paged_attention                                         the checks
//   test_paged_attention bench <sequences> <len> <query tokens> [chunk=1024] [reps=20] [kv_heads=2] [group=6] [bound of total keys]
//                              [shared=0]   (1: the sequences are consecutive pieces of one sequence of len keys, over one cache)
// Bit-level checks (outputs compared as bf16 codes):
//   batch      a sequence alone == the sequence inside a batch of others (any block shape the batch selects);
//   verify     query token i of n in one call == the token alone, with the sequence cut after it (a decode step), for
//              n = 2, 4, 5, 8, 10 (the 16-, 32- and 64-row blocks);
//   blocks     the same logical cache on other physical blocks == itself;
//   window     a sequence seen from key f on (seq_first, a multiple of the chunk; the keys below f are NaN) == the
//              sequence without its first f keys, alone and in a batch with sequences seen whole;
//   order      the chunks taken a chunk of every sequence after another == in sequence order, for every block shape;
//   unused cache slots hold NaN: a read past a sequence's keys shows up in every check.
// The chunk size is part of the arithmetic: two chunk sizes differ by accumulation-order noise (reported, not gated).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "kernels/kernels.h"

namespace {

constexpr int kD = 256;
int failures = 0;

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float from_bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

template <typename T>
struct Device {
  T* p = nullptr;
  size_t n = 0;
  Device() = default;
  explicit Device(size_t count) : n(count) {
    void* raw = nullptr;
    check(cudaMalloc(&raw, std::max<size_t>(count, 1) * sizeof(T)), "cudaMalloc");
    p = static_cast<T*>(raw);
  }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    check(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(p); }
  std::vector<T> download() const {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
  }
};

struct Geometry {
  int kv_heads = 2, group = 6, block_size = 784;
  int q_heads() const { return kv_heads * group; }
};

// A sequence's logical cache and its query tokens.
struct Seq {
  int len = 0, n_q = 0;
  int first = 0;  // the first key its query tokens see
  std::vector<uint16_t> k, v;  // [len, kv_heads, 256]
  std::vector<uint16_t> q;     // [n_q, q_heads, 256]
};

Seq random_seq(const Geometry& g, int len, int n_q, std::mt19937& rng) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  Seq s;
  s.len = len;
  s.n_q = n_q;
  s.k.resize(static_cast<size_t>(len) * g.kv_heads * kD);
  s.v.resize(s.k.size());
  s.q.resize(static_cast<size_t>(n_q) * g.q_heads() * kD);
  for (auto& x : s.k) x = to_bf16(normal(rng));
  for (auto& x : s.v) x = to_bf16(normal(rng));
  for (auto& x : s.q) x = to_bf16(normal(rng));
  return s;
}

// Query token i of s as a decode step: the sequence cut after the token.
Seq decode_view(const Geometry& g, const Seq& s, int i) {
  Seq d;
  d.len = s.len - (s.n_q - 1 - i);
  d.n_q = 1;
  d.k.assign(s.k.begin(), s.k.begin() + static_cast<size_t>(d.len) * g.kv_heads * kD);
  d.v.assign(s.v.begin(), s.v.begin() + static_cast<size_t>(d.len) * g.kv_heads * kD);
  const size_t row = static_cast<size_t>(g.q_heads()) * kD;
  d.q.assign(s.q.begin() + i * row, s.q.begin() + (i + 1) * row);
  return d;
}

// Query tokens a .. b - 1 of s as a sequence of their own: the cache up to the last one's keys.
Seq part_of(const Geometry& g, const Seq& s, int a, int b) {
  Seq d;
  d.len = s.len - (s.n_q - b);
  d.n_q = b - a;
  d.k.assign(s.k.begin(), s.k.begin() + static_cast<size_t>(d.len) * g.kv_heads * kD);
  d.v.assign(s.v.begin(), s.v.begin() + static_cast<size_t>(d.len) * g.kv_heads * kD);
  const size_t row = static_cast<size_t>(g.q_heads()) * kD;
  d.q.assign(s.q.begin() + a * row, s.q.begin() + b * row);
  return d;
}

struct Run {
  int chunk = 1024;
  unsigned block_seed = 1;  // the physical placement
  int max_q = 0;            // 0: the batch's own maximum
  int64_t max_total_keys = 0;
  int block_rows = 0, buffers = 0;  // 0: the launch's pick
  int group_warps = 0;
  int chunk_order = 0;
  const std::vector<uint16_t>* gate = nullptr;  // [query tokens of the batch, q_heads, 256]: applied by the launch
};

// The batch through the kernel: out [query tokens of the batch, q_heads, 256].
std::vector<uint16_t> run(const Geometry& g, const std::vector<const Seq*>& batch, const Run& r, float scale) {
  const int n = static_cast<int>(batch.size());
  std::vector<int> blocks_of(n);
  int width = 1, total = 0, max_q = 1;
  int64_t keys = 0;
  for (int i = 0; i < n; ++i) {
    blocks_of[i] = (batch[i]->len + g.block_size - 1) / g.block_size;
    width = std::max(width, blocks_of[i]);
    total += blocks_of[i];
    max_q = std::max(max_q, batch[i]->n_q);
    keys += batch[i]->len;
  }
  const int physical = total + 3;  // spare blocks stay NaN
  std::vector<int> order(physical);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(r.block_seed);
  std::shuffle(order.begin(), order.end(), rng);
  const int64_t slot_stride = 2 * kD, head_stride = static_cast<int64_t>(g.block_size) * slot_stride, block_stride = g.kv_heads * head_stride;
  std::vector<uint16_t> cache(static_cast<size_t>(physical) * block_stride, 0x7fc0);
  std::vector<int32_t> table(static_cast<size_t>(n) * width, 0), q_begin(n + 1, 0), seq_len(n), seq_first(n, 0);
  bool windows = false;
  std::vector<uint16_t> q;
  int next = 0;
  for (int i = 0; i < n; ++i) {
    const Seq& s = *batch[i];
    for (int b = 0; b < blocks_of[i]; ++b) table[static_cast<size_t>(i) * width + b] = order[next++];
    for (int p = 0; p < s.len; ++p) {
      const int64_t block = table[static_cast<size_t>(i) * width + p / g.block_size];
      for (int h = 0; h < g.kv_heads; ++h) {
        uint16_t* dst = cache.data() + block * block_stride + h * head_stride + (p % g.block_size) * slot_stride;
        std::memcpy(dst, s.k.data() + (static_cast<size_t>(p) * g.kv_heads + h) * kD, kD * 2);
        std::memcpy(dst + kD, s.v.data() + (static_cast<size_t>(p) * g.kv_heads + h) * kD, kD * 2);
      }
    }
    q_begin[i + 1] = q_begin[i] + s.n_q;
    seq_len[i] = s.len;
    seq_first[i] = s.first;
    windows = windows || s.first != 0;
    q.insert(q.end(), s.q.begin(), s.q.end());
  }
  Device<uint16_t> d_cache(cache), d_q(q), d_out(q.size());
  Device<int32_t> d_table(table), d_begin(q_begin), d_len(seq_len), d_first(seq_first);
  check(cudaMemset(d_out.p, 0xff, q.size() * 2), "memset");
  flashrt_train::kernels::PagedAttention p;
  p.q = d_q.p;
  p.out = d_out.p;
  p.k = d_cache.p;
  p.v = d_cache.p + kD;
  p.block_stride = block_stride;
  p.head_stride = head_stride;
  p.slot_stride = slot_stride;
  p.block_table = d_table.p;
  p.q_begin = d_begin.p;
  p.seq_len = d_len.p;
  p.seq_first = windows ? d_first.p : nullptr;
  p.sequences = n;
  p.table_width = width;
  p.block_size = g.block_size;
  p.q_heads = g.q_heads();
  p.kv_heads = g.kv_heads;
  p.head_dim = kD;
  p.max_q = r.max_q ? r.max_q : max_q;
  p.max_total_keys = r.max_total_keys ? r.max_total_keys : keys;
  p.chunk = r.chunk;
  p.scale = scale;
  p.scratch_bytes = flashrt_train::kernels::paged_attention_scratch_bytes(n, g.kv_heads, g.group, p.max_q, p.max_total_keys, p.chunk);
  Device<uint8_t> scratch(static_cast<size_t>(p.scratch_bytes));
  p.scratch = scratch.p;
  p.block_rows = r.block_rows;
  p.buffers = r.buffers;
  p.group_warps = r.group_warps;
  p.chunk_order = r.chunk_order;
  Device<uint16_t> d_gate(r.gate != nullptr ? *r.gate : std::vector<uint16_t>(8));
  if (r.gate != nullptr) p.gate = d_gate.p;
  flashrt_train::kernels::paged_attention_bf16(p);
  check(cudaDeviceSynchronize(), "paged attention");
  return d_out.download();
}

// fp64 reference of one sequence: [n_q, q_heads, 256].
std::vector<double> reference(const Geometry& g, const Seq& s, float scale) {
  std::vector<double> out(static_cast<size_t>(s.n_q) * g.q_heads() * kD, 0.0);
  std::vector<float> kf(s.k.size()), vf(s.v.size());
  for (size_t i = 0; i < kf.size(); ++i) kf[i] = from_bf16(s.k[i]), vf[i] = from_bf16(s.v[i]);
  std::vector<double> z;
  for (int i = 0; i < s.n_q; ++i) {
    const int limit = s.len - (s.n_q - 1 - i);
    for (int qh = 0; qh < g.q_heads(); ++qh) {
      const int h = qh / g.group;
      const uint16_t* qrow = s.q.data() + (static_cast<size_t>(i) * g.q_heads() + qh) * kD;
      float qf[kD];
      for (int d = 0; d < kD; ++d) qf[d] = from_bf16(qrow[d]);
      z.assign(limit, 0.0);
      double top = -1e300;
      for (int p = 0; p < limit; ++p) {
        const float* krow = kf.data() + (static_cast<size_t>(p) * g.kv_heads + h) * kD;
        double acc = 0.0;
        for (int d = 0; d < kD; ++d) acc += static_cast<double>(qf[d]) * krow[d];
        z[p] = acc * scale;
        top = std::max(top, z[p]);
      }
      double sum = 0.0;
      for (int p = 0; p < limit; ++p) sum += (z[p] = std::exp(z[p] - top));
      double* o = out.data() + (static_cast<size_t>(i) * g.q_heads() + qh) * kD;
      for (int p = 0; p < limit; ++p) {
        const double w = z[p] / sum;
        const float* vrow = vf.data() + (static_cast<size_t>(p) * g.kv_heads + h) * kD;
        for (int d = 0; d < kD; ++d) o[d] += w * vrow[d];
      }
    }
  }
  return out;
}

void expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++failures;
}

size_t differing(const uint16_t* a, const uint16_t* b, size_t n) {
  size_t d = 0;
  for (size_t i = 0; i < n; ++i) d += a[i] != b[i];
  return d;
}

double rel_l2(const uint16_t* got, const double* want, size_t n) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double g = from_bf16(got[i]);
    if (!std::isfinite(g)) return 1e30;
    num += (g - want[i]) * (g - want[i]);
    den += want[i] * want[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}

void checks() {
  const float scale = 1.0f / 16.0f;
  std::mt19937 rng(11);
  for (const int block_size : {784, 48}) {
    Geometry g;
    g.block_size = block_size;
    for (const int chunk : {1024, 64}) {
      const std::string tag = " [block " + std::to_string(block_size) + ", chunk " + std::to_string(chunk) + "]";
      Run r;
      r.chunk = chunk;
      // lengths around the tile, chunk and block boundaries; query counts for the three block shapes
      const int lens[] = {2 * chunk + 1, 3000, 31, chunk, 1041, 4 * chunk - 2};
      const int nqs[] = {4, 1, 2, 5, 8, 10};
      std::vector<Seq> seqs;
      for (int i = 0; i < 6; ++i) seqs.push_back(random_seq(g, lens[i], nqs[i], rng));
      std::vector<const Seq*> batch;
      for (const Seq& s : seqs) batch.push_back(&s);
      const std::vector<uint16_t> all = run(g, batch, r, scale);
      const size_t row = static_cast<size_t>(g.q_heads()) * kD;

      double worst = 0.0;
      size_t at = 0;
      std::vector<size_t> begin;
      for (const Seq& s : seqs) {
        begin.push_back(at);
        const std::vector<double> want = reference(g, s, scale);
        worst = std::max(worst, rel_l2(all.data() + at, want.data(), want.size()));
        at += s.n_q * row;
      }
      char buf[160];
      std::snprintf(buf, sizeof buf, "accuracy: worst rel-L2 of a sequence against fp64 %.2e (bound 1e-2)", worst);
      expect(worst < 1e-2, buf + tag);

      size_t diff = 0;
      for (size_t i = 0; i < seqs.size(); ++i) {
        const std::vector<uint16_t> alone = run(g, {&seqs[i]}, r, scale);
        diff += differing(alone.data(), all.data() + begin[i], alone.size());
      }
      expect(diff == 0, "batch: alone == in the batch (" + std::to_string(diff) + " codes differ)" + tag);

      {  // more sequences than a block counts by itself (a kernel numbers the chunks first): each as alone
        std::vector<const Seq*> many;
        for (int rep = 0; rep < 7; ++rep)
          for (const Seq& one : seqs) many.push_back(&one);
        const std::vector<uint16_t> out = run(g, many, r, scale);
        size_t differ = 0, at = 0;
        for (const Seq* one : many) {
          const size_t n = static_cast<size_t>(one->n_q) * row;
          differ += differing(out.data() + at, all.data() + begin[static_cast<size_t>(one - seqs.data())], n);
          at += n;
        }
        expect(differ == 0, "many sequences: 42 in a launch, each as in the batch of 6 (" + std::to_string(differ) + " codes differ)" + tag);
      }
      {  // the gate as the launch's last step == mul_sigmoid_bf16 over the launch's output
        std::vector<uint16_t> gate(all.size());
        std::mt19937 gate_rng(99);
        std::normal_distribution<float> normal(0.0f, 3.0f);
        for (auto& x : gate) x = to_bf16(normal(gate_rng));
        Run gated = r;
        gated.gate = &gate;
        const std::vector<uint16_t> fused = run(g, batch, gated, scale);
        Device<uint16_t> d_all(all), d_gate(gate), d_two(all.size());
        flashrt_train::kernels::mul_sigmoid_bf16(d_all.p, d_gate.p, d_two.p, static_cast<int64_t>(all.size()));
        check(cudaDeviceSynchronize(), "mul_sigmoid");
        const std::vector<uint16_t> two = d_two.download();
        const size_t differ = differing(fused.data(), two.data(), two.size());
        expect(differ == 0, "gate: applied by the launch == mul_sigmoid over its output (" + std::to_string(differ) + " codes differ)" + tag);
      }

      diff = 0;
      for (size_t i = 0; i < seqs.size(); ++i) {
        for (int t = 0; t < seqs[i].n_q; ++t) {
          const Seq d = decode_view(g, seqs[i], t);
          const std::vector<uint16_t> one = run(g, {&d}, r, scale);
          diff += differing(one.data(), all.data() + begin[i] + t * row, row);
        }
      }
      expect(diff == 0, "verify: token i of n == the token decoded alone (" + std::to_string(diff) + " codes differ)" + tag);

      Run moved = r;
      moved.block_seed = 77;
      moved.max_total_keys = std::accumulate(std::begin(lens), std::end(lens), 0) + 37 * chunk + 100;  // a larger bound: idle blocks in the grid
      const std::vector<uint16_t> other = run(g, batch, moved, scale);
      diff = differing(other.data(), all.data(), all.size());
      expect(diff == 0, "blocks: other physical blocks and a larger bound (" + std::to_string(diff) + " codes differ)" + tag);

      {
        // sequences 0, 1 and 5 seen from a chunk boundary on, their keys below it NaN, next to the others seen whole
        const int firsts[] = {chunk, 2 * chunk, 0, 0, 0, 3 * chunk};
        std::vector<Seq> seen = seqs, cut = seqs;
        const size_t key = static_cast<size_t>(g.kv_heads) * kD;
        for (int i = 0; i < 6; ++i) {
          const int f = firsts[i];
          if (f == 0 || f >= seqs[i].len - seqs[i].n_q) continue;
          seen[i].first = f;
          std::fill(seen[i].k.begin(), seen[i].k.begin() + f * key, 0x7fc0);
          std::fill(seen[i].v.begin(), seen[i].v.begin() + f * key, 0x7fc0);
          cut[i].len -= f;
          cut[i].k.erase(cut[i].k.begin(), cut[i].k.begin() + f * key);
          cut[i].v.erase(cut[i].v.begin(), cut[i].v.begin() + f * key);
        }
        std::vector<const Seq*> seen_batch, cut_batch;
        for (int i = 0; i < 6; ++i) seen_batch.push_back(&seen[i]), cut_batch.push_back(&cut[i]);
        const std::vector<uint16_t> a = run(g, seen_batch, r, scale), b = run(g, cut_batch, r, scale);
        diff = differing(a.data(), b.data(), a.size());
        size_t windowed = 0;
        for (int i = 0; i < 6; ++i) {
          if (seen[i].first == 0) continue;
          ++windowed;
          const std::vector<uint16_t> alone = run(g, {&seen[i]}, r, scale);
          diff += differing(alone.data(), b.data() + begin[i], alone.size());
        }
        expect(diff == 0 && windowed > 0, "window: seen from key f on == without the first f keys, in a batch and alone (" + std::to_string(windowed) +
                                              " sequences, " + std::to_string(diff) + " codes differ)" + tag);
      }

      {  // every shape of the work a launch can take: the rows of a block, one or two tiles of K and V
        const std::vector<const Seq*> upto[4] = {{&seqs[1], &seqs[2]}, {&seqs[0], &seqs[1], &seqs[2]}, {&seqs[0], &seqs[1], &seqs[2], &seqs[3]}, batch};
        const int most[4] = {12, 24, 30, 60};  // the most rows of a sequence
        size_t differ = 0;
        int shapes = 0;
        for (int i = 0; i < 4; ++i) {
          const std::vector<uint16_t> picked = run(g, upto[i], r, scale);
          for (const int rows : {16, 24, 32, 64}) {
            if (rows < most[i]) continue;
            for (const int buffers : {1, 2}) {
              for (const int group_warps : {1, 2}) {
                if (rows == 24 && group_warps == 1) continue;  // the 24-row block: on two warps a group only
                Run shaped = r;
                shaped.block_rows = rows;
                shaped.buffers = buffers;
                shaped.group_warps = group_warps;
                differ += differing(run(g, upto[i], shaped, scale).data(), picked.data(), picked.size());
                ++shapes;
              }
            }
          }
        }
        expect(differ == 0, "block rows 16 / 24 / 32 / 64, one or two tiles, a group on one or two warps: " + std::to_string(shapes) + " shapes == the launch's pick" + tag);
      }

      {  // a long piece (21 query tokens, 126 rows: the 128-row block) == the same tokens in pieces of at most 10 (the
         // 64-row block) and decoded one at a time; the 128-row block with one tile and, where it fits, two
        const Seq longp = random_seq(g, 2 * chunk + 333, 21, rng);
        const std::vector<uint16_t> whole = run(g, {&longp}, r, scale);
        size_t pieces = 0, decoded = 0, tiles = 0;
        for (int a = 0; a < 21; a += 10) {
          const Seq piece = part_of(g, longp, a, std::min(21, a + 10));
          const std::vector<uint16_t> out = run(g, {&piece}, r, scale);
          pieces += differing(out.data(), whole.data() + a * row, out.size());
        }
        for (int i = 0; i < 21; ++i) {
          const Seq d = decode_view(g, longp, i);
          const std::vector<uint16_t> out = run(g, {&d}, r, scale);
          decoded += differing(out.data(), whole.data() + i * row, out.size());
        }
        int smem = 0;
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        int shapes = 0;
        for (const int buffers : {1, 2}) {
          if (buffers == 2 && smem < 135168) continue;  // (the two-tile 128-row block: 132 KiB)
          Run shaped = r;
          shaped.block_rows = 128;
          shaped.buffers = buffers;
          tiles += differing(run(g, {&longp}, shaped, scale).data(), whole.data(), whole.size());
          ++shapes;
        }
        expect(pieces == 0 && decoded == 0 && tiles == 0, "a piece of 126 rows == in pieces of 10 tokens (" + std::to_string(pieces) + " codes differ), decoded alone (" +
                                                              std::to_string(decoded) + "), the 128-row block in " + std::to_string(shapes) + " tile counts (" +
                                                              std::to_string(tiles) + ")" + tag);
      }

      {  // the order the blocks take the chunks: the pieces of one long sequence (as a call cuts them), the batch of 6,
         // 42 sequences (the plan's numbering), sequences seen from a chunk on, batches of at most 12 and 30 rows (the
         // two-warp block; 40 sequences of the first); the launch's shape and every forced one
        const Seq longs = random_seq(g, 3 * chunk + 700, 63, rng);
        std::vector<Seq> cut;
        for (int a = 0; a < 63; a += 21) cut.push_back(part_of(g, longs, a, a + 21));
        std::vector<const Seq*> pieces, many;
        for (const Seq& piece : cut) pieces.push_back(&piece);
        for (int rep = 0; rep < 7; ++rep)
          for (const Seq& one : seqs) many.push_back(&one);
        std::vector<Seq> seen = seqs;
        const size_t key = static_cast<size_t>(g.kv_heads) * kD;
        for (int i : {0, 5}) {
          seen[i].first = chunk;
          std::fill(seen[i].k.begin(), seen[i].k.begin() + chunk * key, 0x7fc0);
          std::fill(seen[i].v.begin(), seen[i].v.begin() + chunk * key, 0x7fc0);
        }
        std::vector<const Seq*> windowed;
        for (const Seq& one : seen) windowed.push_back(&one);
        std::vector<const Seq*> small = {&seqs[0], &seqs[1], &seqs[2], &seqs[3]};
        std::vector<const Seq*> smaller;
        for (int rep = 0; rep < 20; ++rep) smaller.push_back(&seqs[1]), smaller.push_back(&seqs[2]);
        int smem = 0;
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        size_t differ = 0;
        int launches = 0;
        for (const std::vector<const Seq*>* b : {&pieces, &batch, &many, &windowed, &small, &smaller}) {
          int most = 0;
          for (const Seq* one : *b) most = std::max(most, one->n_q * g.group);
          Run in_sequence = r;
          in_sequence.chunk_order = 1;
          const std::vector<uint16_t> want = run(g, *b, in_sequence, scale);
          for (const int rows : {0, 16, 24, 32, 64, 128}) {
            if (rows != 0 && rows < most) continue;
            for (const int buffers : {1, 2}) {
              for (const int group_warps : {1, 2}) {
                if ((rows == 24 && group_warps == 1) || (rows > 32 && group_warps == 2) || (rows == 0 && (buffers != 1 || group_warps != 1))) continue;
                if (rows == 128 && buffers == 2 && smem < 135168) continue;
                for (const int order : {0, 2}) {  // (0: the launch's, sequence order)
                  Run shaped = r;
                  shaped.block_rows = rows;
                  shaped.buffers = rows ? buffers : 0;
                  shaped.group_warps = rows ? group_warps : 0;
                  shaped.chunk_order = order;
                  differ += differing(run(g, *b, shaped, scale).data(), want.data(), want.size());
                  ++launches;
                }
              }
            }
          }
        }
        expect(differ == 0, "order: a chunk of every sequence after another == sequence order, " + std::to_string(launches) + " launches (" + std::to_string(differ) +
                                " codes differ)" + tag);
      }

      if (chunk == 1024) {
        Run half = r;
        half.chunk = 512;
        const std::vector<uint16_t> c2 = run(g, batch, half, scale);
        std::printf("note  chunk 1024 vs 512: %zu of %zu codes differ (accumulation order)%s\n", differing(c2.data(), all.data(), all.size()),
                    all.size(), tag.c_str());
      }
    }
  }
}

void bench(int sequences, int len, int n_q, int chunk, int reps, int kv_heads, int group, int64_t bound, bool shared) {
  Geometry g;
  g.kv_heads = kv_heads;
  g.group = group;
  const int blocks_per = (len + g.block_size - 1) / g.block_size, physical = blocks_per * (shared ? 1 : sequences);
  const int64_t slot_stride = 2 * kD, head_stride = static_cast<int64_t>(g.block_size) * slot_stride, block_stride = g.kv_heads * head_stride;
  // one random block, copied to every physical block (timing only)
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<uint16_t> block(block_stride);
  for (auto& x : block) x = to_bf16(normal(rng));
  Device<uint16_t> cache(static_cast<size_t>(physical) * block_stride);
  for (int b = 0; b < physical; ++b) {
    check(cudaMemcpy(cache.p + static_cast<size_t>(b) * block_stride, block.data(), block_stride * 2, cudaMemcpyHostToDevice), "upload");
  }
  std::vector<int> order(physical);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<int32_t> table(order.begin(), order.end()), q_begin(sequences + 1), seq_len(sequences, len);
  for (int i = 0; i <= sequences; ++i) q_begin[i] = i * n_q;
  if (shared) {  // piece i of the sequence: its query tokens the keys up to its last one's, every piece's table the sequence's
    std::vector<int32_t> one = table;
    table.clear();
    for (int i = 0; i < sequences; ++i) {
      table.insert(table.end(), one.begin(), one.end());
      seq_len[i] = len - (sequences - 1 - i) * n_q;
    }
  }
  int64_t keys = 0;
  for (const int32_t n : seq_len) keys += n;
  std::vector<uint16_t> q(static_cast<size_t>(sequences) * n_q * g.q_heads() * kD);
  for (auto& x : q) x = to_bf16(normal(rng));
  Device<uint16_t> d_q(q), d_out(q.size());
  Device<int32_t> d_table(table), d_begin(q_begin), d_len(seq_len);
  flashrt_train::kernels::PagedAttention p;
  p.q = d_q.p;
  p.out = d_out.p;
  p.k = cache.p;
  p.v = cache.p + kD;
  p.block_stride = block_stride;
  p.head_stride = head_stride;
  p.slot_stride = slot_stride;
  p.block_table = d_table.p;
  p.q_begin = d_begin.p;
  p.seq_len = d_len.p;
  p.sequences = sequences;
  p.table_width = blocks_per;
  p.block_size = g.block_size;
  p.q_heads = g.q_heads();
  p.kv_heads = g.kv_heads;
  p.head_dim = kD;
  p.max_q = n_q;
  p.max_total_keys = bound ? bound : keys;
  p.chunk = chunk;
  p.scale = 1.0f / 16.0f;
  p.scratch_bytes = flashrt_train::kernels::paged_attention_scratch_bytes(sequences, g.kv_heads, g.group, n_q, p.max_total_keys, chunk);
  Device<uint8_t> scratch(static_cast<size_t>(p.scratch_bytes));
  p.scratch = scratch.p;
  // a second of launches first: a card coming out of idle can run its first hundreds of milliseconds at a lower clock
  // (an A800 at 1140 of 1410 MHz, no throttle reason given), and a point of a millisecond a launch is timed inside that
  const auto warm = std::chrono::steady_clock::now();
  for (int i = 0; i < 3 || std::chrono::steady_clock::now() - warm < std::chrono::seconds(1); ++i) {
    flashrt_train::kernels::paged_attention_bf16(p);
    check(cudaDeviceSynchronize(), "paged attention");
  }
  std::vector<double> ms;
  for (int i = 0; i < reps; ++i) {
    check(cudaDeviceSynchronize(), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    flashrt_train::kernels::paged_attention_bf16(p);
    check(cudaDeviceSynchronize(), "paged attention");
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  const double median = ms[ms.size() / 2];
  // the keys and values the sequences see (each piece's own, a shared cache counted once a piece), and the products'
  // operations: 4 * head_dim a (row, key) pair
  const double kv_gb = static_cast<double>(keys) * g.kv_heads * slot_stride * 2 / 1e9;
  const double tflops = static_cast<double>(keys) * g.kv_heads * n_q * g.group * 4.0 * kD / (median * 1e-3) / 1e12;
  std::printf("{\"sequences\": %d, \"len\": %d, \"query_tokens\": %d, \"rows\": %d, \"chunk\": %d, \"shared\": %d, \"kv_gb\": %.3f, \"ms_median\": %.3f, "
              "\"ms_min\": %.3f, \"ms_max\": %.3f, \"kv_gb_per_s\": %.0f, \"tflops\": %.1f, \"bound_keys\": %lld, \"scratch_mb\": %.1f}\n",
              sequences, len, n_q, n_q * g.group, chunk, shared ? 1 : 0, kv_gb, median, ms.front(), ms.back(), kv_gb / (median * 1e-3), tflops,
              static_cast<long long>(p.max_total_keys), p.scratch_bytes / 1e6);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 5 && std::string(argv[1]) == "bench") {
    bench(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), argc > 5 ? std::atoi(argv[5]) : 1024, argc > 6 ? std::atoi(argv[6]) : 20,
          argc > 7 ? std::atoi(argv[7]) : 2, argc > 8 ? std::atoi(argv[8]) : 6, argc > 9 ? std::atoll(argv[9]) : 0, argc > 10 && std::atoi(argv[10]) != 0);
    return 0;
  }
  checks();
  std::printf(failures ? "%d FAILED\n" : "all ok\n", failures);
  return failures ? 1 : 0;
}
