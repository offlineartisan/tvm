// SPDX-License-Identifier: Apache-2.0
// Direct C++ FFI parity & benchmark harness comparing unmodified TVM `builtin_fp16.h`
// against proved Rattle `base` and `opt` kernels in `libtvm_rattle.so`.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

#include "builtin_fp16.h"
#include "tvm_rattle.h"

namespace {

static inline double thread_cpu_us() {
  struct timespec ts {};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

static inline uint32_t tvm_fp16_to_f32_bits(uint16_t bits) {
  float f = __extendXfYf2__<uint16_t, uint16_t, 10, float, uint32_t, 23>(bits);
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

static inline uint8_t tvm_fp16_cmp_mask(uint16_t a, uint16_t b) {
  float fa = __extendXfYf2__<uint16_t, uint16_t, 10, float, uint32_t, 23>(a);
  float fb = __extendXfYf2__<uint16_t, uint16_t, 10, float, uint32_t, 23>(b);
  uint8_t m = 0;
  if (fa == fb) m |= 1u;
  if (fa != fb) m |= 2u;
  if (fa < fb) m |= 4u;
  if (fa > fb) m |= 8u;
  if (fa <= fb) m |= 16u;
  if (fa >= fb) m |= 32u;
  return m;
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
};

}  // namespace

int main(int argc, char** argv) {
  bool do_bench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);

  // 1. Exhaustive 2^16 decode check: TVM __extendXfYf2__ vs Rattle base
  for (uint32_t i = 0; i < 65536; ++i) {
    uint16_t b = static_cast<uint16_t>(i);
    uint32_t ref = tvm_fp16_to_f32_bits(b);
    uint32_t got = tvm_rattle_fp16_to_f32_bits_base(b);
    if (ref != got) {
      std::fprintf(stderr, "FAIL decode at 0x%04x: tvm=0x%08x rattle_base=0x%08x\n", i, ref, got);
      return 1;
    }
  }
  std::printf("PASS 1/4: Exhaustive 65,536 fp16->f32 bit-decode parity (TVM == rattle_base)\n");

  // 2. Dense special + strided Cartesian product of 512 x 512 = 262,144 pairs across all 6 ops
  std::vector<uint16_t> samples = {
      0x0000, 0x0001, 0x0002, 0x01FF, 0x0200, 0x03FE, 0x03FF, 0x0400, 0x0401, 0x3C00, 0x3C01,
      0x7BFE, 0x7BFF, 0x7C00, 0x7C01, 0x7DFF, 0x7E00, 0x7FFF, 0x8000, 0x8001, 0x8002, 0x81FF,
      0x8200, 0x83FE, 0x83FF, 0x8400, 0x8401, 0xBC00, 0xBC01, 0xFBFE, 0xFBFF, 0xFC00, 0xFC01,
      0xFDFF, 0xFE00, 0xFFFF};
  for (uint32_t b = 0; b < 65536 && samples.size() < 512; b += 137) {
    samples.push_back(static_cast<uint16_t>(b));
  }
  for (uint16_t a : samples) {
    for (uint16_t b : samples) {
      uint8_t m_tvm = tvm_fp16_cmp_mask(a, b);
      uint8_t m_base = tvm_rattle_fp16_cmp_mask_base(a, b);
      uint8_t m_opt = tvm_rattle_fp16_cmp_mask_opt(a, b);
      if (m_tvm != m_base || m_tvm != m_opt) {
        std::fprintf(stderr, "FAIL cmp at (0x%04x, 0x%04x): tvm=0x%02x base=0x%02x opt=0x%02x\n",
                     a, b, m_tvm, m_base, m_opt);
        return 1;
      }
    }
  }
  std::printf("PASS 2/4: %zu scalar fp16 pairs x 6 ops (TVM == rattle_base == rattle_opt)\n",
              samples.size() * samples.size());

  // 3. Batch SIMD + scalar-tail parity across edge lengths (with and without NaNs)
  const size_t lengths[] = {0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 255, 256, 4096, 4097};
  Rng rng(0xabcdef0123456789ULL);
  for (size_t n : lengths) {
    for (int with_nan = 0; with_nan <= 1; ++with_nan) {
      std::vector<uint16_t> a(n + 1), b(n + 1);
      for (size_t i = 0; i < n; ++i) {
        uint16_t va = static_cast<uint16_t>(rng.next());
        uint16_t vb = static_cast<uint16_t>(rng.next());
        if (!with_nan) {
          if ((va & 0x7FFFu) > 0x7C00u) va &= 0xFC00u;
          if ((vb & 0x7FFFu) > 0x7C00u) vb &= 0xFC00u;
        }
        a[i] = va;
        b[i] = vb;
      }
      if (with_nan && n > 0) a[n - 1] = 0x7E01;  // ensure NaN hits tail lane

      std::vector<uint8_t> lt_base(n + 1), lt_opt(n + 1);
      if (tvm_rattle_fp16_cmp_lt_batch_base(a.data(), n, b.data(), n, lt_base.data(), n) != 0 ||
          tvm_rattle_fp16_cmp_lt_batch_opt(a.data(), n, b.data(), n, lt_opt.data(), n) != 0 ||
          lt_base != lt_opt) {
        std::fprintf(stderr, "FAIL cmp_lt_batch n=%zu with_nan=%d\n", n, with_nan);
        return 1;
      }

      std::vector<int16_t> ok_base(n + 1), ok_opt(n + 1);
      int32_t nan_ok_b = tvm_rattle_fp16_ordered_keys_base(a.data(), n, ok_base.data(), n);
      int32_t nan_ok_o = tvm_rattle_fp16_ordered_keys_opt(a.data(), n, ok_opt.data(), n);
      if (nan_ok_b < 0 || nan_ok_b != nan_ok_o || ok_base != ok_opt) {
        std::fprintf(stderr, "FAIL ordered_keys_batch n=%zu with_nan=%d\n", n, with_nan);
        return 1;
      }

      for (uint8_t asc = 0; asc <= 1; ++asc) {
        std::vector<uint16_t> rk_base(n + 1), rk_opt(n + 1);
        int32_t nan_rk_b = tvm_rattle_fp16_radix_keys_base(a.data(), n, rk_base.data(), n, asc);
        int32_t nan_rk_o = tvm_rattle_fp16_radix_keys_opt(a.data(), n, rk_opt.data(), n, asc);
        if (nan_rk_b < 0 || nan_rk_b != nan_rk_o || rk_base != rk_opt) {
          std::fprintf(stderr, "FAIL radix_keys_batch n=%zu with_nan=%d asc=%u\n", n, with_nan, asc);
          return 1;
        }
      }
    }
  }
  std::printf("PASS 3/4: Batch SIMD+tail parity across 16 lengths (with/without NaNs, asc/desc)\n");

  // 4. Exhaustive 65,536-element batch parity for all 65,536 binary16 patterns
  {
    std::vector<uint16_t> all(65536), rev(65536);
    for (uint32_t i = 0; i < 65536; ++i) {
      all[i] = static_cast<uint16_t>(i);
      rev[i] = static_cast<uint16_t>(65535 - i);
    }
    std::vector<uint8_t> lt_b(65536), lt_o(65536);
    tvm_rattle_fp16_cmp_lt_batch_base(all.data(), 65536, rev.data(), 65536, lt_b.data(), 65536);
    tvm_rattle_fp16_cmp_lt_batch_opt(all.data(), 65536, rev.data(), 65536, lt_o.data(), 65536);
    if (lt_b != lt_o) {
      std::fprintf(stderr, "FAIL 65536-element cmp_lt batch parity\n");
      return 1;
    }
    std::printf("PASS 4/4: 65,536-element full binary16 domain batch parity\n");
  }

  if (do_bench) {
    const size_t N = 65536;
    const int rounds = 30;
    std::vector<uint16_t> a(N), b(N), rk(N);
    std::vector<uint8_t> out(N);
    for (size_t i = 0; i < N; ++i) {
      a[i] = static_cast<uint16_t>(rng.next()) & 0xFBFFu;
      b[i] = static_cast<uint16_t>(rng.next()) & 0xFBFFu;
    }
    std::vector<double> tb, to, rb, ro;
    for (int r = 0; r < rounds + 5; ++r) {
      double t0 = thread_cpu_us();
      tvm_rattle_fp16_cmp_lt_batch_base(a.data(), N, b.data(), N, out.data(), N);
      double t1 = thread_cpu_us();
      tvm_rattle_fp16_cmp_lt_batch_opt(a.data(), N, b.data(), N, out.data(), N);
      double t2 = thread_cpu_us();
      tvm_rattle_fp16_radix_keys_base(a.data(), N, rk.data(), N, 1);
      double t3 = thread_cpu_us();
      tvm_rattle_fp16_radix_keys_opt(a.data(), N, rk.data(), N, 1);
      double t4 = thread_cpu_us();
      if (r >= 5) {
        tb.push_back(t1 - t0);
        to.push_back(t2 - t1);
        rb.push_back(t3 - t2);
        ro.push_back(t4 - t3);
      }
    }
    std::sort(tb.begin(), tb.end());
    std::sort(to.begin(), to.end());
    std::sort(rb.begin(), rb.end());
    std::sort(ro.begin(), ro.end());
    double mb = tb[rounds / 2], mo = to[rounds / 2];
    double mrb = rb[rounds / 2], mro = ro[rounds / 2];
    std::printf("RATTLE_FFI cmp_lt_65536     base=%.2f us  opt=%.2f us (%.2fx)\n", mb, mo, mb / mo);
    std::printf("RATTLE_FFI radix_keys_65536 base=%.2f us  opt=%.2f us (%.2fx)\n", mrb, mro, mrb / mro);
  }
  return 0;
}
