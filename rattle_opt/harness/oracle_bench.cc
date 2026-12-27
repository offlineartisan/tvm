// Oracle capture, exhaustive parity check, and pinned benchmark harness
// calling TVM's real packed functions in libtvm_runtime_extra.so.
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Deterministic SplitMix64 PRNG
struct Rng {
  uint64_t state;
  explicit Rng(uint64_t seed) : state(seed) {}
  uint64_t next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  uint16_t next_fp16_finite() {
    while (true) {
      uint16_t b = static_cast<uint16_t>(next());
      if ((b & 0x7FFFu) < 0x7C00u) return b;
    }
  }
  uint16_t next_fp16_non_nan() {
    while (true) {
      uint16_t b = static_cast<uint16_t>(next());
      if ((b & 0x7FFFu) <= 0x7C00u) return b;
    }
  }
  uint16_t next_fp16_normal() {
    while (true) {
      uint16_t b = static_cast<uint16_t>(next());
      uint16_t a = b & 0x7FFFu;
      if (a >= 0x0400u && a < 0x7C00u) return b;
    }
  }
};

// Minimal SHA-256 for golden oracle digests (FIPS 180-4)
struct Sha256 {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf[64]{};
  size_t buf_len = 0;
  uint64_t total_bits = 0;

  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void process_block(const uint8_t* p) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
        0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
        0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
        0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
        0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
        0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
             (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  void update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_bits += uint64_t(len) * 8;
    while (len > 0) {
      size_t take = std::min(len, 64 - buf_len);
      std::memcpy(buf + buf_len, p, take);
      buf_len += take;
      p += take;
      len -= take;
      if (buf_len == 64) {
        process_block(buf);
        buf_len = 0;
      }
    }
  }

  std::string hex() {
    uint8_t pad = 0x80;
    uint64_t bits = total_bits;
    update(&pad, 1);
    uint8_t z = 0;
    while (buf_len != 56) update(&z, 1);
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) len_be[7 - i] = static_cast<uint8_t>(bits >> (8 * i));
    update(len_be, 8);
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    out[64] = '\0';
    return std::string(out);
  }
};

DLTensor make_tensor(void* data, std::vector<int64_t>& shape, uint8_t code, uint8_t bits) {
  DLTensor t{};
  t.data = data;
  t.device = DLDevice{kDLCPU, 0};
  t.ndim = static_cast<int32_t>(shape.size());
  t.dtype = DLDataType{code, bits, 1};
  t.shape = shape.data();
  t.strides = nullptr;
  t.byte_offset = 0;
  return t;
}

static inline double thread_cpu_us() {
  struct timespec ts {};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

template <typename Fn>
std::pair<double, double> bench_median_us(Fn&& fn, int warmup, int rounds) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> cpu_times, wall_times;
  cpu_times.reserve(rounds);
  wall_times.reserve(rounds);
  for (int i = 0; i < rounds; ++i) {
    auto w0 = std::chrono::steady_clock::now();
    double c0 = thread_cpu_us();
    fn();
    double c1 = thread_cpu_us();
    auto w1 = std::chrono::steady_clock::now();
    cpu_times.push_back(c1 - c0);
    wall_times.push_back(std::chrono::duration<double, std::micro>(w1 - w0).count());
  }
  std::sort(cpu_times.begin(), cpu_times.end());
  std::sort(wall_times.begin(), wall_times.end());
  return {cpu_times[rounds / 2], wall_times[rounds / 2]};
}

void run_oracle(const std::string& dump_path, const std::string& compare_path) {
  auto fn_sort = tvm::ffi::Function::GetGlobal("tvm.contrib.sort.sort").value();
  auto fn_argsort = tvm::ffi::Function::GetGlobal("tvm.contrib.sort.argsort").value();
  auto fn_topk = tvm::ffi::Function::GetGlobal("tvm.contrib.sort.topk").value();

  std::vector<uint8_t> raw_outputs;
  auto record = [&](const char* name, const void* ptr, size_t nbytes) {
    Sha256 sha;
    sha.update(ptr, nbytes);
    std::printf("ORACLE %-36s bytes=%-8zu sha256=%s\n", name, nbytes, sha.hex().c_str());
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    raw_outputs.insert(raw_outputs.end(), p, p + nbytes);
  };

  // Case 1: Special binary16 values + duplicates + signed zeros (stability check)
  {
    std::vector<uint16_t> in = {
        0x7C00, 0x0000, 0x8000, 0xFC00, 0x0001, 0x8001, 0x03FF, 0x83FF,
        0x0400, 0x8400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x8000, 0x0000,
        0x3C00, 0xBC00, 0x0000, 0x8000, 0x0001, 0x0001, 0x7C00, 0xFC00,
    };
    std::vector<int64_t> shape = {static_cast<int64_t>(in.size())};
    std::vector<uint16_t> out_s(in.size());
    std::vector<int64_t> out_a(in.size());
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_os = make_tensor(out_s.data(), shape, kDLFloat, 16);
    auto t_oa = make_tensor(out_a.data(), shape, kDLInt, 64);

    fn_sort(&t_in, &t_os, int32_t(0), true);
    record("special_sort_asc", out_s.data(), out_s.size() * 2);
    fn_sort(&t_in, &t_os, int32_t(0), false);
    record("special_sort_desc", out_s.data(), out_s.size() * 2);

    fn_argsort(&t_in, &t_oa, int32_t(0), true);
    record("special_argsort_asc", out_a.data(), out_a.size() * 8);
    fn_argsort(&t_in, &t_oa, int32_t(0), false);
    record("special_argsort_desc", out_a.data(), out_a.size() * 8);

    std::vector<int64_t> kshape = {8};
    std::vector<uint16_t> tk_v(8);
    std::vector<int32_t> tk_i(8);
    auto t_kv = make_tensor(tk_v.data(), kshape, kDLFloat, 16);
    auto t_ki = make_tensor(tk_i.data(), kshape, kDLInt, 32);
    fn_topk(&t_in, &t_kv, &t_ki, int32_t(8), int32_t(0), std::string("both"), true);
    record("special_topk8_asc_val", tk_v.data(), tk_v.size() * 2);
    record("special_topk8_asc_idx", tk_i.data(), tk_i.size() * 4);
    fn_topk(&t_in, &t_kv, &t_ki, int32_t(8), int32_t(0), std::string("both"), false);
    record("special_topk8_desc_val", tk_v.data(), tk_v.size() * 2);
    record("special_topk8_desc_idx", tk_i.data(), tk_i.size() * 4);
  }

  // Case 2: All 63,488 non-NaN binary16 values in deterministic shuffled order
  {
    std::vector<uint16_t> all_non_nan;
    all_non_nan.reserve(63488);
    for (uint32_t b = 0; b < 65536; ++b) {
      if ((b & 0x7FFFu) <= 0x7C00u) all_non_nan.push_back(static_cast<uint16_t>(b));
    }
    Rng rng(0x123456789abcdef0ULL);
    for (size_t i = all_non_nan.size() - 1; i > 0; --i) {
      size_t j = rng.next() % (i + 1);
      std::swap(all_non_nan[i], all_non_nan[j]);
    }
    std::vector<int64_t> shape = {static_cast<int64_t>(all_non_nan.size())};
    std::vector<uint16_t> out_s(all_non_nan.size());
    std::vector<int32_t> out_a(all_non_nan.size());
    auto t_in = make_tensor(all_non_nan.data(), shape, kDLFloat, 16);
    auto t_os = make_tensor(out_s.data(), shape, kDLFloat, 16);
    auto t_oa = make_tensor(out_a.data(), shape, kDLInt, 32);

    fn_sort(&t_in, &t_os, int32_t(0), true);
    record("all63488_sort_asc", out_s.data(), out_s.size() * 2);
    fn_argsort(&t_in, &t_oa, int32_t(0), false);
    record("all63488_argsort_desc", out_a.data(), out_a.size() * 4);

    std::vector<int64_t> kshape = {64};
    std::vector<uint16_t> tk_v(64);
    std::vector<int64_t> tk_i(64);
    auto t_kv = make_tensor(tk_v.data(), kshape, kDLFloat, 16);
    auto t_ki = make_tensor(tk_i.data(), kshape, kDLInt, 64);
    fn_topk(&t_in, &t_kv, &t_ki, int32_t(64), int32_t(0), std::string("both"), false);
    record("all63488_topk64_desc_val", tk_v.data(), tk_v.size() * 2);
    record("all63488_topk64_desc_idx", tk_i.data(), tk_i.size() * 8);
  }

  // Case 3: Inputs containing quiet & signaling NaNs (exact compatibility check)
  {
    std::vector<uint16_t> nan_in = {
        0x3C00, 0x7E00, 0xBC00, 0x7C01, 0x0000, 0xFE00, 0x8000, 0xFC01,
        0x7FFF, 0xFFFF, 0x7C00, 0xFC00, 0x0001, 0x8001, 0x4000, 0xC000,
    };
    std::vector<int64_t> shape = {static_cast<int64_t>(nan_in.size())};
    std::vector<uint16_t> out_s(nan_in.size());
    std::vector<int32_t> out_a(nan_in.size());
    auto t_in = make_tensor(nan_in.data(), shape, kDLFloat, 16);
    auto t_os = make_tensor(out_s.data(), shape, kDLFloat, 16);
    auto t_oa = make_tensor(out_a.data(), shape, kDLInt, 32);

    fn_sort(&t_in, &t_os, int32_t(0), true);
    record("nan_sort_asc", out_s.data(), out_s.size() * 2);
    fn_sort(&t_in, &t_os, int32_t(0), false);
    record("nan_sort_desc", out_s.data(), out_s.size() * 2);
    fn_argsort(&t_in, &t_oa, int32_t(0), true);
    record("nan_argsort_asc", out_a.data(), out_a.size() * 4);

    std::vector<int64_t> kshape = {5};
    std::vector<uint16_t> tk_v(5);
    std::vector<int32_t> tk_i(5);
    auto t_kv = make_tensor(tk_v.data(), kshape, kDLFloat, 16);
    auto t_ki = make_tensor(tk_i.data(), kshape, kDLInt, 32);
    fn_topk(&t_in, &t_kv, &t_ki, int32_t(5), int32_t(0), std::string("both"), false);
    record("nan_topk5_desc_val", tk_v.data(), tk_v.size() * 2);
    record("nan_topk5_desc_idx", tk_i.data(), tk_i.size() * 4);
  }

  // Case 4: 3D tensor strided along axis 1 (4, 64, 16)
  {
    Rng rng(0xfeedfacecafebeefULL);
    std::vector<uint16_t> in(4 * 64 * 16);
    for (auto& v : in) v = rng.next_fp16_non_nan();
    std::vector<int64_t> shape = {4, 64, 16};
    std::vector<uint16_t> out_s(in.size());
    std::vector<int32_t> out_a(in.size());
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_os = make_tensor(out_s.data(), shape, kDLFloat, 16);
    auto t_oa = make_tensor(out_a.data(), shape, kDLInt, 32);

    fn_sort(&t_in, &t_os, int32_t(1), true);
    record("3d_axis1_sort_asc", out_s.data(), out_s.size() * 2);
    fn_argsort(&t_in, &t_oa, int32_t(1), false);
    record("3d_axis1_argsort_desc", out_a.data(), out_a.size() * 4);

    std::vector<int64_t> kshape = {4, 10, 16};
    std::vector<uint16_t> tk_v(4 * 10 * 16);
    std::vector<int64_t> tk_i(4 * 10 * 16);
    auto t_kv = make_tensor(tk_v.data(), kshape, kDLFloat, 16);
    auto t_ki = make_tensor(tk_i.data(), kshape, kDLInt, 64);
    fn_topk(&t_in, &t_kv, &t_ki, int32_t(10), int32_t(1), std::string("both"), false);
    record("3d_axis1_topk10_desc_val", tk_v.data(), tk_v.size() * 2);
    record("3d_axis1_topk10_desc_idx", tk_i.data(), tk_i.size() * 8);
  }

  Sha256 total;
  total.update(raw_outputs.data(), raw_outputs.size());
  std::printf("ORACLE_TOTAL bytes=%zu sha256=%s\n", raw_outputs.size(), total.hex().c_str());

  if (!dump_path.empty()) {
    std::ofstream ofs(dump_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(raw_outputs.data()), raw_outputs.size());
  }
  if (!compare_path.empty()) {
    std::ifstream ifs(compare_path, std::ios::binary);
    std::vector<uint8_t> ref((std::istreambuf_iterator<char>(ifs)), {});
    if (ref.size() != raw_outputs.size()) {
      std::fprintf(stderr, "COMPARE FAIL: size mismatch ref=%zu got=%zu\n", ref.size(),
                   raw_outputs.size());
      std::exit(1);
    }
    size_t diffs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      if (ref[i] != raw_outputs[i]) diffs++;
    }
    std::printf("ORACLE_COMPARE diff_bytes=%zu / %zu\n", diffs, ref.size());
    if (diffs != 0) std::exit(1);
  }
}

void run_bench(int rounds) {
  auto fn_sort = tvm::ffi::Function::GetGlobal("tvm.contrib.sort.sort").value();
  auto fn_argsort = tvm::ffi::Function::GetGlobal("tvm.contrib.sort.argsort").value();
  auto fn_topk = tvm::ffi::Function::GetGlobal("tvm.contrib.sort.topk").value();

  // 1. sort fp16 (16, 4096) normals + subnormals
  {
    Rng rng(1001);
    std::vector<uint16_t> in(16 * 4096), out(16 * 4096);
    for (auto& v : in) v = rng.next_fp16_finite();
    std::vector<int64_t> shape = {16, 4096};
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_out = make_tensor(out.data(), shape, kDLFloat, 16);
    auto [cmed, wmed] = bench_median_us([&]() { fn_sort(&t_in, &t_out, int32_t(1), true); }, 5, rounds);
    std::printf("BENCH sort_fp16_16x4096_asc       cpu_median=%.2f us  wall_median=%.2f us\n", cmed, wmed);
  }

  // 2. sort fp16 (16, 4096) normals-only (no subnormals)
  {
    Rng rng(1002);
    std::vector<uint16_t> in(16 * 4096), out(16 * 4096);
    for (auto& v : in) v = rng.next_fp16_normal();
    std::vector<int64_t> shape = {16, 4096};
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_out = make_tensor(out.data(), shape, kDLFloat, 16);
    auto [cmed, wmed] = bench_median_us([&]() { fn_sort(&t_in, &t_out, int32_t(1), false); }, 5, rounds);
    std::printf("BENCH sort_fp16_16x4096_norm_desc cpu_median=%.2f us  wall_median=%.2f us\n", cmed, wmed);
  }

  // 3. sort fp16 subnormal-heavy (16, 1024) 25% subnormals
  {
    Rng rng(1003);
    std::vector<uint16_t> in(16 * 1024), out(16 * 1024);
    for (size_t i = 0; i < in.size(); ++i) {
      if ((i & 3) == 0) {
        uint16_t sub = static_cast<uint16_t>(1 + (rng.next() % 1023));
        if (rng.next() & 1) sub |= 0x8000u;
        in[i] = sub;
      } else {
        in[i] = rng.next_fp16_normal();
      }
    }
    std::vector<int64_t> shape = {16, 1024};
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_out = make_tensor(out.data(), shape, kDLFloat, 16);
    auto [cmed, wmed] = bench_median_us([&]() { fn_sort(&t_in, &t_out, int32_t(1), true); }, 5, rounds);
    std::printf("BENCH sort_fp16_16x1024_subnorm   cpu_median=%.2f us  wall_median=%.2f us\n", cmed, wmed);
  }

  // 4. argsort fp16 (16, 4096) -> int64
  {
    Rng rng(1004);
    std::vector<uint16_t> in(16 * 4096);
    std::vector<int64_t> out(16 * 4096);
    for (auto& v : in) v = rng.next_fp16_finite();
    std::vector<int64_t> shape = {16, 4096};
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_out = make_tensor(out.data(), shape, kDLInt, 64);
    auto [cmed, wmed] =
        bench_median_us([&]() { fn_argsort(&t_in, &t_out, int32_t(1), false); }, 5, rounds);
    std::printf("BENCH argsort_fp16_16x4096_desc   cpu_median=%.2f us  wall_median=%.2f us\n", cmed, wmed);
  }

  // 5. topk fp16 LLM vocab (8, 32000), k=50, descend
  {
    Rng rng(1005);
    std::vector<uint16_t> in(8 * 32000);
    for (auto& v : in) v = rng.next_fp16_normal();
    std::vector<int64_t> shape = {8, 32000};
    std::vector<int64_t> kshape = {8, 50};
    std::vector<uint16_t> vals(8 * 50);
    std::vector<int64_t> idxs(8 * 50);
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_v = make_tensor(vals.data(), kshape, kDLFloat, 16);
    auto t_i = make_tensor(idxs.data(), kshape, kDLInt, 64);
    auto [cmed, wmed] = bench_median_us(
        [&]() { fn_topk(&t_in, &t_v, &t_i, int32_t(50), int32_t(1), std::string("both"), false); },
        5, rounds);
    std::printf("BENCH topk_fp16_8x32000_k50_desc  cpu_median=%.2f us  wall_median=%.2f us\n", cmed, wmed);
  }

  // 6. topk fp16 (64, 1024), k=32, descend
  {
    Rng rng(1006);
    std::vector<uint16_t> in(64 * 1024);
    for (auto& v : in) v = rng.next_fp16_finite();
    std::vector<int64_t> shape = {64, 1024};
    std::vector<int64_t> kshape = {64, 32};
    std::vector<uint16_t> vals(64 * 32);
    std::vector<int64_t> idxs(64 * 32);
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_v = make_tensor(vals.data(), kshape, kDLFloat, 16);
    auto t_i = make_tensor(idxs.data(), kshape, kDLInt, 64);
    auto [cmed, wmed] = bench_median_us(
        [&]() { fn_topk(&t_in, &t_v, &t_i, int32_t(32), int32_t(1), std::string("both"), false); },
        5, rounds);
    std::printf("BENCH topk_fp16_64x1024_k32_desc cpu_median=%.2f us  wall_median=%.2f us\n", cmed, wmed);
  }

  // 7. sort fp16 small slices (256, 256)
  {
    Rng rng(1007);
    std::vector<uint16_t> in(256 * 256), out(256 * 256);
    for (auto& v : in) v = rng.next_fp16_finite();
    std::vector<int64_t> shape = {256, 256};
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 16);
    auto t_out = make_tensor(out.data(), shape, kDLFloat, 16);
    auto [cmed, wmed] = bench_median_us([&]() { fn_sort(&t_in, &t_out, int32_t(1), true); }, 5, rounds);
    std::printf("BENCH sort_fp16_256x256_asc       cpu_median=%.2f us  wall_median=%.2f us\n", cmed, wmed);
  }

  // 8. Control: sort fp32 (16, 4096)
  {
    Rng rng(1008);
    std::vector<float> in(16 * 4096), out(16 * 4096);
    for (auto& v : in) v = static_cast<float>(static_cast<int32_t>(rng.next() & 0xFFFF) - 32768) * 0.01f;
    std::vector<int64_t> shape = {16, 4096};
    auto t_in = make_tensor(in.data(), shape, kDLFloat, 32);
    auto t_out = make_tensor(out.data(), shape, kDLFloat, 32);
    auto [cmed, wmed] = bench_median_us([&]() { fn_sort(&t_in, &t_out, int32_t(1), true); }, 5, rounds);
    std::printf("BENCH sort_fp32_16x4096_ctrl      cpu_median=%.2f us  wall_median=%.2f us\n", cmed, wmed);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string dump_path, compare_path;
  bool do_bench = false;
  int rounds = 25;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--dump" && i + 1 < argc) {
      dump_path = argv[++i];
    } else if (arg == "--compare" && i + 1 < argc) {
      compare_path = argv[++i];
    } else if (arg == "--bench") {
      do_bench = true;
    } else if (arg == "--rounds" && i + 1 < argc) {
      rounds = std::atoi(argv[++i]);
    }
  }
  run_oracle(dump_path, compare_path);
  if (do_bench) {
    run_bench(rounds);
  }
  return 0;
}
