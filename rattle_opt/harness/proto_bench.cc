// Interleaved multi-arm prototype benchmark for float16 sort / argsort / topk.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <utility>
#include <vector>

#include "builtin_fp16.h"

namespace {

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
  uint16_t next_fp16_normal() {
    while (true) {
      uint16_t b = static_cast<uint16_t>(next());
      uint16_t a = b & 0x7FFFu;
      if (a >= 0x0400u && a < 0x7C00u) return b;
    }
  }
};

static inline double thread_cpu_us() {
  struct timespec ts {};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

// --- Arm 0: Exact unmodified upstream float16 + function pointer comparator ---
struct Float16Base {
  uint16_t bits;
  float to_float() const {
    return __extendXfYf2__<uint16_t, uint16_t, 10, float, uint32_t, 23>(bits);
  }
  inline bool operator==(const Float16Base& rhs) const { return to_float() == rhs.to_float(); }
  inline bool operator<(const Float16Base& rhs) const { return to_float() < rhs.to_float(); }
  inline bool operator>(const Float16Base& rhs) const { return to_float() > rhs.to_float(); }
};

template <typename DType, bool stable = false>
bool CompareAscendFn(const std::pair<int64_t, DType>& lhs, const std::pair<int64_t, DType>& rhs) {
  if constexpr (stable) {
    if (lhs.second == rhs.second) return lhs.first < rhs.first;
  }
  return lhs.second < rhs.second;
}

template <typename DType, bool stable = false>
bool CompareDescendFn(const std::pair<int64_t, DType>& lhs, const std::pair<int64_t, DType>& rhs) {
  if constexpr (stable) {
    if (lhs.second == rhs.second) return lhs.first < rhs.first;
  }
  return lhs.second > rhs.second;
}

// --- Branchless IEEE-754 binary16 ordered integer key ---
static inline int16_t fp16_to_ordered_int(uint16_t b) {
  uint16_t mask = static_cast<uint16_t>(0u - (b >> 15));
  uint16_t mag = static_cast<uint16_t>(b & 0x7FFFu);
  return static_cast<int16_t>((mag ^ mask) - mask);
}

static inline uint16_t fp16_to_radix_key(uint16_t b, bool is_ascend) {
  uint16_t u = static_cast<uint16_t>(static_cast<uint16_t>(fp16_to_ordered_int(b)) + 0x8000u);
  return is_ascend ? u : static_cast<uint16_t>(0xFFFFu - u);
}

struct Float16Opt {
  uint16_t bits;
  static inline bool is_nan_bits(uint16_t b) { return (b & 0x7FFFu) > 0x7C00u; }

  inline bool operator==(const Float16Opt& rhs) const {
    return ((bits & 0x7FFFu) <= 0x7C00u) & ((rhs.bits & 0x7FFFu) <= 0x7C00u) &
           (fp16_to_ordered_int(bits) == fp16_to_ordered_int(rhs.bits));
  }
  inline bool operator<(const Float16Opt& rhs) const {
    return ((bits & 0x7FFFu) <= 0x7C00u) & ((rhs.bits & 0x7FFFu) <= 0x7C00u) &
           (fp16_to_ordered_int(bits) < fp16_to_ordered_int(rhs.bits));
  }
  inline bool operator>(const Float16Opt& rhs) const {
    return ((bits & 0x7FFFu) <= 0x7C00u) & ((rhs.bits & 0x7FFFu) <= 0x7C00u) &
           (fp16_to_ordered_int(bits) > fp16_to_ordered_int(rhs.bits));
  }
};

template <typename DType, bool stable = false>
struct CompareAscendOp {
  inline bool operator()(const std::pair<int64_t, DType>& lhs,
                         const std::pair<int64_t, DType>& rhs) const {
    if constexpr (stable) {
      if (lhs.second == rhs.second) return lhs.first < rhs.first;
    }
    return lhs.second < rhs.second;
  }
};

template <typename DType, bool stable = false>
struct CompareDescendOp {
  inline bool operator()(const std::pair<int64_t, DType>& lhs,
                         const std::pair<int64_t, DType>& rhs) const {
    if constexpr (stable) {
      if (lhs.second == rhs.second) return lhs.first < rhs.first;
    }
    return lhs.second > rhs.second;
  }
};

struct Float16Keyed {
  int64_t index;
  int16_t key;
  uint16_t bits;
};

struct Float16RadixEntry {
  int64_t index;
  uint16_t rkey;
  uint16_t bits;
};

__attribute__((noinline)) void run_sort_base(const uint16_t* in, uint16_t* out, int rows, int cols,
                                             bool asc) {
  auto data_ptr = reinterpret_cast<const Float16Base*>(in);
  auto out_ptr = reinterpret_cast<Float16Base*>(out);
  std::vector<std::pair<int64_t, Float16Base>> sorter;
  std::function<void(Float16Base*, size_t, const std::pair<int64_t, Float16Base>&)> ep =
      [](Float16Base* p, size_t idx, const std::pair<int64_t, Float16Base>& sp) {
        p[idx] = sp.second;
      };
  for (int i = 0; i < rows; ++i) {
    sorter.clear();
    int64_t base = int64_t(i) * cols;
    for (int64_t k = 0; k < cols; ++k) sorter.emplace_back(std::make_pair(k, data_ptr[base + k]));
    if (asc)
      std::stable_sort(sorter.begin(), sorter.end(), CompareAscendFn<Float16Base>);
    else
      std::stable_sort(sorter.begin(), sorter.end(), CompareDescendFn<Float16Base>);
    for (int64_t k = 0; k < cols; ++k) ep(out_ptr, base + k, sorter[k]);
  }
}

__attribute__((noinline)) void run_sort_opt1(const uint16_t* in, uint16_t* out, int rows, int cols,
                                             bool asc) {
  auto data_ptr = reinterpret_cast<const Float16Opt*>(in);
  auto out_ptr = reinterpret_cast<Float16Opt*>(out);
  std::vector<std::pair<int64_t, Float16Opt>> sorter;
  sorter.reserve(cols);
  for (int i = 0; i < rows; ++i) {
    sorter.clear();
    int64_t base = int64_t(i) * cols;
    for (int64_t k = 0; k < cols; ++k) sorter.emplace_back(k, data_ptr[base + k]);
    if (asc)
      std::stable_sort(sorter.begin(), sorter.end(), CompareAscendOp<Float16Opt>{});
    else
      std::stable_sort(sorter.begin(), sorter.end(), CompareDescendOp<Float16Opt>{});
    for (int64_t k = 0; k < cols; ++k) out_ptr[base + k] = sorter[k].second;
  }
}

__attribute__((noinline)) void run_sort_opt2(const uint16_t* in, uint16_t* out, int rows, int cols,
                                             bool asc) {
  std::vector<Float16Keyed> sorter;
  sorter.reserve(cols);
  for (int i = 0; i < rows; ++i) {
    sorter.clear();
    int64_t base = int64_t(i) * cols;
    uint16_t max_abs = 0;
    for (int64_t k = 0; k < cols; ++k) {
      uint16_t b = in[base + k];
      uint16_t mag = static_cast<uint16_t>(b & 0x7FFFu);
      max_abs = mag > max_abs ? mag : max_abs;
      sorter.push_back(Float16Keyed{k, fp16_to_ordered_int(b), b});
    }
    if (max_abs <= 0x7C00u) {
      if (asc) {
        std::stable_sort(sorter.begin(), sorter.end(),
                         [](const Float16Keyed& a, const Float16Keyed& b) { return a.key < b.key; });
      } else {
        std::stable_sort(sorter.begin(), sorter.end(),
                         [](const Float16Keyed& a, const Float16Keyed& b) { return a.key > b.key; });
      }
    } else {
      if (asc) {
        std::stable_sort(sorter.begin(), sorter.end(),
                         [](const Float16Keyed& a, const Float16Keyed& b) {
                           return Float16Opt{a.bits} < Float16Opt{b.bits};
                         });
      } else {
        std::stable_sort(sorter.begin(), sorter.end(),
                         [](const Float16Keyed& a, const Float16Keyed& b) {
                           return Float16Opt{a.bits} > Float16Opt{b.bits};
                         });
      }
    }
    for (int64_t k = 0; k < cols; ++k) out[base + k] = sorter[k].bits;
  }
}

__attribute__((noinline)) void run_sort_opt3_radix(const uint16_t* in, uint16_t* out, int rows,
                                                   int cols, bool asc) {
  std::vector<Float16RadixEntry> buf0(cols), buf1(cols);
  for (int i = 0; i < rows; ++i) {
    int64_t base = int64_t(i) * cols;
    uint32_t c0[256] = {};
    uint32_t c1[256] = {};
    uint16_t max_abs = 0;
    for (int64_t k = 0; k < cols; ++k) {
      uint16_t b = in[base + k];
      uint16_t mag = static_cast<uint16_t>(b & 0x7FFFu);
      max_abs = mag > max_abs ? mag : max_abs;
      uint16_t rk = fp16_to_radix_key(b, asc);
      buf0[k] = Float16RadixEntry{k, rk, b};
      c0[rk & 0xFFu]++;
      c1[rk >> 8]++;
    }
    if (max_abs <= 0x7C00u) {
      uint32_t sum0 = 0, sum1 = 0;
      for (int b = 0; b < 256; ++b) {
        uint32_t t0 = c0[b];
        c0[b] = sum0;
        sum0 += t0;
        uint32_t t1 = c1[b];
        c1[b] = sum1;
        sum1 += t1;
      }
      for (int64_t k = 0; k < cols; ++k) {
        buf1[c0[buf0[k].rkey & 0xFFu]++] = buf0[k];
      }
      for (int64_t k = 0; k < cols; ++k) {
        buf0[c1[buf1[k].rkey >> 8]++] = buf1[k];
      }
    } else {
      if (asc) {
        std::stable_sort(buf0.begin(), buf0.end(),
                         [](const Float16RadixEntry& a, const Float16RadixEntry& b) {
                           return Float16Opt{a.bits} < Float16Opt{b.bits};
                         });
      } else {
        std::stable_sort(buf0.begin(), buf0.end(),
                         [](const Float16RadixEntry& a, const Float16RadixEntry& b) {
                           return Float16Opt{a.bits} > Float16Opt{b.bits};
                         });
      }
    }
    for (int64_t k = 0; k < cols; ++k) out[base + k] = buf0[k].bits;
  }
}

__attribute__((noinline)) void run_topk_base(const uint16_t* in, uint16_t* vals, int64_t* idxs,
                                             int rows, int cols, int k_val) {
  auto data_ptr = reinterpret_cast<const Float16Base*>(in);
  auto values_ptr = reinterpret_cast<Float16Base*>(vals);
  std::vector<std::pair<int64_t, Float16Base>> heap;
  heap.reserve(k_val + 1);
  for (int i = 0; i < rows; ++i) {
    heap.clear();
    int64_t sb = int64_t(i) * cols;
    int64_t db = int64_t(i) * k_val;
    int idx = 0;
    for (; idx < k_val && idx < cols; ++idx) heap.emplace_back(std::make_pair(idx, data_ptr[sb + idx]));
    std::make_heap(heap.begin(), heap.end(), CompareDescendFn<Float16Base, true>);
    for (; idx < cols; ++idx) {
      std::pair<int64_t, Float16Base> cur{idx, data_ptr[sb + idx]};
      if (CompareDescendFn<Float16Base, true>(cur, heap[0])) {
        heap.push_back(cur);
        std::push_heap(heap.begin(), heap.end(), CompareDescendFn<Float16Base, true>);
        std::pop_heap(heap.begin(), heap.end(), CompareDescendFn<Float16Base, true>);
        heap.pop_back();
      }
    }
    std::stable_sort(heap.begin(), heap.end(), CompareDescendFn<Float16Base, true>);
    for (int kk = 0; kk < k_val; ++kk) {
      idxs[db + kk] = heap[kk].first;
      values_ptr[db + kk] = heap[kk].second;
    }
  }
}

__attribute__((noinline)) void run_topk_opt1(const uint16_t* in, uint16_t* vals, int64_t* idxs,
                                             int rows, int cols, int k_val) {
  auto data_ptr = reinterpret_cast<const Float16Opt*>(in);
  auto values_ptr = reinterpret_cast<Float16Opt*>(vals);
  std::vector<std::pair<int64_t, Float16Opt>> heap;
  heap.reserve(k_val + 1);
  CompareDescendOp<Float16Opt, true> cmp{};
  for (int i = 0; i < rows; ++i) {
    heap.clear();
    int64_t sb = int64_t(i) * cols;
    int64_t db = int64_t(i) * k_val;
    int idx = 0;
    for (; idx < k_val && idx < cols; ++idx) heap.emplace_back(idx, data_ptr[sb + idx]);
    std::make_heap(heap.begin(), heap.end(), cmp);
    for (; idx < cols; ++idx) {
      std::pair<int64_t, Float16Opt> cur{idx, data_ptr[sb + idx]};
      if (cmp(cur, heap[0])) {
        heap.push_back(cur);
        std::push_heap(heap.begin(), heap.end(), cmp);
        std::pop_heap(heap.begin(), heap.end(), cmp);
        heap.pop_back();
      }
    }
    std::stable_sort(heap.begin(), heap.end(), cmp);
    for (int kk = 0; kk < k_val; ++kk) {
      idxs[db + kk] = heap[kk].first;
      values_ptr[db + kk] = heap[kk].second;
    }
  }
}

__attribute__((noinline)) void run_topk_opt2(const uint16_t* in, uint16_t* vals, int64_t* idxs,
                                             int rows, int cols, int k_val) {
  std::vector<Float16Keyed> heap;
  heap.reserve(k_val + 1);
  auto cmp = [](const Float16Keyed& a, const Float16Keyed& b) {
    bool ok = ((a.bits & 0x7FFFu) <= 0x7C00u) & ((b.bits & 0x7FFFu) <= 0x7C00u);
    if (!ok) return false;
    if (a.key == b.key) return a.index < b.index;
    return a.key > b.key;
  };
  for (int i = 0; i < rows; ++i) {
    heap.clear();
    int64_t sb = int64_t(i) * cols;
    int64_t db = int64_t(i) * k_val;
    int idx = 0;
    for (; idx < k_val && idx < cols; ++idx) {
      uint16_t b = in[sb + idx];
      heap.push_back(Float16Keyed{idx, fp16_to_ordered_int(b), b});
    }
    std::make_heap(heap.begin(), heap.end(), cmp);
    int16_t top_key = heap[0].key;
    bool top_ok = (heap[0].bits & 0x7FFFu) <= 0x7C00u;
    for (; idx < cols; ++idx) {
      uint16_t b = in[sb + idx];
      int16_t key = fp16_to_ordered_int(b);
      if (top_ok && ((b & 0x7FFFu) <= 0x7C00u) && key > top_key) {
        heap.push_back(Float16Keyed{idx, key, b});
        std::push_heap(heap.begin(), heap.end(), cmp);
        std::pop_heap(heap.begin(), heap.end(), cmp);
        heap.pop_back();
        top_key = heap[0].key;
        top_ok = (heap[0].bits & 0x7FFFu) <= 0x7C00u;
      }
    }
    std::stable_sort(heap.begin(), heap.end(), cmp);
    for (int kk = 0; kk < k_val; ++kk) {
      idxs[db + kk] = heap[kk].index;
      vals[db + kk] = heap[kk].bits;
    }
  }
}

}  // namespace

int main() {
  const int rounds = 30;
  Rng rng(42);
  auto bench_sort = [&](const char* name, int rows, int cols, bool subnorm_heavy) {
    std::vector<uint16_t> in(rows * cols), o0(rows * cols), o1(rows * cols), o2(rows * cols),
        o3(rows * cols);
    for (size_t i = 0; i < in.size(); ++i) {
      if (subnorm_heavy && (i & 3) == 0) {
        uint16_t sub = static_cast<uint16_t>(1 + (rng.next() % 1023));
        if (rng.next() & 1) sub |= 0x8000u;
        in[i] = sub;
      } else {
        in[i] = rng.next_fp16_finite();
      }
    }
    run_sort_base(in.data(), o0.data(), rows, cols, true);
    run_sort_opt1(in.data(), o1.data(), rows, cols, true);
    run_sort_opt2(in.data(), o2.data(), rows, cols, true);
    run_sort_opt3_radix(in.data(), o3.data(), rows, cols, true);
    if (o0 != o1 || o0 != o2 || o0 != o3) {
      std::printf("SORT MISMATCH on %s!\n", name);
      std::exit(1);
    }
    std::vector<double> t0, t1, t2, t3;
    for (int r = 0; r < rounds + 5; ++r) {
      double a0 = thread_cpu_us();
      run_sort_base(in.data(), o0.data(), rows, cols, true);
      double b0 = thread_cpu_us();
      double a1 = thread_cpu_us();
      run_sort_opt1(in.data(), o1.data(), rows, cols, true);
      double b1 = thread_cpu_us();
      double a2 = thread_cpu_us();
      run_sort_opt2(in.data(), o2.data(), rows, cols, true);
      double b2 = thread_cpu_us();
      double a3 = thread_cpu_us();
      run_sort_opt3_radix(in.data(), o3.data(), rows, cols, true);
      double b3 = thread_cpu_us();
      if (r >= 5) {
        t0.push_back(b0 - a0);
        t1.push_back(b1 - a1);
        t2.push_back(b2 - a2);
        t3.push_back(b3 - a3);
      }
    }
    std::sort(t0.begin(), t0.end());
    std::sort(t1.begin(), t1.end());
    std::sort(t2.begin(), t2.end());
    std::sort(t3.begin(), t3.end());
    double m0 = t0[rounds / 2], m1 = t1[rounds / 2], m2 = t2[rounds / 2], m3 = t3[rounds / 2];
    std::printf("%-24s base=%7.1f  opt1=%7.1f (%5.2fx)  opt2=%7.1f (%5.2fx)  radix=%7.1f (%5.2fx)\n",
                name, m0, m1, m0 / m1, m2, m0 / m2, m3, m0 / m3);
  };

  bench_sort("sort_16x4096", 16, 4096, false);
  bench_sort("sort_256x256", 256, 256, false);
  bench_sort("sort_16x1024_subnorm", 16, 1024, true);
  bench_sort("sort_1024x32_small", 1024, 32, false);

  auto bench_topk = [&](const char* name, int rows, int cols, int k_val) {
    std::vector<uint16_t> in(rows * cols);
    for (auto& v : in) v = rng.next_fp16_normal();
    std::vector<uint16_t> v0(rows * k_val), v1(rows * k_val), v2(rows * k_val);
    std::vector<int64_t> i0(rows * k_val), i1(rows * k_val), i2(rows * k_val);
    run_topk_base(in.data(), v0.data(), i0.data(), rows, cols, k_val);
    run_topk_opt1(in.data(), v1.data(), i1.data(), rows, cols, k_val);
    run_topk_opt2(in.data(), v2.data(), i2.data(), rows, cols, k_val);
    if (v0 != v1 || i0 != i1 || v0 != v2 || i0 != i2) {
      std::printf("TOPK MISMATCH on %s!\n", name);
      std::exit(1);
    }
    std::vector<double> t0, t1, t2;
    for (int r = 0; r < rounds + 5; ++r) {
      double a0 = thread_cpu_us();
      run_topk_base(in.data(), v0.data(), i0.data(), rows, cols, k_val);
      double b0 = thread_cpu_us();
      double a1 = thread_cpu_us();
      run_topk_opt1(in.data(), v1.data(), i1.data(), rows, cols, k_val);
      double b1 = thread_cpu_us();
      double a2 = thread_cpu_us();
      run_topk_opt2(in.data(), v2.data(), i2.data(), rows, cols, k_val);
      double b2 = thread_cpu_us();
      if (r >= 5) {
        t0.push_back(b0 - a0);
        t1.push_back(b1 - a1);
        t2.push_back(b2 - a2);
      }
    }
    std::sort(t0.begin(), t0.end());
    std::sort(t1.begin(), t1.end());
    std::sort(t2.begin(), t2.end());
    double m0 = t0[rounds / 2], m1 = t1[rounds / 2], m2 = t2[rounds / 2];
    std::printf("%-24s base=%7.1f  opt1=%7.1f (%5.2fx)  opt2=%7.1f (%5.2fx)\n",
                name, m0, m1, m0 / m1, m2, m0 / m2);
  };

  bench_topk("topk_8x32000_k50", 8, 32000, 50);
  bench_topk("topk_64x1024_k32", 64, 1024, 32);
  return 0;
}
