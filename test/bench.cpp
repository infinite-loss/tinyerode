// Verifies and benchmarks the TinyErode kernels.
//
// This file is compiled once per SIMD level (see test/CMakeLists.txt), giving
// one executable per kernel. Each executable:
//
//  1. Checks the kernel against an independent, plain reference
//     implementation of the same model (test/reference/TinyErodeReference.h),
//     bit for bit.
//  2. Checks that the result does not depend on the number of threads
//     (bit for bit).
//  3. Prints a checksum of a fixed workload. All kernels must print the same
//     checksum: they are designed to be bit-identical (see --dump, used by
//     the test suite to compare kernels).
//  4. Benchmarks the kernel against the original implementation
//     (test/legacy/TinyErodeLegacy.h), single threaded and multithreaded.
//
// Usage: run_bench_<kernel> [--quick] [--dump PATH] [--steps N]
//                           [--sizes N,N,...]

#include <TinyErode.h>

#include "legacy/TinyErodeLegacy.h"
#include "reference/TinyErodeReference.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

const char*
KernelName()
{
  switch (TINYERODE_SIMD) {
    case TINYERODE_SIMD_PORTABLE:
#if defined(TINYERODE_PORTABLE_WIDTH) && (TINYERODE_PORTABLE_WIDTH == 1)
      return "scalar";
#else
      return "portable";
#endif
    case TINYERODE_SIMD_SSE2:
      return "sse2";
    case TINYERODE_SIMD_AVX2:
      return "avx2";
    case TINYERODE_SIMD_AVX512:
      return "avx512";
  }
  return "unknown";
}

bool
CpuSupportsKernel()
{
#if (defined(__GNUC__) || defined(__clang__)) &&                               \
  (defined(__x86_64__) || defined(__i386__))
  __builtin_cpu_init();
  if (TINYERODE_SIMD == TINYERODE_SIMD_AVX512)
    return __builtin_cpu_supports("avx512f");
  if (TINYERODE_SIMD == TINYERODE_SIMD_AVX2)
    return __builtin_cpu_supports("avx2");
#endif
  return true;
}

int
MaxThreads()
{
#ifdef _OPENMP
  return omp_get_num_procs();
#else
  return 1;
#endif
}

void
SetThreads(int n)
{
#ifdef _OPENMP
  omp_set_num_threads(n);
#else
  (void)n;
#endif
}

struct Workload
{
  int w = 256;
  int h = 256;
  float metersPerX = 1;
  float metersPerY = 1;
  float timeStep = 0.0125f;
  int steps = 64;
  int rainfalls = 1;
  bool terminate = true;
};

struct State
{
  std::vector<float> height;
  std::vector<float> water;
  std::vector<float> sediment;
  double secondsPerStep = 0;
};

/// Runs the workload through any implementation of the Simulation API.
template<typename Sim>
State
Run(const Workload& wl)
{
  const int w = wl.w;
  const int h = wl.h;

  State st;
  st.height.resize(size_t(w) * h);
  st.water.resize(size_t(w) * h);

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> noise(0, 1);
  const float pi = 3.14159265358979f;
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      st.height[size_t(y) * w + x] =
        std::sin((x + 0.5f) / w * pi) * std::sin((y + 0.5f) / h * pi) * 50.0f +
        noise(rng);

  std::vector<float>& heightMap = st.height;
  std::vector<float>& water = st.water;

  auto getHeight = [&heightMap, w](int x, int y) -> float {
    return heightMap[size_t(y) * w + x];
  };
  auto getWater = [&water, w](int x, int y) -> float {
    return water[size_t(y) * w + x];
  };
  auto addWater = [&water, w](int x, int y, float dw) -> float {
    float& c = water[size_t(y) * w + x];
    return c = std::max(0.0f, c + dw);
  };
  auto addHeight = [&heightMap, w](int x, int y, float dh) {
    heightMap[size_t(y) * w + x] += dh;
  };
  // Vary the constants spatially so that the callbacks are actually used.
  auto carry = [](int x, int) -> float { return 0.01f + 0.00001f * (x % 7); };
  auto deposition = [](int, int y) -> float { return 0.1f + 0.01f * (y % 3); };
  auto erosion = [](int, int) -> float { return 0.05f; };
  auto evaporation = [](int, int) -> float { return 0.05f; };

  double seconds = 0;

  for (int r = 0; r < wl.rainfalls; r++) {
    for (auto& v : water)
      v = 0.9f + 0.2f * noise(rng);

    Sim sim(w, h);
    sim.SetTimeStep(wl.timeStep);
    sim.SetMetersPerX(wl.metersPerX);
    sim.SetMetersPerY(wl.metersPerY);

    for (int i = 0; i < wl.steps; i++) {
      auto t0 = std::chrono::steady_clock::now();
      sim.ComputeFlowAndTilt(getHeight, getWater);
      sim.TransportWater(addWater);
      sim.TransportSediment(carry, deposition, erosion, addHeight);
      sim.Evaporate(addWater, evaporation);
      auto t1 = std::chrono::steady_clock::now();
      seconds += std::chrono::duration<double>(t1 - t0).count();
    }

    st.sediment = sim.GetSediment();

    if (wl.terminate)
      sim.TerminateRainfall(addHeight);
  }

  st.secondsPerStep = seconds / (double(wl.steps) * wl.rainfalls);
  return st;
}

float
MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b)
{
  if (a.size() != b.size())
    return INFINITY;
  float m = 0;
  for (size_t i = 0; i < a.size(); i++) {
    float d = std::fabs(a[i] - b[i]);
    if (!(d <= m)) // also catches NaN
      m = std::isnan(d) ? INFINITY : d;
  }
  return m;
}

bool
BitIdentical(const State& a, const State& b)
{
  auto same = [](const std::vector<float>& x, const std::vector<float>& y) {
    return (x.size() == y.size()) &&
           (std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0);
  };
  return same(a.height, b.height) && same(a.water, b.water) &&
         same(a.sediment, b.sediment);
}

uint64_t
Checksum(const State& s)
{
  uint64_t hash = 1469598103934665603ull;
  for (const auto* v : { &s.height, &s.water, &s.sediment }) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(v->data());
    for (size_t i = 0; i < v->size() * sizeof(float); i++) {
      hash ^= p[i];
      hash *= 1099511628211ull;
    }
  }
  return hash;
}

/// The workload used for the reference comparison and the checksum: odd
/// sizes (so every kernel runs its remainder loop) and non-square cells.
Workload
CheckWorkload(int steps)
{
  Workload wl;
  wl.w = 157;
  wl.h = 91;
  wl.metersPerX = 1.3f;
  wl.metersPerY = 0.9f;
  wl.steps = steps;
  wl.terminate = false;
  return wl;
}

int
Verify(const char* dumpPath)
{
  int failures = 0;

  std::printf("Correctness (%s kernel)\n", KernelName());

  // The reference evaluates every formula in the same order as the kernels,
  // so the results must match bit for bit, however many steps are run. (A
  // tolerance would not do: the model amplifies rounding differences, e.g. a
  // cell drying out one step earlier changes how much it erodes.)
  struct Case
  {
    const char* name;
    Workload wl;
  };
  std::vector<Case> cases;
  cases.push_back({ "157x91, 1 step", CheckWorkload(1) });
  cases.push_back({ "157x91, 256 steps", CheckWorkload(256) });
  {
    Workload wl = CheckWorkload(64);
    wl.rainfalls = 3;
    wl.terminate = true;
    cases.push_back({ "157x91, 3 rainfalls", wl });
  }
  {
    Workload wl = CheckWorkload(128);
    wl.w = 300;
    wl.h = 123;
    wl.metersPerX = 4.0f;
    wl.metersPerY = 2.5f;
    wl.timeStep = 0.1f;
    cases.push_back({ "300x123, dt 0.1", wl });
  }
  const int tiny[][2] = { { 1, 1 }, { 1, 37 }, { 37, 1 }, { 2, 2 }, { 17, 3 } };
  static char names[8][32];
  int n = 0;
  for (auto& t : tiny) {
    Workload wl = CheckWorkload(128);
    wl.w = t[0];
    wl.h = t[1];
    std::snprintf(names[n], sizeof(names[n]), "%dx%d, 128 steps", t[0], t[1]);
    cases.push_back({ names[n++], wl });
  }

  SetThreads(MaxThreads());
  for (const Case& c : cases) {
    State fast = Run<TinyErode::Simulation>(c.wl);
    State ref = Run<TinyErodeReference::Simulation>(c.wl);
    const bool ok = BitIdentical(fast, ref);
    failures += ok ? 0 : 1;
    std::printf("  vs reference, %-20s %s",
                c.name,
                ok ? "bit-identical, ok\n" : "");
    if (!ok)
      std::printf("max |dh| %.2e  |dw| %.2e  |ds| %.2e  FAIL\n",
                  MaxAbsDiff(fast.height, ref.height),
                  MaxAbsDiff(fast.water, ref.water),
                  MaxAbsDiff(fast.sediment, ref.sediment));
  }

  {
    Workload wl = CheckWorkload(64);
    wl.w = 1000;
    wl.h = 300;
    SetThreads(1);
    State one = Run<TinyErode::Simulation>(wl);
    SetThreads(MaxThreads());
    State many = Run<TinyErode::Simulation>(wl);
    const bool ok = BitIdentical(one, many);
    failures += ok ? 0 : 1;
    std::printf("  1 thread vs %d threads: %s\n",
                MaxThreads(),
                ok ? "bit-identical, ok" : "DIFFERENT, FAIL");
  }

  {
    State s = Run<TinyErode::Simulation>(CheckWorkload(256));
    std::printf("  checksum: %016llx (must match across kernels)\n",
                static_cast<unsigned long long>(Checksum(s)));
    if (dumpPath) {
      std::ofstream f(dumpPath, std::ios::binary);
      for (const auto* v : { &s.height, &s.water, &s.sediment })
        f.write(reinterpret_cast<const char*>(v->data()),
                std::streamsize(v->size() * sizeof(float)));
      if (!f) {
        std::fprintf(stderr, "failed to write '%s'\n", dumpPath);
        failures++;
      }
    }
  }

  return failures;
}

void
Benchmark(const std::vector<int>& sizes, int steps)
{
  const int maxThreads = MaxThreads();

  std::printf("\nPerformance (ms per step; %d steps; legacy = original "
              "implementation)\n",
              steps);
  std::printf(
    "  %-11s %8s | %10s %10s %8s | %10s %10s %8s\n",
    "size",
    "",
    "legacy 1t",
    std::string(KernelName()).append(" 1t").c_str(),
    "speedup",
    ("legacy " + std::to_string(maxThreads) + "t").c_str(),
    (std::string(KernelName()) + " " + std::to_string(maxThreads) + "t")
      .c_str(),
    "speedup");

  for (int n : sizes) {
    Workload wl;
    wl.w = n;
    wl.h = n;
    wl.metersPerX = wl.metersPerY = 500.0f / n;
    wl.steps = steps;

    // Warm up the thread pool and the caches.
    {
      Workload warm = wl;
      warm.steps = 2;
      SetThreads(maxThreads);
      Run<TinyErode::Simulation>(warm);
      Run<TinyErodeLegacy::Simulation>(warm);
    }

    double t[4];
    SetThreads(1);
    t[0] = Run<TinyErodeLegacy::Simulation>(wl).secondsPerStep;
    t[1] = Run<TinyErode::Simulation>(wl).secondsPerStep;
    SetThreads(maxThreads);
    t[2] = Run<TinyErodeLegacy::Simulation>(wl).secondsPerStep;
    t[3] = Run<TinyErode::Simulation>(wl).secondsPerStep;

    std::printf(
      "  %5dx%-5d %8s | %10.3f %10.3f %7.1fx | %10.3f %10.3f %7.1fx\n",
      n,
      n,
      "",
      t[0] * 1e3,
      t[1] * 1e3,
      t[0] / t[1],
      t[2] * 1e3,
      t[3] * 1e3,
      t[2] / t[3]);
  }
}

std::vector<int>
ParseSizes(const char* s)
{
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    out.push_back(std::atoi(item.c_str()));
  return out;
}

} // namespace

int
main(int argc, char** argv)
{
  bool quick = false;
  const char* dumpPath = nullptr;
  int steps = 32;
  std::vector<int> sizes{ 256, 512, 1024, 2048 };

  for (int i = 1; i < argc; i++) {
    if (std::strcmp(argv[i], "--quick") == 0) {
      quick = true;
    } else if ((std::strcmp(argv[i], "--dump") == 0) && (i + 1 < argc)) {
      dumpPath = argv[++i];
    } else if ((std::strcmp(argv[i], "--steps") == 0) && (i + 1 < argc)) {
      steps = std::atoi(argv[++i]);
    } else if ((std::strcmp(argv[i], "--sizes") == 0) && (i + 1 < argc)) {
      sizes = ParseSizes(argv[++i]);
    } else {
      std::fprintf(stderr,
                   "usage: %s [--quick] [--dump PATH] [--steps N] "
                   "[--sizes N,N,...]\n",
                   argv[0]);
      return EXIT_FAILURE;
    }
  }

  if (!CpuSupportsKernel()) {
    std::printf("CPU does not support the %s kernel, skipping.\n",
                KernelName());
    return 77; // CTest "skipped" (see SKIP_RETURN_CODE)
  }

  const int failures = Verify(dumpPath);

  if (!quick)
    Benchmark(sizes, steps);

  if (failures != 0) {
    std::printf("\n%d check(s) FAILED\n", failures);
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
