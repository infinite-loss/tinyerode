// Stability and performance harness for TinyErode.
//
// Runs a set of scenarios through the public API only, so the same file can be
// compiled against any version of TinyErode.h. Each scenario reports whether
// the simulation stayed finite and bounded, and how well it conserved
// material (terrain + suspended sediment).
//
// Usage:
//   run_stress              run all stability scenarios (exit code != 0 on
//                           failure)
//   run_stress --bench N    benchmark an N x N grid
//   run_stress --dump PATH  write the final height map of the "reference"
//                           scenario as raw floats (used to compare kernels)

#include <TinyErode.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

struct Params
{
  const char* name = "";
  int w = 256;
  int h = 256;
  float metersPerX = 1;
  float metersPerY = 1;
  float timeStep = 0.0125f;
  float minTilt = 0.01f;
  float kC = 0.01f;
  float kD = 0.01f;
  float kE = 0.005f;
  float kEvap = 0.1f;
  float rainMin = 0.95f;
  float rainMax = 1.05f;
  int rainfalls = 2;
  int steps = 512;
  // 0 = smooth hill + noise, 1 = random cliffs, 2 = pure white noise
  int terrain = 0;
  float heightRange = 50;
};

struct Result
{
  bool finite = true;
  float minH = 0;
  float maxH = 0;
  float initMinH = 0;
  float initMaxH = 0;
  double massDrift = 0; // (final - initial material) / (cells * range)
  double seconds = 0;
  int steps = 0;
};

void
GenTerrain(const Params& p, std::vector<float>& height, std::mt19937& rng)
{
  const int w = p.w;
  const int h = p.h;
  height.assign(size_t(w) * h, 0.0f);
  std::uniform_real_distribution<float> noise(0, 1);
  const float pi = 3.14159265358979f;

  if (p.terrain == 0) {
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        float u = (x + 0.5f) / w;
        float v = (y + 0.5f) / h;
        height[size_t(y) * w + x] =
          std::sin(u * pi) * std::sin(v * pi) * p.heightRange +
          noise(rng) * 0.02f * p.heightRange;
      }
  } else if (p.terrain == 1) {
    // Blocky plateaus with sharp cliffs between them.
    const int block = 8;
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        unsigned seed =
          unsigned((x / block) * 73856093u) ^ unsigned((y / block) * 19349663u);
        std::minstd_rand r(seed + 1);
        height[size_t(y) * w + x] =
          (float(r() % 1000) / 1000.0f) * p.heightRange;
      }
  } else {
    for (auto& v : height)
      v = noise(rng) * p.heightRange;
  }
}

Result
RunScenario(const Params& p, std::vector<float>* finalHeight = nullptr)
{
  const int w = p.w;
  const int h = p.h;

  std::seed_seq seed{ 1234, 42, 4321 };
  std::mt19937 rng(seed);

  std::vector<float> heightMap;
  GenTerrain(p, heightMap, rng);
  std::vector<float> water(size_t(w) * h, 0.0f);

  Result r;
  r.initMinH = *std::min_element(heightMap.begin(), heightMap.end());
  r.initMaxH = *std::max_element(heightMap.begin(), heightMap.end());

  double initMass = 0;
  for (float v : heightMap)
    initMass += v;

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
  const float kC = p.kC, kD = p.kD, kE = p.kE, kEvap = p.kEvap;
  auto carry = [kC](int, int) -> float { return kC; };
  auto depo = [kD](int, int) -> float { return kD; };
  auto eros = [kE](int, int) -> float { return kE; };
  auto evap = [kEvap](int, int) -> float { return kEvap; };

  std::uniform_real_distribution<float> rainDist(p.rainMin, p.rainMax);

  double lastSedimentSum = 0;

  for (int i = 0; i < p.rainfalls; i++) {
    TinyErode::Simulation sim(w, h);
    sim.SetTimeStep(p.timeStep);
    sim.SetMetersPerX(p.metersPerX);
    sim.SetMetersPerY(p.metersPerY);
    sim.SetMinTilt(p.minTilt);

    for (auto& v : water)
      v = rainDist(rng);

    for (int j = 0; j < p.steps; j++) {
      auto t0 = std::chrono::steady_clock::now();
      sim.ComputeFlowAndTilt(getHeight, getWater);
      sim.TransportWater(addWater);
      sim.TransportSediment(carry, depo, eros, addHeight);
      sim.Evaporate(addWater, evap);
      auto t1 = std::chrono::steady_clock::now();
      r.seconds += std::chrono::duration<double>(t1 - t0).count();
      r.steps++;
    }

    lastSedimentSum = 0;
    for (float s : sim.GetSediment())
      lastSedimentSum += s;

    sim.TerminateRainfall(addHeight);
  }
  (void)lastSedimentSum;

  double finalMass = 0;
  r.minH = std::numeric_limits<float>::max();
  r.maxH = -std::numeric_limits<float>::max();
  for (float v : heightMap) {
    if (!std::isfinite(v))
      r.finite = false;
    finalMass += v;
    r.minH = std::min(r.minH, v);
    r.maxH = std::max(r.maxH, v);
  }
  for (float v : water)
    if (!std::isfinite(v))
      r.finite = false;

  const double range = std::max(1e-6f, r.initMaxH - r.initMinH);
  r.massDrift = (finalMass - initMass) / (double(w) * h * range);

  if (finalHeight)
    *finalHeight = heightMap;

  return r;
}

std::vector<Params>
Scenarios()
{
  std::vector<Params> list;

  Params p;

  // Mirrors test/main.cpp defaults (500 m terrain, ~1 m cells).
  p.name = "test-defaults";
  list.push_back(p);

  // Mirrors example/main.cpp (larger time step, ~2 m cells).
  p = Params();
  p.name = "example";
  p.metersPerX = p.metersPerY = 1000.0f / 256.0f;
  p.timeStep = 0.1f;
  p.kC = 0.01f;
  p.kD = 0.1f;
  p.kE = 0.1f;
  p.kEvap = 0.01f;
  p.rainMin = 0.1f;
  p.rainMax = 0.2f;
  list.push_back(p);

  // Sharp cliffs: very large gradients.
  p = Params();
  p.name = "cliffs";
  p.terrain = 1;
  p.heightRange = 100;
  list.push_back(p);

  // White noise terrain, aggressive erosion.
  p = Params();
  p.name = "noise-aggressive";
  p.terrain = 2;
  p.kE = 0.5f;
  p.kD = 0.5f;
  p.kC = 0.1f;
  list.push_back(p);

  // Very shallow water: velocities computed from tiny depths.
  p = Params();
  p.name = "thin-water";
  p.rainMin = 0.0005f;
  p.rainMax = 0.003f;
  p.kEvap = 0.01f;
  p.kE = 0.3f;
  p.kC = 0.05f;
  list.push_back(p);

  // Large time step.
  p = Params();
  p.name = "big-timestep";
  p.timeStep = 0.2f;
  p.kE = 0.2f;
  p.kD = 0.2f;
  list.push_back(p);

  // Small cells (high resolution of a small area).
  p = Params();
  p.name = "small-cells";
  p.metersPerX = p.metersPerY = 0.05f;
  p.heightRange = 5;
  list.push_back(p);

  // Non-square cells.
  p = Params();
  p.name = "non-square";
  p.w = 300;
  p.h = 123;
  p.metersPerX = 0.5f;
  p.metersPerY = 3.0f;
  list.push_back(p);

  // Degenerate sizes.
  const int sizes[][2] = { { 1, 1 },  { 1, 37 }, { 37, 1 }, { 2, 2 },
                           { 3, 17 }, { 17, 3 }, { 33, 65 } };
  static char names[16][32];
  int k = 0;
  for (auto& s : sizes) {
    p = Params();
    std::snprintf(names[k], sizeof(names[k]), "size-%dx%d", s[0], s[1]);
    p.name = names[k++];
    p.w = s[0];
    p.h = s[1];
    p.steps = 256;
    list.push_back(p);
  }

  return list;
}

Params
ReferenceScenario()
{
  Params p;
  p.name = "reference";
  p.w = 157; // deliberately not a multiple of any vector width
  p.h = 91;
  p.metersPerX = 1.3f;
  p.metersPerY = 0.9f;
  p.rainfalls = 2;
  p.steps = 128;
  return p;
}

int
RunStability()
{
  int failures = 0;
  std::printf("%-18s %8s %10s %10s %10s %10s %11s %s\n",
              "scenario",
              "finite",
              "init-min",
              "init-max",
              "final-min",
              "final-max",
              "mass-drift",
              "verdict");
  for (const auto& p : Scenarios()) {
    Result r = RunScenario(p);
    float range = std::max(1e-6f, r.initMaxH - r.initMinH);
    // "Destroyed" = the terrain left its initial range by more than 25%, or
    // material appeared/disappeared by more than 1% of the height range.
    bool bounded = (r.minH >= r.initMinH - 0.25f * range) &&
                   (r.maxH <= r.initMaxH + 0.25f * range);
    bool conserved = std::fabs(r.massDrift) < 0.01;
    bool ok = r.finite && bounded && conserved;
    if (!ok)
      failures++;
    std::printf("%-18s %8s %10.3f %10.3f %10.3f %10.3f %11.2e %s\n",
                p.name,
                r.finite ? "yes" : "NO",
                r.initMinH,
                r.initMaxH,
                r.minH,
                r.maxH,
                r.massDrift,
                ok ? "ok"
                   : (!r.finite  ? "FAIL (non-finite)"
                      : !bounded ? "FAIL (unbounded)"
                                 : "FAIL (mass)"));
  }
  std::printf("%d failure(s)\n", failures);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}

int
RunBench(int n, int steps)
{
  Params p;
  p.name = "bench";
  p.w = n;
  p.h = n;
  p.metersPerX = p.metersPerY = 500.0f / n;
  p.rainfalls = 1;
  p.steps = steps;
  // Warm up (thread pool start-up, page faults).
  {
    Params warm = p;
    warm.steps = 4;
    RunScenario(warm);
  }
  Result r = RunScenario(p);
  double perStep = r.seconds / r.steps;
  std::printf("%dx%d: %.3f ms/step, %.1f Mcells/s\n",
              n,
              n,
              perStep * 1e3,
              (double(n) * n) / perStep / 1e6);
  return EXIT_SUCCESS;
}

} // namespace

int
main(int argc, char** argv)
{
  if (argc >= 3 && std::strcmp(argv[1], "--bench") == 0) {
    int steps = (argc >= 4) ? std::atoi(argv[3]) : 64;
    return RunBench(std::atoi(argv[2]), steps);
  }

  if (argc >= 3 && std::strcmp(argv[1], "--dump") == 0) {
    std::vector<float> out;
    Result r = RunScenario(ReferenceScenario(), &out);
    std::ofstream f(argv[2], std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()),
            std::streamsize(out.size() * sizeof(float)));
    return (f && r.finite) ? EXIT_SUCCESS : EXIT_FAILURE;
  }

  return RunStability();
}
