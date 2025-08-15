/* A deliberately plain, single-threaded, cell-by-cell implementation of the
 * same model as TinyErode.h. It shares no code with the optimized kernels
 * (no padding, ghost cells, masks or vector types), so agreement between the
 * two is evidence that the kernels compute what the model says.
 *
 * Each formula is evaluated in the same order as in the kernels, so that the
 * two implementations round identically and can be compared bit for bit over
 * any number of steps (the model amplifies rounding differences: a cell
 * crossing the dry threshold one step earlier changes its erosion). Any
 * mistake in the kernels' indexing, ghost cells or boundary handling then
 * shows up as a mismatch.
 *
 * Model, per time step:
 *
 *  1. Flow (virtual pipe model): for each pipe to an in-bounds neighbor,
 *       f += dt * g * (surface - neighborSurface) / pipeLength, f >= 0
 *     then scale all four by min(1, water * lx * ly / (sum(f) * dt)).
 *     Tilt is the sine of the terrain slope angle (central differences, the
 *     cell itself standing in for out-of-bounds neighbors).
 *
 *  2. Water: dw = (inflow - outflow) * dt / (lx * ly). Velocity is the flux
 *     through the cell divided by the cross section (perpendicular cell size
 *     times the mean of the old and new depth), zero for depths below 1e-3,
 *     limited to one cell per time step.
 *
 *  3. Sediment: capacity = kC * max(minTilt, tilt) * |v|. Erode (kE) when
 *     capacity > sediment, deposit (kD) otherwise. Then move sediment with
 *     the water: each pipe carries sediment * (f * dt / water volume).
 *
 *  4. Evaporation: w -= dt * kEvap.
 *
 *  5. End of rainfall: suspended sediment is returned to the terrain.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace TinyErodeReference {

class Simulation final
{
public:
  Simulation(int w = 0, int h = 0) { Resize(w, h); }

  void SetMinTilt(float minTilt) { mMinTilt = minTilt; }
  void SetTimeStep(float timeStep) { mTimeStep = timeStep; }
  void SetMetersPerX(float m) { mLength[0] = m; }
  void SetMetersPerY(float m) { mLength[1] = m; }
  int GetWidth() const { return mW; }
  int GetHeight() const { return mH; }
  const std::vector<float>& GetSediment() const { return mSediment; }

  void Resize(int w, int h)
  {
    mW = w;
    mH = h;
    mFlow.assign(size_t(w) * h, Flow{ { 0, 0, 0, 0 } });
    mVelocity.assign(size_t(w) * h, Vec2{ { 0, 0 } });
    mTilt.assign(size_t(w) * h, 0.0f);
    mWater.assign(size_t(w) * h, 0.0f);
    mSediment.assign(size_t(w) * h, 0.0f);
  }

  template<typename Height, typename Water>
  void ComputeFlowAndTilt(const Height& height, const Water& water)
  {
    const float area = mLength[0] * mLength[1];
    for (int y = 0; y < mH; y++) {
      for (int x = 0; x < mW; x++) {
        const float hC = height(x, y);
        const float wC = water(x, y);
        mWater[Idx(x, y)] = wC;

        Flow& f = mFlow[Idx(x, y)];
        std::array<float, 4> nh{ { hC, hC, hC, hC } };
        for (int i = 0; i < 4; i++) {
          const int nx = x + kDx[i];
          const int ny = y + kDy[i];
          if (!InBounds(nx, ny)) {
            f[i] = 0;
            continue;
          }
          nh[i] = height(nx, ny);
          const float diff = (hC + wC) - (nh[i] + water(nx, ny));
          const float len = (kDx[i] != 0) ? mLength[0] : mLength[1];
          const float k = mTimeStep * kGravity / len;
          f[i] = std::max(f[i] + k * diff, 0.0f);
        }

        const float volume = (f[0] + f[1] + f[2] + f[3]) * mTimeStep;
        const float available = wC * area;
        if (volume > available) {
          const float k = std::max(available / volume, 0.0f);
          for (auto& v : f)
            v *= k;
        }

        const float gx = (nh[2] - nh[1]) * (1.0f / (2.0f * mLength[0]));
        const float gy = (nh[3] - nh[0]) * (1.0f / (2.0f * mLength[1]));
        // sin(atan(g)) = g / sqrt(1 + g^2)
        const float g2 = gx * gx + gy * gy;
        mTilt[Idx(x, y)] = std::sqrt(g2 / (1.0f + g2));
      }
    }
  }

  template<typename WaterAdder>
  void TransportWater(WaterAdder water)
  {
    const float area = mLength[0] * mLength[1];
    for (int y = 0; y < mH; y++) {
      for (int x = 0; x < mW; x++) {
        const Flow& out = mFlow[Idx(x, y)];
        const Flow in = Inflow(x, y);
        const float dw = ((in[0] + in[1] + in[2] + in[3]) -
                          (out[0] + out[1] + out[2] + out[3])) *
                         mTimeStep / area;
        const float level = water(x, y, dw);

        const float fluxX = 0.5f * ((in[1] - out[1]) + (out[2] - in[2]));
        const float fluxY = 0.5f * ((out[3] - in[3]) + (in[0] - out[0]));
        const float depth = level - 0.5f * dw;

        Vec2 v{ { 0, 0 } };
        if (depth > 1.0e-3f) {
          v[0] = fluxX / (mLength[1] * depth);
          v[1] = fluxY / (mLength[0] * depth);
        }
        for (int i = 0; i < 2; i++) {
          const float limit = mLength[i] / mTimeStep;
          v[i] = std::min(std::max(v[i], -limit), limit);
        }
        mVelocity[Idx(x, y)] = v;
      }
    }
  }

  template<typename C, typename D, typename E, typename HeightAdder>
  void TransportSediment(C kC, D kD, E kE, HeightAdder heightAdder)
  {
    const float area = mLength[0] * mLength[1];

    for (int y = 0; y < mH; y++) {
      for (int x = 0; x < mW; x++) {
        const Vec2& v = mVelocity[Idx(x, y)];
        const float speed = std::sqrt(v[0] * v[0] + v[1] * v[1]);
        const float capacity =
          kC(x, y) * std::max(mMinTilt, mTilt[Idx(x, y)]) * speed;
        float& s = mSediment[Idx(x, y)];
        const float k = (capacity > s) ? kE(x, y) : kD(x, y);
        heightAdder(x, y, -k * (capacity - s));
        s += k * (capacity - s);
      }
    }

    // Fraction of each cell's sediment leaving per unit of outflow flux.
    std::vector<float> perFlux(mSediment.size(), 0.0f);
    for (int y = 0; y < mH; y++) {
      for (int x = 0; x < mW; x++) {
        const Flow& f = mFlow[Idx(x, y)];
        const float out = f[0] + f[1] + f[2] + f[3];
        const float volume =
          std::max(std::max(mWater[Idx(x, y)] * area, out * mTimeStep),
                   1.0e-20f);
        perFlux[Idx(x, y)] = mSediment[Idx(x, y)] * (mTimeStep / volume);
      }
    }

    std::vector<float> next(mSediment.size());
    for (int y = 0; y < mH; y++) {
      for (int x = 0; x < mW; x++) {
        const Flow& f = mFlow[Idx(x, y)];
        float in = 0;
        for (int i = 0; i < 4; i++) {
          const int nx = x + kDx[i];
          const int ny = y + kDy[i];
          if (InBounds(nx, ny))
            in += perFlux[Idx(nx, ny)] * mFlow[Idx(nx, ny)][3 - i];
        }
        next[Idx(x, y)] = (mSediment[Idx(x, y)] -
                           perFlux[Idx(x, y)] * (f[0] + f[1] + f[2] + f[3])) +
                          in;
      }
    }
    mSediment = next;
  }

  template<typename WaterAdder, typename Evaporation>
  void Evaporate(WaterAdder water, Evaporation kEvap)
  {
    for (int y = 0; y < mH; y++)
      for (int x = 0; x < mW; x++)
        water(x, y, -mTimeStep * kEvap(x, y));
  }

  template<typename HeightAdder>
  void TerminateRainfall(HeightAdder heightAdder)
  {
    for (int y = 0; y < mH; y++) {
      for (int x = 0; x < mW; x++) {
        heightAdder(x, y, mSediment[Idx(x, y)]);
        mSediment[Idx(x, y)] = 0;
        mVelocity[Idx(x, y)] = Vec2{ { 0, 0 } };
      }
    }
  }

private:
  using Flow = std::array<float, 4>; // towards -y, -x, +x, +y
  using Vec2 = std::array<float, 2>;

  static constexpr float kGravity = 9.8f;
  static constexpr int kDx[4] = { 0, -1, 1, 0 };
  static constexpr int kDy[4] = { -1, 0, 0, 1 };

  size_t Idx(int x, int y) const { return size_t(y) * mW + x; }

  bool InBounds(int x, int y) const
  {
    return (x >= 0) && (x < mW) && (y >= 0) && (y < mH);
  }

  Flow Inflow(int x, int y) const
  {
    Flow in{ { 0, 0, 0, 0 } };
    for (int i = 0; i < 4; i++) {
      const int nx = x + kDx[i];
      const int ny = y + kDy[i];
      if (InBounds(nx, ny))
        in[i] = mFlow[Idx(nx, ny)][3 - i];
    }
    return in;
  }

  int mW = 0;
  int mH = 0;
  float mTimeStep = 0.0125f;
  float mMinTilt = 0.01f;
  std::array<float, 2> mLength{ { 1, 1 } };
  std::vector<Flow> mFlow;
  std::vector<Vec2> mVelocity;
  std::vector<float> mTilt;
  std::vector<float> mWater;
  std::vector<float> mSediment;
};

constexpr int Simulation::kDx[4];
constexpr int Simulation::kDy[4];
constexpr float Simulation::kGravity;

} // namespace TinyErodeReference
