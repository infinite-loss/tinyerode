/* SPDX-License-Identifier: MIT
 *   _______ _             ______               _
 *  |__   __(_)           |  ____|             | |
 *     | |   _ _ __  _   _| |__   _ __ ___   __| | ___
 *     | |  | | '_ \| | | |  __| | '__/ _ \ / _` |/ _ \
 *     | |  | | | | | |_| | |____| | | (_) | (_| |  __/
 *     |_|  |_|_| |_|\__, |______|_|  \___/ \__,_|\___|
 *                    __/ |
 *                   |___/
 *
 * Copyright (C) 2021 Taylor Holberton
 *
 * A C++ library for simulating erosion.
 *
 * Configuration macros (define before including this header):
 *
 *   TINYERODE_SIMD
 *     Selects the kernel instruction set. One of:
 *       TINYERODE_SIMD_PORTABLE  no intrinsics, any platform (see below)
 *       TINYERODE_SIMD_SSE2      128-bit SSE2
 *       TINYERODE_SIMD_AVX2      256-bit AVX/AVX2
 *       TINYERODE_SIMD_AVX512    512-bit AVX-512F
 *     When not defined, the widest set enabled by the compiler flags is used
 *     (e.g. -mavx2, -march=native, /arch:AVX2), and the portable kernel on
 *     non-x86 targets. Selecting a set the compiler has not been told to
 *     target is a compile error.
 *
 *   TINYERODE_PORTABLE_WIDTH
 *     Lanes per vector of the portable kernel (default 4). With GCC and
 *     Clang it is built on the compilers' generic vector extensions, which
 *     they lower to the target's vector unit (NEON, AltiVec, RVV, ...). With
 *     other compilers, or with a width of 1, it is plain scalar code.
 *
 * All kernel variants execute the same sequence of IEEE operations, so they
 * produce bit-identical results as long as the compiler does not contract
 * multiplies and adds into FMAs (-ffp-contract=off).
 */

#pragma once

#ifndef TINYERODE_H_INCLUDED
#define TINYERODE_H_INCLUDED

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#define TINYERODE_SIMD_PORTABLE 0
#define TINYERODE_SIMD_SSE2 1
#define TINYERODE_SIMD_AVX2 2
#define TINYERODE_SIMD_AVX512 3

#ifndef TINYERODE_SIMD
#if defined(__AVX512F__)
#define TINYERODE_SIMD TINYERODE_SIMD_AVX512
#elif defined(__AVX2__) || defined(__AVX__)
#define TINYERODE_SIMD TINYERODE_SIMD_AVX2
#elif defined(__SSE2__) || defined(_M_X64) ||                                  \
  (defined(_M_IX86_FP) && (_M_IX86_FP >= 2))
#define TINYERODE_SIMD TINYERODE_SIMD_SSE2
#else
#define TINYERODE_SIMD TINYERODE_SIMD_PORTABLE
#endif
#endif

#if TINYERODE_SIMD == TINYERODE_SIMD_AVX512
#if !defined(__AVX512F__)
#error "TINYERODE_SIMD_AVX512 requires AVX-512F (e.g. -mavx512f)"
#endif
#include <immintrin.h>
#elif TINYERODE_SIMD == TINYERODE_SIMD_AVX2
#if !defined(__AVX__)
#error "TINYERODE_SIMD_AVX2 requires AVX (e.g. -mavx2)"
#endif
#include <immintrin.h>
#elif TINYERODE_SIMD == TINYERODE_SIMD_SSE2
#if !defined(__SSE2__) && !defined(_M_X64) &&                                  \
  !(defined(_M_IX86_FP) && (_M_IX86_FP >= 2))
#error "TINYERODE_SIMD_SSE2 requires SSE2 (e.g. -msse2)"
#endif
#include <emmintrin.h>
#elif TINYERODE_SIMD != TINYERODE_SIMD_PORTABLE
#error "Unknown value for TINYERODE_SIMD"
#endif

#if defined(_MSC_VER)
#define TINYERODE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define TINYERODE_INLINE inline __attribute__((always_inline))
#else
#define TINYERODE_INLINE inline
#endif

namespace TinyErode {

namespace detail {

/// Allocator returning 64-byte aligned storage, so that rows of the internal
/// grids start on cache line (and AVX-512 register) boundaries.
template<typename T>
struct AlignedAllocator
{
  using value_type = T;

  template<typename U>
  struct rebind
  {
    using other = AlignedAllocator<U>;
  };

  AlignedAllocator() noexcept = default;

  template<typename U>
  AlignedAllocator(const AlignedAllocator<U>&) noexcept
  {
  }

  T* allocate(std::size_t n)
  {
    const std::size_t align = 64;
    void* raw = ::operator new(n * sizeof(T) + align + sizeof(void*));
    std::uintptr_t base = reinterpret_cast<std::uintptr_t>(raw) + sizeof(void*);
    std::uintptr_t aligned = (base + align - 1) & ~std::uintptr_t(align - 1);
    reinterpret_cast<void**>(aligned)[-1] = raw;
    return reinterpret_cast<T*>(aligned);
  }

  void deallocate(T* p, std::size_t) noexcept
  {
    ::operator delete(reinterpret_cast<void**>(p)[-1]);
  }

  template<typename U>
  bool operator==(const AlignedAllocator<U>&) const noexcept
  {
    return true;
  }

  template<typename U>
  bool operator!=(const AlignedAllocator<U>&) const noexcept
  {
    return false;
  }
};

using Grid = std::vector<float, AlignedAllocator<float>>;

// ---------------------------------------------------------------------------
// Vector abstraction.
//
// Each kernel is written once against this interface and instantiated for the
// selected SIMD type (main loop) and for ScalarVec (row remainders). Only
// operations that are exactly rounded in IEEE-754 are exposed, and min/max
// follow the SSE semantics (return the second operand unless the first is
// strictly smaller/greater), so all variants agree bit for bit.
// ---------------------------------------------------------------------------

struct ScalarVec
{
  enum
  {
    N = 1
  };

  using Mask = bool;

  float v;

  static TINYERODE_INLINE ScalarVec Load(const float* p) { return { *p }; }

  static TINYERODE_INLINE ScalarVec Set(float x) { return { x }; }

  TINYERODE_INLINE void Store(float* p) const { *p = v; }
};

TINYERODE_INLINE ScalarVec
operator+(ScalarVec a, ScalarVec b)
{
  return { a.v + b.v };
}

TINYERODE_INLINE ScalarVec
operator-(ScalarVec a, ScalarVec b)
{
  return { a.v - b.v };
}

TINYERODE_INLINE ScalarVec
operator*(ScalarVec a, ScalarVec b)
{
  return { a.v * b.v };
}

TINYERODE_INLINE ScalarVec
operator/(ScalarVec a, ScalarVec b)
{
  return { a.v / b.v };
}

TINYERODE_INLINE ScalarVec
Min(ScalarVec a, ScalarVec b)
{
  return { (a.v < b.v) ? a.v : b.v };
}

TINYERODE_INLINE ScalarVec
Max(ScalarVec a, ScalarVec b)
{
  return { (a.v > b.v) ? a.v : b.v };
}

TINYERODE_INLINE ScalarVec
Sqrt(ScalarVec a)
{
  return { std::sqrt(a.v) };
}

TINYERODE_INLINE bool
Greater(ScalarVec a, ScalarVec b)
{
  return a.v > b.v;
}

TINYERODE_INLINE ScalarVec
Select(bool m, ScalarVec a, ScalarVec b)
{
  return m ? a : b;
}

#if TINYERODE_SIMD == TINYERODE_SIMD_SSE2

struct SimdVec
{
  enum
  {
    N = 4
  };

  using Mask = __m128;

  __m128 v;

  static TINYERODE_INLINE SimdVec Load(const float* p)
  {
    return { _mm_loadu_ps(p) };
  }

  static TINYERODE_INLINE SimdVec Set(float x) { return { _mm_set1_ps(x) }; }

  TINYERODE_INLINE void Store(float* p) const { _mm_storeu_ps(p, v); }
};

TINYERODE_INLINE SimdVec
operator+(SimdVec a, SimdVec b)
{
  return { _mm_add_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator-(SimdVec a, SimdVec b)
{
  return { _mm_sub_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator*(SimdVec a, SimdVec b)
{
  return { _mm_mul_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator/(SimdVec a, SimdVec b)
{
  return { _mm_div_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Min(SimdVec a, SimdVec b)
{
  return { _mm_min_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Max(SimdVec a, SimdVec b)
{
  return { _mm_max_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Sqrt(SimdVec a)
{
  return { _mm_sqrt_ps(a.v) };
}

TINYERODE_INLINE __m128
Greater(SimdVec a, SimdVec b)
{
  return _mm_cmpgt_ps(a.v, b.v);
}

TINYERODE_INLINE SimdVec
Select(__m128 m, SimdVec a, SimdVec b)
{
  return { _mm_or_ps(_mm_and_ps(m, a.v), _mm_andnot_ps(m, b.v)) };
}

#elif TINYERODE_SIMD == TINYERODE_SIMD_AVX2

struct SimdVec
{
  enum
  {
    N = 8
  };

  using Mask = __m256;

  __m256 v;

  static TINYERODE_INLINE SimdVec Load(const float* p)
  {
    return { _mm256_loadu_ps(p) };
  }

  static TINYERODE_INLINE SimdVec Set(float x) { return { _mm256_set1_ps(x) }; }

  TINYERODE_INLINE void Store(float* p) const { _mm256_storeu_ps(p, v); }
};

TINYERODE_INLINE SimdVec
operator+(SimdVec a, SimdVec b)
{
  return { _mm256_add_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator-(SimdVec a, SimdVec b)
{
  return { _mm256_sub_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator*(SimdVec a, SimdVec b)
{
  return { _mm256_mul_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator/(SimdVec a, SimdVec b)
{
  return { _mm256_div_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Min(SimdVec a, SimdVec b)
{
  return { _mm256_min_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Max(SimdVec a, SimdVec b)
{
  return { _mm256_max_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Sqrt(SimdVec a)
{
  return { _mm256_sqrt_ps(a.v) };
}

TINYERODE_INLINE __m256
Greater(SimdVec a, SimdVec b)
{
  return _mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ);
}

TINYERODE_INLINE SimdVec
Select(__m256 m, SimdVec a, SimdVec b)
{
  return { _mm256_blendv_ps(b.v, a.v, m) };
}

#elif TINYERODE_SIMD == TINYERODE_SIMD_AVX512

struct SimdVec
{
  enum
  {
    N = 16
  };

  using Mask = __mmask16;

  __m512 v;

  static TINYERODE_INLINE SimdVec Load(const float* p)
  {
    return { _mm512_loadu_ps(p) };
  }

  static TINYERODE_INLINE SimdVec Set(float x) { return { _mm512_set1_ps(x) }; }

  TINYERODE_INLINE void Store(float* p) const { _mm512_storeu_ps(p, v); }
};

TINYERODE_INLINE SimdVec
operator+(SimdVec a, SimdVec b)
{
  return { _mm512_add_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator-(SimdVec a, SimdVec b)
{
  return { _mm512_sub_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator*(SimdVec a, SimdVec b)
{
  return { _mm512_mul_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
operator/(SimdVec a, SimdVec b)
{
  return { _mm512_div_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Min(SimdVec a, SimdVec b)
{
  return { _mm512_min_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Max(SimdVec a, SimdVec b)
{
  return { _mm512_max_ps(a.v, b.v) };
}

TINYERODE_INLINE SimdVec
Sqrt(SimdVec a)
{
  return { _mm512_sqrt_ps(a.v) };
}

TINYERODE_INLINE __mmask16
Greater(SimdVec a, SimdVec b)
{
  return _mm512_cmp_ps_mask(a.v, b.v, _CMP_GT_OQ);
}

TINYERODE_INLINE SimdVec
Select(__mmask16 m, SimdVec a, SimdVec b)
{
  return { _mm512_mask_blend_ps(m, b.v, a.v) };
}

#elif (defined(__GNUC__) || defined(__clang__)) &&                             \
  (!defined(TINYERODE_PORTABLE_WIDTH) || (TINYERODE_PORTABLE_WIDTH > 1))

#ifndef TINYERODE_PORTABLE_WIDTH
#define TINYERODE_PORTABLE_WIDTH 4
#endif

/// Portable fallback for GCC and Clang: generic vector extensions, which the
/// compiler lowers to whatever vector unit the target has (SSE, NEON, AltiVec,
/// RVV, ...) or to scalar code. Every lane operation is the same as in
/// ScalarVec. TINYERODE_PORTABLE_WIDTH sets the number of lanes; the default
/// of 4 matches the 128-bit vector units that nearly every target has (wider
/// vectors are split by the compiler, which was measured to be slower).
///
/// Other compilers use ScalarVec, which they may auto-vectorize.
struct SimdVec
{
  enum
  {
    N = TINYERODE_PORTABLE_WIDTH
  };

  typedef float Native __attribute__((vector_size(N * sizeof(float))));
  typedef std::int32_t Mask __attribute__((vector_size(N * sizeof(float))));

  Native v;

  /// For unaligned access to Native vectors.
  typedef float Unaligned __attribute__((vector_size(N * sizeof(float)),
                                         aligned(alignof(float)),
                                         may_alias));

  static TINYERODE_INLINE SimdVec Load(const float* p)
  {
    return { *reinterpret_cast<const Unaligned*>(p) };
  }

  static TINYERODE_INLINE SimdVec Set(float x)
  {
    SimdVec r;
    r.v = Native{} + x;
    return r;
  }

  TINYERODE_INLINE void Store(float* p) const
  {
    *reinterpret_cast<Unaligned*>(p) = v;
  }
};

TINYERODE_INLINE SimdVec
operator+(SimdVec a, SimdVec b)
{
  return { a.v + b.v };
}

TINYERODE_INLINE SimdVec
operator-(SimdVec a, SimdVec b)
{
  return { a.v - b.v };
}

TINYERODE_INLINE SimdVec
operator*(SimdVec a, SimdVec b)
{
  return { a.v * b.v };
}

TINYERODE_INLINE SimdVec
operator/(SimdVec a, SimdVec b)
{
  return { a.v / b.v };
}

TINYERODE_INLINE SimdVec
Select(SimdVec::Mask m, SimdVec a, SimdVec b)
{
  return { (SimdVec::Native)(((SimdVec::Mask)a.v & m) |
                             ((SimdVec::Mask)b.v & ~m)) };
}

TINYERODE_INLINE SimdVec::Mask
Greater(SimdVec a, SimdVec b)
{
  return a.v > b.v;
}

TINYERODE_INLINE SimdVec
Min(SimdVec a, SimdVec b)
{
  return Select(a.v < b.v, a, b);
}

TINYERODE_INLINE SimdVec
Max(SimdVec a, SimdVec b)
{
  return Select(a.v > b.v, a, b);
}

TINYERODE_INLINE SimdVec
Sqrt(SimdVec a)
{
  SimdVec r;
  for (int i = 0; i < SimdVec::N; i++)
    r.v[i] = std::sqrt(a.v[i]);
  return r;
}

#else

using SimdVec = ScalarVec;

#endif

/// Runs @p kernel over the columns [x0, x1) of a row: full SIMD vectors first,
/// then the remainder one element at a time. The kernel receives the column
/// and the offset of that column relative to @p x0.
template<typename Kernel>
TINYERODE_INLINE void
ForEachColumn(const Kernel& kernel, int x0, int x1)
{
  int x = x0;

  for (; (x + int(SimdVec::N)) <= x1; x += int(SimdVec::N))
    kernel.template Run<SimdVec>(x, x - x0);

  for (; x < x1; x++)
    kernel.template Run<ScalarVec>(x, x - x0);
}

/// Number of columns processed at a time by passes that mix kernels with user
/// callbacks. Small enough that the scratch buffers live on the stack and in
/// L1, large enough to amortize the loop overhead.
constexpr int kChunk = 256;

/// Number of padding floats before the first column of each grid row. Keeps
/// column zero aligned and provides the ghost cell at column -1.
constexpr int kPad = 16;

/// Below this many cells the passes run on the calling thread only; waking a
/// thread team costs more than the work.
constexpr int kMinParallelCells = 128 * 128;

/// Velocities computed from water columns shallower than this are treated as
/// zero.
constexpr float kMinWaterDepth = 1.0e-3f;

/// Calls @p f (y0, y1) once per thread, each thread with its own contiguous
/// block of rows. Every pass partitions the rows the same way, so each thread
/// keeps working on the same part of the grids, which then stays in its own
/// cache from one pass to the next.
///
/// @p f may call Barrier(); it must then do so on every thread, including
/// threads with an empty block.
template<typename F>
inline void
ForEachRowBlock(int h, bool parallel, const F& f)
{
#ifdef _OPENMP
#pragma omp parallel if (parallel)
  {
    const long long t = omp_get_thread_num();
    const long long n = omp_get_num_threads();
    f(int((h * t) / n), int((h * (t + 1)) / n));
  }
#else
  (void)parallel;
  f(0, h);
#endif
}

/// Waits for all threads of the team running ForEachRowBlock().
inline void
Barrier()
{
#ifdef _OPENMP
#pragma omp barrier
#endif
}

/// Pipe-model outflow, flux scaling and terrain tilt for one row.
struct FlowKernel
{
  // Height and water of the rows above, at and below the current row. Ghost
  // cells replicate the border.
  const float* hT;
  const float* hC;
  const float* hB;
  const float* wT;
  const float* wC;
  const float* wB;
  float* fT;
  float* fL;
  float* fR;
  float* fB;
  float* tilt;
  float* outflowScale;
  const float* maskL; // 0 in the first column, 1 elsewhere
  const float* maskR; // 0 in the last column, 1 elsewhere
  float maskT;        // 0 in the first row, 1 elsewhere
  float maskB;        // 0 in the last row, 1 elsewhere
  float kX;           // dt * g / lx
  float kY;           // dt * g / ly
  float dt;
  float area; // lx * ly
  float invTwoLx;
  float invTwoLy;

  template<typename V>
  TINYERODE_INLINE void Run(int x, int) const
  {
    const V zero = V::Set(0.0f);
    const V one = V::Set(1.0f);

    const V hCenter = V::Load(hC + x);
    const V hTop = V::Load(hT + x);
    const V hLeft = V::Load(hC + x - 1);
    const V hRight = V::Load(hC + x + 1);
    const V hBottom = V::Load(hB + x);

    const V water = V::Load(wC + x);

    const V sC = hCenter + water;
    const V sT = hTop + V::Load(wT + x);
    const V sL = hLeft + V::Load(wC + x - 1);
    const V sR = hRight + V::Load(wC + x + 1);
    const V sB = hBottom + V::Load(wB + x);

    // Pipes leading out of the grid are closed: their flux stays zero.
    V t = Max(zero, V::Load(fT + x) + V::Set(kY) * (sC - sT)) * V::Set(maskT);
    V l =
      Max(zero, V::Load(fL + x) + V::Set(kX) * (sC - sL)) * V::Load(maskL + x);
    V r =
      Max(zero, V::Load(fR + x) + V::Set(kX) * (sC - sR)) * V::Load(maskR + x);
    V b = Max(zero, V::Load(fB + x) + V::Set(kY) * (sC - sB)) * V::Set(maskB);

    // Scale the outflow so that no more water leaves the cell than it holds.
    // k = min(1, available / outflow), clamped to zero for (invalid) negative
    // water levels. When there is no outflow the quotient is huge or zero, and
    // either way the fluxes are unchanged.
    const V volume = (((t + l) + r) + b) * V::Set(dt);
    const V available = water * V::Set(area);
    const V k = Min(one, Max(zero, available / Max(volume, V::Set(1.0e-30f))));

    t = t * k;
    l = l * k;
    r = r * k;
    b = b * k;

    t.Store(fT + x);
    l.Store(fL + x);
    r.Store(fR + x);
    b.Store(fB + x);

    // For the sediment transport: dt / (volume of water in the cell). The
    // volume is taken to be at least what flows out, so that rounding can
    // never send out more sediment than the cell holds, and the small
    // constant handles dry cells (which have no outflow, so the value does not
    // matter).
    const V outVolume = (((t + l) + r) + b) * V::Set(dt);
    const V cellVolume = Max(Max(available, outVolume), V::Set(1.0e-20f));
    (V::Set(dt) / cellVolume).Store(outflowScale + x);

    // Central differences; ghost cells replicate the edge, which is the same
    // as using a one-sided difference of zero at the border.
    const V gx = (hRight - hLeft) * V::Set(invTwoLx);
    const V gy = (hBottom - hTop) * V::Set(invTwoLy);
    const V g2 = gx * gx + gy * gy;

    // sin(atan(|g|)) = |g| / sqrt(1 + |g|^2): the sine of the tilt angle, as
    // in the paper. Unlike |g| it is bounded by one, so cliffs in the height
    // map cannot produce an unbounded carry capacity.
    Sqrt(g2 / (one + g2)).Store(tilt + x);
  }
};

/// First half of the water transport: the net volume change and the flux
/// through each cell, for one chunk of a row.
struct WaterFluxKernel
{
  const float* fT;
  const float* fL;
  const float* fR;
  const float* fB;
  std::ptrdiff_t stride;
  float dt;
  float area;
  float* delta; // per chunk
  float* fluxX; // per chunk
  float* fluxY; // per chunk

  template<typename V>
  TINYERODE_INLINE void Run(int x, int i) const
  {
    const V half = V::Set(0.5f);

    const V t = V::Load(fT + x);
    const V l = V::Load(fL + x);
    const V r = V::Load(fR + x);
    const V b = V::Load(fB + x);

    // Inflow from each neighbor is that neighbor's outflow towards us. The
    // ghost cells of the flux grids are always zero.
    const V inT = V::Load(fB + x - stride);
    const V inL = V::Load(fR + x - 1);
    const V inR = V::Load(fL + x + 1);
    const V inB = V::Load(fT + x + stride);

    const V inSum = ((inT + inL) + inR) + inB;
    const V outSum = ((t + l) + r) + b;

    (((inSum - outSum) * V::Set(dt)) / V::Set(area)).Store(delta + i);
    (half * ((inL - l) + (r - inR))).Store(fluxX + i);
    (half * ((b - inB) + (inT - t))).Store(fluxY + i);
  }
};

/// Second half of the water transport: water speed from the flux and the
/// average water depth over the time step.
struct SpeedKernel
{
  const float* delta; // per chunk
  const float* level; // per chunk, water level after the update
  const float* fluxX; // per chunk
  const float* fluxY; // per chunk
  float* speed;
  float lx;
  float ly;
  float maxVx; // lx / dt
  float maxVy; // ly / dt

  template<typename V>
  TINYERODE_INLINE void Run(int x, int i) const
  {
    const V zero = V::Set(0.0f);

    // Mean of the depth before and after the update. Since the outflow was
    // scaled to the available water, this keeps |v| * dt <= cell size: water
    // never travels further than one cell in one step.
    const V avg = V::Load(level + i) - V::Set(0.5f) * V::Load(delta + i);

    const typename V::Mask wet = Greater(avg, V::Set(kMinWaterDepth));

    // Flux / cross section, where the cross section of the flow along x is
    // the cell's extent along y times the depth (and vice versa).
    V u = Select(wet, V::Load(fluxX + i) / (V::Set(ly) * avg), zero);
    V v = Select(wet, V::Load(fluxY + i) / (V::Set(lx) * avg), zero);

    // The bound above holds exactly for the pipe model, but the water adder
    // is user code (it may add rain, clamp, ...), so enforce it. The order of
    // min/max also maps NaN to a finite value.
    u = Min(Max(u, V::Set(-maxVx)), V::Set(maxVx));
    v = Min(Max(v, V::Set(-maxVy)), V::Set(maxVy));

    Sqrt(u * u + v * v).Store(speed + x);
  }
};

/// Sediment carry capacity for one chunk of a row.
struct CapacityKernel
{
  const float* speed;
  const float* tilt;
  const float* kC; // per chunk
  float* capacity; // per chunk
  float minTilt;

  template<typename V>
  TINYERODE_INLINE void Run(int x, int i) const
  {
    const V tiltAngle = Max(V::Set(minTilt), V::Load(tilt + x));
    (V::Load(kC + i) * tiltAngle * V::Load(speed + x)).Store(capacity + i);
  }
};

/// Sediment that leaves a cell per unit of outflow flux, for one row.
///
/// Suspended sediment is carried along with the water: the fraction of the
/// cell's sediment that leaves through a pipe equals the fraction of the
/// cell's water that leaves through it (flux * dt / volume).
struct SedimentOutflowKernel
{
  const float* sediment; // unpadded
  float* scale;          // in: dt / water volume, out: sediment per unit flux

  template<typename V>
  TINYERODE_INLINE void Run(int x, int) const
  {
    (V::Load(sediment + x) * V::Load(scale + x)).Store(scale + x);
  }
};

/// Moves suspended sediment along the water flux, for one row.
///
/// This is a finite-volume upwind scheme: whatever leaves one cell enters its
/// neighbor, so sediment is conserved exactly (up to rounding) and can never
/// become negative. For uniform flow it is identical to bilinear
/// semi-Lagrangian advection, but unlike that scheme it does not lose
/// sediment where the flow converges (e.g. into a pit) or create it where the
/// flow diverges.
struct SedimentTransportKernel
{
  const float* perFlux; // padded; ghost cells are zero, as are their fluxes
  const float* fT;
  const float* fL;
  const float* fR;
  const float* fB;
  float* sediment; // unpadded, updated in place
  std::ptrdiff_t stride;

  template<typename V>
  TINYERODE_INLINE void Run(int x, int) const
  {
    const V q = V::Load(perFlux + x);

    const V outSum =
      ((V::Load(fT + x) + V::Load(fL + x)) + V::Load(fR + x)) + V::Load(fB + x);

    const V in = ((V::Load(perFlux + x - stride) * V::Load(fB + x - stride) +
                   V::Load(perFlux + x - 1) * V::Load(fR + x - 1)) +
                  V::Load(perFlux + x + 1) * V::Load(fL + x + 1)) +
                 V::Load(perFlux + x + stride) * V::Load(fT + x + stride);

    ((V::Load(sediment + x) - q * outSum) + in).Store(sediment + x);
  }
};

} // namespace detail

/// Used for simulating a rainfall event on a terrain.
/// Stores information on the terrain that is required to simulate the effect of
/// hydraulic erosion.
///
/// @note The class should only be used once per rainfall event.
///
/// @note When OpenMP is enabled, the callbacks passed to the member functions
///       are invoked concurrently from several threads, each thread working on
///       different (x, y) locations. The height and water functions may be
///       called more than once for the same location.
class Simulation final
{
public:
  Simulation(int w = 0, int h = 0);

  void SetMinTilt(const float minTilt) noexcept { mMinTilt = minTilt; }

  void SetTimeStep(float timeStep) noexcept { mTimeStep = timeStep; }

  float GetTimeStep() const noexcept { return mTimeStep; }

  int GetWidth() const noexcept { return mSize[0]; }

  int GetHeight() const noexcept { return mSize[1]; }

  /// Called at the beginning of each iteration.
  /// This function will compute the flow rate of each cell, based on the level
  /// of water and the elevation at each point in the height map.
  ///
  /// @param height The function taking an x and y coordinate and returning the
  ///               height value at each point in the map.
  ///
  /// @param water The function taking an x and y coordinate and returning the
  ///              water level at each point in the map. The water levels can be
  ///              initialized to simulate rainfall or river streams.
  template<typename Height, typename Water>
  void ComputeFlowAndTilt(const Height& height, const Water& water);

  /// This function is called after @ref Simulation::ComputeFlow in order to
  /// determine where the water at each cell is going to be moving.
  ///
  /// @param waterAdder A function taking an x and y coordinate as well as a
  ///                   water value to be added to a cell within the water
  ///                   model.
  template<typename WaterAdder>
  void TransportWater(WaterAdder waterAdder);

  /// Erodes and deposites sediment, and then moves remaining sediment based on
  /// the velocity of the water at each cell.
  ///
  /// @param kC A function taking an x and y coordinate and returning the
  ///           carry capacity constant at that particular location.
  ///
  /// @param kD A function taking an x and y coordinate and returning the
  ///           deposition constant at that particular location.
  ///
  /// @param kE A function taking an x and y coordinate and returning the
  ///           erosion constant at that particular location.
  ///
  /// @param heightAdder A function taking an x and y coordinate, as well as a
  ///                    height delta, and adding the value to the height model.
  ///
  /// @note For simple models, @p Kc @p Ke and @p Kd can both be single, uniform
  ///       values.
  template<typename CarryCapacity,
           typename Deposition,
           typename Erosion,
           typename HeightAdder>
  void TransportSediment(CarryCapacity kC,
                         Deposition kD,
                         Erosion kE,
                         HeightAdder heightAdder);

  /// Evaporates water in the water model, based on evaporation constants.
  ///
  /// @param waterAdder A function taking an x and y coordiante as well as a
  ///                   water value to be added to a cell within the water
  ///                   model.
  ///
  /// @param kEvap A function taking an x and y coordinate and returning the
  ///              evaporation constant at that particular location. It is
  ///              the responsibility of this function to ensure that the water
  ///              level does not become negative at this step.
  template<typename WaterAdder, typename Evaporation>
  void Evaporate(WaterAdder water, Evaporation kEvap);

  /// Deposites all currently suspended sediment into the terrain.
  template<typename HeightAdder>
  void TerminateRainfall(HeightAdder heightAdder);

  void Resize(int w, int h);

  /// Gets the sediment levels at each cell. Useful primarily for debugging.
  auto GetSediment() const noexcept -> const std::vector<float>&
  {
    return mSediment;
  }

  void SetMetersPerX(float metersPerX) noexcept
  {
    mPipeLengths[0] = metersPerX;
  }

  void SetMetersPerY(float metersPerY) noexcept
  {
    mPipeLengths[1] = metersPerY;
  }

private:
  /// Offset of (x, y) in the padded internal grids. Rows -1 and h, and
  /// columns -1 and w, are ghost cells.
  std::ptrdiff_t Index(int x, int y) const noexcept
  {
    return (std::ptrdiff_t(y) + 1) * mStride + detail::kPad + x;
  }

  bool RunInParallel() const noexcept
  {
    return (std::ptrdiff_t(mSize[0]) * mSize[1]) >= detail::kMinParallelCells;
  }

private:
  float mTimeStep = 0.0125;

  float mMinTilt = 0.01;

  float mGravity = 9.8;

  std::array<float, 2> mPipeLengths{ { 1, 1 } };

  std::array<int, 2> mSize{ { 0, 0 } };

  /// Distance, in floats, between two rows of the padded grids.
  std::ptrdiff_t mStride = 0;

  // Padded internal grids (see Index()). Their ghost cells are always zero.

  /// Outflow flux towards the top (y - 1), left, right and bottom neighbors.
  detail::Grid mFlowT;
  detail::Grid mFlowL;
  detail::Grid mFlowR;
  detail::Grid mFlowB;

  /// Magnitude of the water velocity.
  detail::Grid mSpeed;

  /// Sine of the terrain tilt angle.
  detail::Grid mTilt;

  /// dt / water volume of each cell (see detail::FlowKernel), replaced by
  /// the sediment leaving the cell per unit of flux during TransportSediment.
  detail::Grid mOutflowScale;

  /// One row: 0 at column 0 and 1 elsewhere (and the reverse for the right).
  detail::Grid mMaskL;
  detail::Grid mMaskR;

  /// Suspended sediment, w * h, row major (exposed by GetSediment()).
  std::vector<float> mSediment;
};

// Implementation details beyond this point.

inline Simulation::Simulation(int w, int h)
{
  Resize(w, h);
}

template<typename Height, typename Water>
void
Simulation::ComputeFlowAndTilt(const Height& height, const Water& water)
{
  const int w = GetWidth();
  const int h = GetHeight();

  if ((w == 0) || (h == 0))
    return;

  detail::FlowKernel base;
  base.kX = mTimeStep * mGravity / mPipeLengths[0];
  base.kY = mTimeStep * mGravity / mPipeLengths[1];
  base.dt = mTimeStep;
  base.area = mPipeLengths[0] * mPipeLengths[1];
  base.invTwoLx = 1.0f / (2.0f * mPipeLengths[0]);
  base.invTwoLy = 1.0f / (2.0f * mPipeLengths[1]);
  base.maskL = mMaskL.data() + detail::kPad;
  base.maskR = mMaskR.data() + detail::kPad;

  const std::ptrdiff_t stride = mStride;

  detail::ForEachRowBlock(h, RunInParallel(), [&](int y0, int y1) {
    if (y0 >= y1)
      return;

    // Height and water of three consecutive rows, read from the callbacks
    // once each (the rows just outside the block are read by both threads
    // sharing them). Rows outside the grid replicate the border.
    detail::Grid scratch(std::size_t(6 * stride), 0.0f);
    float* hRows[3];
    float* wRows[3];
    for (int i = 0; i < 3; i++) {
      hRows[i] = scratch.data() + (i * stride) + detail::kPad;
      wRows[i] = scratch.data() + ((i + 3) * stride) + detail::kPad;
    }

    auto read = [&](int y, float* hRow, float* wRow) {
      y = std::min(std::max(y, 0), h - 1);
      for (int x = 0; x < w; x++) {
        hRow[x] = height(x, y);
        wRow[x] = water(x, y);
      }
      hRow[-1] = hRow[0];
      hRow[w] = hRow[w - 1];
    };

    // Slots of the rows above, at and below the current row.
    int top = 0;
    int center = 1;
    int bottom = 2;

    read(y0 - 1, hRows[top], wRows[top]);
    read(y0, hRows[center], wRows[center]);

    for (int y = y0; y < y1; y++) {

      read(y + 1, hRows[bottom], wRows[bottom]);

      const std::ptrdiff_t row = Index(0, y);
      detail::FlowKernel k = base;
      k.hT = hRows[top];
      k.hC = hRows[center];
      k.hB = hRows[bottom];
      k.wT = wRows[top];
      k.wC = wRows[center];
      k.wB = wRows[bottom];
      k.fT = mFlowT.data() + row;
      k.fL = mFlowL.data() + row;
      k.fR = mFlowR.data() + row;
      k.fB = mFlowB.data() + row;
      k.tilt = mTilt.data() + row;
      k.outflowScale = mOutflowScale.data() + row;
      k.maskT = (y > 0) ? 1.0f : 0.0f;
      k.maskB = (y < (h - 1)) ? 1.0f : 0.0f;
      detail::ForEachColumn(k, 0, w);

      const int oldTop = top;
      top = center;
      center = bottom;
      bottom = oldTop;
    }
  });
}

template<typename WaterAdder>
void
Simulation::TransportWater(WaterAdder water)
{
  const int w = GetWidth();
  const int h = GetHeight();

  if ((w == 0) || (h == 0))
    return;

  const float lx = mPipeLengths[0];
  const float ly = mPipeLengths[1];

  detail::ForEachRowBlock(h, RunInParallel(), [&](int y0, int y1) {
    alignas(64) float delta[detail::kChunk];
    alignas(64) float level[detail::kChunk];
    alignas(64) float fluxX[detail::kChunk];
    alignas(64) float fluxY[detail::kChunk];

    for (int y = y0; y < y1; y++) {

      const std::ptrdiff_t row = Index(0, y);

      detail::WaterFluxKernel flux;
      flux.fT = mFlowT.data() + row;
      flux.fL = mFlowL.data() + row;
      flux.fR = mFlowR.data() + row;
      flux.fB = mFlowB.data() + row;
      flux.stride = mStride;
      flux.dt = mTimeStep;
      flux.area = lx * ly;
      flux.delta = delta;
      flux.fluxX = fluxX;
      flux.fluxY = fluxY;

      detail::SpeedKernel speed;
      speed.delta = delta;
      speed.level = level;
      speed.fluxX = fluxX;
      speed.fluxY = fluxY;
      speed.speed = mSpeed.data() + row;
      speed.lx = lx;
      speed.ly = ly;
      speed.maxVx = lx / mTimeStep;
      speed.maxVy = ly / mTimeStep;

      for (int x0 = 0; x0 < w; x0 += detail::kChunk) {

        const int x1 = std::min(w, x0 + detail::kChunk);

        detail::ForEachColumn(flux, x0, x1);

        for (int x = x0; x < x1; x++)
          level[x - x0] = water(x, y, delta[x - x0]);

        detail::ForEachColumn(speed, x0, x1);
      }
    }
  });
}

template<typename CarryCapacity,
         typename Deposition,
         typename Erosion,
         typename HeightAdder>
void
Simulation::TransportSediment(CarryCapacity kC,
                              Deposition kD,
                              Erosion kE,
                              HeightAdder heightAdder)
{
  const int w = GetWidth();
  const int h = GetHeight();

  if ((w == 0) || (h == 0))
    return;

  // Erosion and deposition of one row, followed by the sediment leaving each
  // of its cells per unit of flux.
  auto erode = [&](int y) {
    alignas(64) float carry[detail::kChunk];
    alignas(64) float capacity[detail::kChunk];

    const std::ptrdiff_t row = Index(0, y);

    float* sediment = mSediment.data() + std::ptrdiff_t(y) * w;

    detail::CapacityKernel cap;
    cap.speed = mSpeed.data() + row;
    cap.tilt = mTilt.data() + row;
    cap.kC = carry;
    cap.capacity = capacity;
    cap.minTilt = mMinTilt;

    for (int x0 = 0; x0 < w; x0 += detail::kChunk) {

      const int x1 = std::min(w, x0 + detail::kChunk);

      for (int x = x0; x < x1; x++)
        carry[x - x0] = kC(x, y);

      detail::ForEachColumn(cap, x0, x1);

      // Only one of the erosion and deposition constants is needed per cell,
      // so they are fetched here rather than in bulk.
      for (int x = x0; x < x1; x++) {
        const float c = capacity[x - x0];
        const float s = sediment[x];
        const float factor = (c > s) ? kE(x, y) : kD(x, y);
        const float amount = factor * (c - s);
        heightAdder(x, y, -amount);
        sediment[x] = s + amount;
      }
    }

    detail::SedimentOutflowKernel out;
    out.sediment = sediment;
    out.scale = mOutflowScale.data() + row;
    detail::ForEachColumn(out, 0, w);
  };

  // Transport along the water flux; needs the rows above and below eroded.
  auto transport = [&](int y) {
    const std::ptrdiff_t row = Index(0, y);
    detail::SedimentTransportKernel k;
    k.perFlux = mOutflowScale.data() + row;
    k.fT = mFlowT.data() + row;
    k.fL = mFlowL.data() + row;
    k.fR = mFlowR.data() + row;
    k.fB = mFlowB.data() + row;
    k.sediment = mSediment.data() + std::ptrdiff_t(y) * w;
    k.stride = mStride;
    detail::ForEachColumn(k, 0, w);
  };

  detail::ForEachRowBlock(h, RunInParallel(), [&](int y0, int y1) {
    // Rows inside the block are transported one row behind the erosion, while
    // their data is still in cache. The first and last rows of the block need
    // rows eroded by the neighboring threads, so they wait for the barrier.
    for (int y = y0; y < y1; y++) {
      erode(y);
      if ((y - 1) > y0)
        transport(y - 1);
    }

    detail::Barrier();

    if (y0 < y1) {
      transport(y0);
      if ((y1 - 1) > y0)
        transport(y1 - 1);
    }
  });
}

template<typename HeightAdder>
void
Simulation::TerminateRainfall(HeightAdder heightAdder)
{
  const int w = GetWidth();

  detail::ForEachRowBlock(GetHeight(), RunInParallel(), [&](int y0, int y1) {
    for (int y = y0; y < y1; y++) {

      float* sediment = mSediment.data() + std::ptrdiff_t(y) * w;

      for (int x = 0; x < w; x++) {
        // Sediment is tracked in units of terrain height (erosion moves
        // height into it one to one), so it is returned to the terrain
        // unscaled.
        heightAdder(x, y, sediment[x]);
        sediment[x] = 0;
      }

      std::fill_n(mSpeed.data() + Index(0, y), w, 0.0f);
    }
  });
}

template<typename WaterAdder, typename Evaporation>
void
Simulation::Evaporate(WaterAdder water, Evaporation kEvap)
{
  const int w = GetWidth();

  detail::ForEachRowBlock(GetHeight(), RunInParallel(), [&](int y0, int y1) {
    for (int y = y0; y < y1; y++) {
      for (int x = 0; x < w; x++)
        water(x, y, -mTimeStep * kEvap(x, y));
    }
  });
}

inline void
Simulation::Resize(int w, int h)
{
  assert(w >= 0);
  assert(h >= 0);

  w = std::max(w, 0);
  h = std::max(h, 0);

  if ((w == mSize[0]) && (h == mSize[1]) && (mStride != 0))
    return;

  mSize[0] = w;
  mSize[1] = h;

  // Room for the ghost column on both sides, rounded up so every row starts
  // on a 64 byte boundary.
  mStride = detail::kPad + ((std::ptrdiff_t(w) + 1 + 15) / 16) * 16;

  const std::size_t padded = std::size_t(h + 2) * std::size_t(mStride);

  for (detail::Grid* grid : { &mFlowT,
                              &mFlowL,
                              &mFlowR,
                              &mFlowB,
                              &mSpeed,
                              &mTilt,
                              &mOutflowScale }) {
    grid->assign(padded, 0.0f);
  }

  mMaskL.assign(std::size_t(mStride), 0.0f);
  mMaskR.assign(std::size_t(mStride), 0.0f);
  for (int x = 0; x < w; x++) {
    mMaskL[detail::kPad + x] = (x > 0) ? 1.0f : 0.0f;
    mMaskR[detail::kPad + x] = (x < (w - 1)) ? 1.0f : 0.0f;
  }

  mSediment.assign(std::size_t(w) * std::size_t(h), 0.0f);
}

} // namespace TinyErode

#endif // TINYERODE_H_INCLUDED
