TinyErode
=========

~~*Note: I have recently discovered that the implementation of this algorithm is not numerically stable, and will in some cases destroy the height field it is operating on. Be advised that this is currently being worked on. Hopefully it will be resolved soon. See the `develop` branch for the latest work.*~~

*The notice regarding the numeric stability bug that had been up for a while has been addressed.*

This is a single-header, multithreaded C++ library for simulating the effect of hydraulic erosion on
height maps. The algorithm is based on the [the one in this paper](https://hal.inria.fr/inria-00402079/).

The library takes an arbitrary terrain model and simulated the flow of water across it. As water flows,
soil is picked up from the terrain and deposited in other areas depending on the flow of water.

For example, given the following model of a hill:

<img src="https://user-images.githubusercontent.com/69982525/121899116-f4faa000-ccd8-11eb-9dd4-577d1eaedf51.png"/>

When the library simulates erosion, the soil transporation causes the model to change into this:

<img src="https://user-images.githubusercontent.com/69982525/121899109-f3c97300-ccd8-11eb-82dc-6be9d1dc8aba.png"/>

It can also smooth out noisy terrains, such as this one:

<img src="https://user-images.githubusercontent.com/69982525/121828887-d1523e00-cc75-11eb-9b8d-96095d4bc5c8.png"/>

The result:

<img src="https://user-images.githubusercontent.com/69982525/121828890-d1ead480-cc75-11eb-9232-4e01669d48ee.png"/>

### Getting Started

See [the example](https://github.com/tay10r/TinyErode/tree/main/docs) to learn how to integrate the library in an application.

### Performance

The kernels are vectorized (SSE2, AVX/AVX2, AVX-512, or a portable fallback)
and multithreaded with OpenMP. The kernel is picked at compile time from the
compiler flags; compile with e.g. `-march=native` (or `-mavx2`, `/arch:AVX2`)
to get the widest one your CPU supports. To force one, define
`TINYERODE_SIMD` before including the header (or set the `TINYERODE_SIMD`
CMake option):

| `TINYERODE_SIMD`           | Requires                     |
|----------------------------|------------------------------|
| `TINYERODE_SIMD_PORTABLE`  | nothing (any compiler/CPU)   |
| `TINYERODE_SIMD_SSE2`      | SSE2 (every x86-64 CPU)      |
| `TINYERODE_SIMD_AVX2`      | AVX/AVX2 (`-mavx2`)          |
| `TINYERODE_SIMD_AVX512`    | AVX-512F (`-mavx512f`)       |

The portable kernel uses GCC/Clang vector extensions, which the compiler maps
onto the target's vector unit (NEON, etc.), and plain scalar code elsewhere.
All kernels produce bit-identical results (as long as the compiler is not
allowed to fuse multiplies and adds, `-ffp-contract=off`).

Milliseconds per simulation step on a 24-core Threadripper PRO 9965WX, compared
to the previous implementation (OpenMP threads pinned with
`OMP_PROC_BIND=spread OMP_PLACES=cores`):

| Grid      | Previous, 1 thread | AVX-512, 1 thread | Previous, 24 threads | AVX-512, 24 threads |
|-----------|-------------------:|------------------:|---------------------:|--------------------:|
| 256x256   |  0.80              | 0.10  (7.7x)      | 0.10                 | 0.04  (2.6x)        |
| 512x512   |  2.92              | 0.54  (5.4x)      | 0.24                 | 0.065 (3.7x)        |
| 1024x1024 | 13.6               | 3.48  (3.9x)      | 0.83                 | 0.16  (5.0x)        |
| 2048x2048 | 52.4               | 16.5  (3.2x)      | 3.56                 | 1.50  (2.4x)        |

Large grids are limited by memory bandwidth rather than arithmetic. For
consistent multithreaded performance, pin the OpenMP threads (see above):
unpinned threads that the OS moves between cores lose their cached part of the
grid, and a thread delayed by another process stalls all the others.

To verify the kernels and reproduce these numbers, configure with
`-DTINYERODE_TEST=ON` and run `ctest` (checks every kernel against a plain
reference implementation, bit for bit, and runs a set of stability scenarios)
or `./run_bench_<kernel>` (`scalar`, `portable`, `sse2`, `avx2`, `avx512`).

### Stability

The simulation is designed to stay bounded for any time step and terrain:

 - Water velocity is computed from the mean depth over the step, which keeps
   water from travelling more than one cell per step (and is enforced in case
   a water callback adds water).
 - Sediment moves with the water flux between cells (a finite-volume upwind
   scheme), so it is conserved exactly and never becomes negative.
 - The carry capacity uses the sine of the slope angle, which is bounded, so
   cliffs cannot produce unbounded erosion.
 - Suspended sediment is returned to the terrain one to one at the end of a
   rainfall, regardless of the cell size.
