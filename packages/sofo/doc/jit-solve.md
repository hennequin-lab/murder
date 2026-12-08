# Why the subspace solve is eager, not compiled

`Sofo.Optim.coordinates` solves the damped sketched system

```
z = Qᵀ U (S + γI)⁻¹ Uᵀ (Q c)     Q G̃ Qᵀ = U S Uᵀ     ΘᵀΘ = L Lᵀ     Q = L⁻¹
```

eagerly with `Nx.cholesky` + `Nx.solve_triangular` (whitening) and `Nx.eigh`
(diagonalisation), and `Optim.step_jit`, `Optim.update_jit`, `update_sketch`
and `step` all run it eagerly in between compiled `Rune.jit` sketch and shift
programs.

## What each side computes

Under `Rune.jit`, `Nx.eigh` lowers to a graph of Jacobi rotations
(`packages/rune/lib/lower_linalg.ml`) at a fixed sweep count on a GPU, and
`Nx.svd` lowers to one-sided Jacobi rotations. Jacobi does `O(k³)` work per
sweep and needs tens of sweeps of small launches, which makes both compilation
and replay slow at `k = 128..512`.

An eager backend runs LAPACK/blocked routines instead: `nx.cpu` runs LAPACK
ports, while `nx.cuda` and `nx.amd` run cyclic Jacobi up to order 32 and
tridiagonal divide-and-conquer (`eigh`) or Cholesky (`cholesky`) past it. Note
also that `Nx.eigh` on the symmetric `G̃` is ~10× faster than `Nx.svd` on
`nx.amd` (`Nx.svd` uses bidiagonalisation and recorded QR sweeps).

Measured on this machine (Intel i9-9900K host, Radeon AI PRO R9700 / gfx1201
through `nx.amd`, OCaml 5.5.2), in `float64`:

### Subspace solve (`Sofo.Optim.coordinates`, `Relative_from_top 1e-6`, `Inverse`)

| k   | eager host (`nx.cpu`) | eager GPU (`nx.amd`) | GPU→host→GPU roundtrip | `Rune.jit` GPU (compile / replay) | `nx.amd` `svd` |
| --- | --------------------- | -------------------- | ---------------------- | --------------------------------- | -------------- |
| 32  | 0.10 ms               | 1.8 ms               | 0.24 ms                | 191 ms / 7.0 ms                   | 9.5 ms         |
| 64  | 0.38 ms               | 6.0 ms               | 0.76 ms                | 180 ms / 24.2 ms                  | 13.8 ms        |
| 128 | 1.59 ms               | 6.8 ms               | 2.02 ms                | 227 ms / 62.2 ms                  | 36.5 ms        |
| 256 | 5.8 ms                | 13.9 ms              | 6.54 ms                | 494 ms / 110.4 ms                 | 107.1 ms       |
| 512 | 22.3 ms               | 43.2 ms              | 23.7 ms                | 976 ms / 658.0 ms                 | 407.1 ms       |

At `k = 512`, eager `Nx.eigh` is 15× faster on GPU (29× on a Lorenz GGN at
22.4 ms, 25.3 ms on a 530k-param MLP GGN including Cholesky whitening) and ~30×
faster on host than `Rune.jit` replay, without paying ~1 s to compile.

### Whitening (`ΘᵀΘ = L Lᵀ`, `Q = L⁻¹`)

Previously, `sketch_jit` whitened `gram = ΘᵀΘ` inside `Rune.jit` with 16
Newton–Schulz steps (`inverse_sqrt_ns`), while eager paths used `Nx.eigh`. At
`k = 512`, Newton–Schulz added ~34–41 ms inside `sketch_jit` (32 `512×512`
`float64` matmuls) and failed on moderately ill-conditioned custom tangent sets.

Whitening eagerly by Cholesky (`L = cholesky gram`, `Q = solve_triangular L I`)
differs from `(ΘᵀΘ)^{-1/2}` only by an orthogonal rotation, which cancels out in
`U (S + γI)^{-p} Uᵀ` and `Qᵀ z_w` (measured relative difference `5e-13`):

| k   | eager host Cholesky+tri | eager GPU Cholesky+tri | eager `eigh` (host / GPU) | `Rune.jit` NS(16) on GPU |
| --- | ----------------------- | ---------------------- | ------------------------- | ------------------------ |
| 128 | 0.19 ms                 | 1.20 ms                | 1.74 ms / 9.40 ms         | 5.39 ms                  |
| 256 | 0.32 ms                 | 2.79 ms                | 6.08 ms / 19.06 ms        | 9.81 ms                  |
| 512 | 1.80 ms                 | 5.72 ms                | 23.78 ms / 44.40 ms       | 40.97 ms                 |

Removing Newton–Schulz from `sketch_jit` cut a Lorenz `k = 512` sketch from
108 ms to 73.6 ms.

## Where the eager solve runs

`update_jit` (and `step_jit`) inspects `Nx.Devices.has_kernels` on the
parameters' device set:

- When the set has eager kernels (`nx.cpu`, `nx.amd`, `nx.cuda`), `coordinates`
  runs directly on the device where `gram`, `ggn`, and `c` already lie. On a
  530k-parameter MLP at `k = 512`, GPU Cholesky + `eigh` takes 25.3 ms vs
  33.0 ms for a host round-trip, and keeps the pipeline on-device.
- When the set has no eager kernels (a GPU minted without `~kernels`), `update_jit`
  copies the `k`-sized tensors (`gram`, `ggn`, `c`) to `Nx.Host.on`, solves
  there, and moves the `k`-vector `z` back to the device for the compiled shift.

Neither choice is exposed as a user-facing option.
