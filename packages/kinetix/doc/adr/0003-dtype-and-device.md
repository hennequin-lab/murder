# 3. Payload and device polymorphism, and which fields are integers

Status: accepted (design pass).

## Context

Kinetix runs in `float32` because JAX does by default, and its JSON records
`float32` numbers. `mjc` runs `float64` by default and can cast a model to
`float32`. A 2-D world is cheap enough that either is defensible, and a GPU
would want the batch on a device while the level file stays on the host.

## Decision

Every record of numbers is `('a, 'd) t`: `'a` the payload (a tensor at some
dtype) and `'d` the device set, with `[@@deriving ptree]` so that `Rune`
transformations walk it. Each module names its instantiated alias
`('s, 'd) x = ((float, 's, 'd) Nx.t, 'd) t`, and two functions, `cast` and
`place`, are the only ones that know about dtype and device. The loader
produces `float32`, which is what the files hold.

Fields split three ways, and the split is the subtle part:

- **payload `'a`** — everything continuous: positions, velocities, masses,
  gains, flags. A flag is a 0/1 *float*, because a `cast` must be able to turn
  a `float64` world into a `float32` one, and an int field cannot be cast.
- **`'d Nx.int32_t`** — indices, counters and modes: `a_index`, `b_index`,
  `object_index`, `n_vertices`, `collision_mode`, the roles, the motor and
  thruster bindings, `timestep`.
- **`'d Nx.bool_t`** — not used; the reference's bools are 0/1 floats here, for
  the same reason as flags.

## Why

An index is used for a gather (`Nx.take`), and a gather needs an integer. If
`a_index` were a float payload, every gather would need a cast at the call site
*and* the index would move under `cast`, which is wrong. Conversely a flag that
was an `int32` would make `cast` partial: `Nx.cast` cannot produce an int, so
`Body.cast` would have to copy the field and every future flag would need the
same special case. `mjc` already made this exact split (`'d Nx.int32_t` for
`contact_geom`, a float for `jnt_limited`); this ADR makes it a rule.

## Cost

The type noise of `('s, 'd)` on every signature, and `cast`/`place` are
hand-written per record instead of a `map`. Both are visible in the diff of
`lib/body.ml`; both are paid once.
