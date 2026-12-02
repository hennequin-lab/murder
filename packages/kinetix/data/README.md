# The level corpus

`levels/s`, `levels/m` and `levels/l` are the 74 handmade levels of
[FLAIROx/Kinetix](https://github.com/FlairOx/Kinetix), copied verbatim: 10 at
the `s` capacity, 24 at `m` and 40 at `l`. They are Kinetix's own content,
MIT licensed; `LICENSE.kinetix` is the reference's licence file.

Each file is a `flax` serialisation of three objects — `env_state`,
`env_params`, `static_env_params` — written as JSON. `doc/notes/04-levels-eval.md`
§1 is the schema and the reading rules, including the three fields a read
normalises. `Kinetix.Level_io` is the only code that knows the format.

Why they are here rather than fetched: they are the task set the reference's
results are reported on, they are small (2.6 MB of text), and a package whose
evaluation suites were unavailable by default would report nothing.
