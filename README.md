# XENO ZeroCopy-MoE

Route the Top-2 experts and execute the rest of a mixture-of-experts layer
in-register on the compressed weights, without materializing the full expert
tensor.

[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## What it does

- Keeps the weights pinned in Top15-4Bit (v7) form.
- Routes exactly on the gate, then decodes only the selected experts.
- Reported on the Linux run: `256 MiB -> 185.5 MiB`, routing exact Top-2,
  `11.92 ms -> 5.42 ms` (x2.20 to x3.56, up to x8.91 under memory pressure),
  `max|dy| = 1.78e-15`.

## Honest status

- `zerocopy_moe.c` is an **external reference source** from the Linux run: it is
  stored, not built or verified by this repo's CI.
- The speedup assumes row-wise stationarity or direct routing on gate weights.
- A simplified Top-2 MoE stage also exists inside the `omega` program of the
  parent project (4/4 stages, Top-2 exact).
- No GPU here; the reported numbers are CPU/Linux.

## Build

```bash
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -ffp-contract=off -fopenmp zerocopy_moe.c -lm -o zerocopy_moe
```

## License

MIT.
