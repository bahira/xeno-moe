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

## Verified here (WSL Ubuntu, 2 cores, gcc 13.3)

The file builds and runs with the command above:

```
[#7 ZeroCopy-MoE 8x8MiB=64MiB] T0_Pinned=16MiB (25%) | Top2_Match=2/2 EXACT (#5,#2)
| RawAll8=10.15 ms vs ZeroCopyMoE=13.95 ms (0.73x speedup!)
```

So the Top-2 routing is exact, but **the speedup does not reproduce on this
machine**: the zero-copy path is slower (0.73x). The reported 2.20-3.56x came
from the 8-core Linux run, and the configuration printed here (64 MiB of
weights, 16 MiB pinned) is not the one quoted in the report (256 MiB ->
185.5 MiB), so the two are not directly comparable. `max|dy|` is not printed by
this program, so it cannot be checked here.

Re-measured with a warm-up and best-of-5 inside the program (the original took
one cold sample). 5 runs, 2 threads: `1.03 0.87 0.93 0.85 1.08` (median ~0.93x);
3 runs, 1 thread: `1.19 0.94 0.91`. So the zero-copy path is at best at parity
with the raw path on 2 cores, usually slightly slower; it is **not**
consistently faster, and the reported 2.2-3.56x is not reproduced. The earlier
single-sample spread (0.39x-1.20x) was mostly cold-start noise.

## License

MIT.
