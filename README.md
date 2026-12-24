# DeepLearning-Hardware-Accelerator

Final-year project: hardware accelerator for Softmax and LayerNorm on FPGA.

Reference paper: R. Kim et al., "Hardware Accelerator for Approximation-Based Softmax and
Layer Normalization in Transformers", *Electronics* 2025, 14(12), 2337.
https://doi.org/10.3390/electronics14122337

**Main difference from the paper.** The paper works on 32-bit data, where e^x must be computed
(PLA). Our datapath is 8 bits, so after max-subtraction e^x has only a few dozen possible inputs and
can be read directly from a small precomputed table. From this branch on, the fixed-point Softmax
uses an exp LUT (ROM) instead of the PLA; the PLA is kept as the baseline for comparison. See
[Softmax exp: LUT instead of PLA](#softmax-exp-lut-instead-of-pla-8-bits).

## Division of work

- **C_Simulation/**: only the hardware-oriented approximations (no exact reference in C).
- **Python_Simulation/**: the exact NumPy reference, error metrics and plots. It calls the C
  library through `c_bridge.py` (ctypes, one call per batch).
- **Neural_Network/**: Transformer classifier for Fashion-MNIST, evaluated with the exact functions
  and with the C Softmax / LayerNorm (float and fixed point) on the same weights.

## Fashion-MNIST baseline

`TinyTransformer`: 49 patches of 4x4 + CLS, dim 64, 2 blocks, 4 heads, 72,074 parameters, trained
with the exact functions (15 epochs, seed 0). Softmax (attention + output) and the 5 LayerNorms can
each be swapped for the C approximation without touching the weights.

```sh
python Neural_Network/test_model.py       # model and function swap tests
python Neural_Network/train.py            # downloads the data, about 10 minutes on CPU
python Neural_Network/evaluate.py         # exact vs. C float      -> Results/fashion_mnist/        (~5 min)
python Neural_Network/evaluate_fixed.py   # exact vs. C fixed point -> Results/fashion_mnist_fixed/ (~8 min)
python Neural_Network/evaluate_softmax_lut.py  # exact vs. PLA vs. exp LUT -> Results/fashion_mnist_lut/
```

Test accuracy (10,000 images), exact functions: **88.42%**. One image is 0.01 points, and all
results are from one training seed, so differences of about +-0.1 points are noise.

### Float approximations

Softmax only (LayerNorm exact):

| h | Without max-subtraction | With max-subtraction |
| --- | --- | --- |
| 0.25 | 88.41% | 88.41% |
| 0.5 | 88.39% | 88.41% |
| 1 | 88.35% | 88.36% |
| 2 | 88.13% | 88.22% |
| 4 | 86.96% | 84.27% |
| 8 | 84.47% | 38.23% |

Why max-subtraction hurts at large h (`Python_Simulation/maxsub_bias.py`): after `x - max(x)` the
largest element is exactly 0, which is a PLA node, so its e^x is exact; every other element lies
inside a segment, where the chord overestimates e^x (h = 8: by about 48x on average). The largest
probability is therefore pulled down (mean 0.498 -> 0.098 at h = 8). Without max-subtraction the
largest element is overestimated like the others and the factors cancel.

LayerNorm only (Softmax exact), NR with x_0 = a:

| N | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy (exact 1/sigma) | 25.42% | 64.56% | 83.55% | 87.64% | 88.31% | 88.42% | 88.42% |

NR with x_0 = a converges fast only near a = 1. In this network var + eps is 0.004 to 1.8
(median 0.09 to 0.57 depending on the LayerNorm), so N = 3, the paper's timing point, costs
4.9 points here; N = 5 is enough. Reciprocal LUT at N = 8: 8 entries 88.32%, 32 entries 88.42%.

Both together, h = 1 (no max-subtraction), N = 5, LUT 32: 88.41%.

Softmax inputs in the exact run: attention [-12.34, 10.89], output [-8.51, 11.95], so the
[-16, 16] clamp was never active.

### Fixed point (8 bits)

Quantization only (approximations nearly exact: smallest valid h, N = 8, exact reciprocal):

| Bits | Softmax only | LayerNorm only | Both |
| --- | --- | --- | --- |
| 6 | 88.03% | 84.92% | 85.33% |
| 8 | 88.35% | 88.41% | 88.50% |
| 10 | 88.41% | 88.41% | 88.45% |
| 12 | 88.39% | 88.38% | 88.37% |

At 8 bits the quantization loss is within noise. Both functions at 8 bits, one parameter changed
from the base point h = 1, N = 5, LUT 32 (88.30%):

| Change | h 0.5 | h 2 | h 4 | N 3 | N 4 | N 6 | LUT 0 (exact) | LUT 8 | LUT 16 | LUT 128 | h 4 + N 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 88.47% | 88.10% | 83.35% | 83.19% | 87.41% | 88.31% | 88.33% | 88.00% | 88.14% | 88.53% | 60.43% |

h 4 + N 3 is the paper's timing point; with 8-bit data and max-subtraction it costs 28 points here.
The output Softmax in Q0.8 makes the top two probabilities equal in about 0.7% of the images
(`tied_top_fraction` in the CSV); argmax then takes the first.

### Softmax exp: LUT instead of PLA (8 bits)

**Why.** The paper approximates e^x by PLA because its data is 32 bits wide, so a table indexed
by the input is impossible. With 8-bit Q4.3 inputs and max-subtraction, the exponent argument is
z = -(max - x_j) with d = max - x_j an integer in 0..255, and e^z rounds to 0 for d > 60. So
every possible value of e^z fits in a ROM of 61 words of 10 bits (610 bits), computed offline:

- **PLA** (baseline): per element, a segment index, a read of Y_i and w_i, one multiply w_i * t
  and one add.
- **exp LUT**: per element, one ROM read at address d. No multiplier and no adder for e^x.

Measured on the network (LayerNorm exact, same weights and calibration, input format Q4.3 at both
Softmax sites, 10,000 test images; error vs. the exact Softmax of the same float input, in Q0.8 LSBs):

| e^x | Reciprocal | Accuracy | Agreement with exact | Attention err mean / max | Output err mean / max |
| --- | --- | --- | --- | --- | --- |
| exact (float) | exact | 88.42% | 100% | 0 / 0 | 0 / 0 |
| PLA h = 1 | exact | 88.31% | 99.06% | 0.377 / 14.26 | 0.436 / 14.98 |
| exp LUT | exact | 88.34% | 99.28% | 0.310 / 7.89 | 0.243 / 9.07 |
| PLA h = 1 | LUT 32 | 88.30% | 99.08% | 0.377 / 14.38 | 0.601 / 15.58 |
| exp LUT | LUT 32 | 88.30% | 99.30% | 0.311 / 8.78 | 0.348 / 9.24 |

**Conclusion.** Accuracy does not separate the two methods (differences of 1 to 4 images, within
noise). The LUT has lower error (max error about halved, mean error lower at both sites) and
needs no arithmetic for e^x, so for an 8-bit datapath it is the more efficient choice. With the
LUT, the reciprocal LUT (32 entries) becomes the larger error source at the output.
Not measured yet: the logic-element count on the FPGA for each option.

### Softmax 1/S: reciprocal ROM instead of run-time computation (measured on K5)

**What changed.** `recip_fixed()` computed the "LUT 32" entry at run time in double precision
(soft-float on rv32i: two double divisions, two additions, conversions). The exp-ROM Softmax now
takes 1/S from a constant ROM, `SM_RECIP_ROM` (`softmax_recip_lut.h`, generated by
`gen_exp_lut.py`): R[i] = round(2^8 / (1 + (i + 0.5) / 32)), i = the 5 bits below the leading
one of S. Run time: leading-one detect, shift, one ROM read. Size 0 is kept as an exact
integer reference, r = round(2^(8+p) / S), which needs a divider.
The results are bit-exact with the previous code: r and k match for every S up to 2^23.
`recip_fixed()` is unchanged and still used by LayerNorm.

**Verified in the K5 ELF.** On the ROM path `softmax_lut_batch` makes no call and has no
division instruction. Its only calls, `__divdi3` and `__moddi3`, are on the size-0 path.
`recip_fixed()` and the double routines it used are no longer linked. The double routines
that remain are used only by `printf` in `main`.

**K5 cycles** (`softmax_lut_batch` call only, 8 test vectors, n = 1..50, total over the 8;
per vector in `Results/k5_softmax_cycles/cycles.csv`). All these figures are software vs.
software on the K5 processor, with no hardware accelerator:

| 1/S | Before (double) | After | Saving | Speedup |
| --- | --- | --- | --- | --- |
| exact, size 0 | 29,010 | 16,440 (integer division) | 43.3% | 1.76x |
| LUT 32 | 35,124 | 11,066 (ROM) | 68.5% | 3.17x |

The saving is approximately constant per row (about 2,850-3,230 cycles for the ROM, 1,450-1,730
for integer division), so it is largest for short rows: 91.6% at n = 1, 49-56% at n = 50. After
the change the ROM path is 1.49x faster than integer division.

**K5 simulation (after the change):** Softmax ROM 8/8 and integer division 8/8 bit-exact with the
PC library, and the LayerNorm regression 7/7 (its build is bit-identical to the one before the
change): 23/23 vectors, no errors or mismatches.

**Memory.** Both ROMs are `static const` in `.rodata`, which K5 places in DMEM (0x00100000).
Together they are 866 logical bits, and the C implementation on K5 stores them in 154 B:

| ROM | Logical size | Stored on K5 | Address (K5 build) |
| --- | --- | --- | --- |
| exp, `SM_EXP_LUT` | 61 x 10 bit = 610 bit | 122 B (61 x uint16, 62% used) | 0x00100cd0 |
| reciprocal, `SM_RECIP_ROM` | 32 x 8 bit = 256 bit | 32 B (32 x uint8) | 0x00100cb0 |

In HW each ROM is exactly its logical width. The actual FPGA resource use is not measured yet;
it will be checked after the Verilog implementation and synthesis.
**Code size:** the K5 `.text` grew by 1,220 B. `__divdi3` and `__moddi3` (about 3.3 KB) are
linked for the size-0 reference path, and about 2.75 KB of double routines were removed. The
recip size is a run-time argument, so the size-0 code is also present in the size-32 build.
It does not affect the ROM path's cycles.

## Softmax approximation, floating point

| Item | Source |
| --- | --- |
| e^x by PLA on [-16, 16], uniform segments of width h | [PAPER] Sec. 4.1 |
| Chord coefficients (line through e^{x_i} and e^{x_{i+1}}) | **Our reconstruction**: the paper does not publish its coefficients; chord reproduces its 8.62% at h = 1 |
| Clamping of inputs outside [-16, 16] | Our decision (not specified in the paper) |
| Division as multiply by 1/S | [PAPER] Sec. 5.3 |
| 1/S exact (no reciprocal LUT yet) | Our decision for this stage, to isolate the PLA error |
| Optional max-subtraction (`subtract_max`, default off) | Our addition, not in the paper |

`h` must divide 32 (e.g. 0.25, 0.5, 1, 2, 4, 8).

## LayerNorm approximation, floating point

| Item | Source |
| --- | --- |
| sqrt(var + eps) by Newton-Raphson, x_0 = a, N iterations | [PAPER] Sec. 4.2 |
| Mean and variance exact | [PAPER] FSM states LN_MEAN, LN_VAR |
| 1/sigma from a reciprocal LUT, then multiply | [PAPER] Sec. 5.3 (LUT over [0, 2]; size not given) |
| LUT indexed by the mantissa of sigma (v = m * 2^k, m in [1, 2)), `size` bins | Our design: one small table for any range, error at most about 1 / (2 size) |
| eps added to the variance | Our decision, to match nn.LayerNorm and reuse the trained weights |

The same mantissa LUT is used for 1/S in the fixed-point Softmax.
Sweep: `python Python_Simulation/compare_layernorm.py` -> `Results/layernorm_float/`.

## Fixed point

`C_Simulation/include/fixed_approx.h` documents the integer datapath of both functions step by step.

| Item | Source |
| --- | --- |
| Inputs, outputs and every multiplier input `bits` wide (8); wider accumulators allowed | Project requirement |
| Power-of-two scales, formats calibrated per signal on 2,000 training images | Our design |
| Round half up, saturation whenever a value returns to `bits` | Our design |
| Softmax: max-subtraction always on (e^x on [-16, 16] would need ~46 bits) | Our design |
| Softmax: PLA in offset form `Y_i + w_i * t`, Y_i only added (Q0.16), w_i and t 8 bits | Our design (same chord function); baseline |
| Softmax: exp ROM `T[d] = round(e^(-d/8) * 2^10)`, d = 0..60, 0 beyond (`softmax_exp_lut.h`, generated by `gen_exp_lut.py`) | Our design, replaces the PLA in [PAPER] Sec. 4.1 for 8-bit data |
| Softmax: reciprocal ROM `R[i] = round(2^8 / (1 + (i + 0.5)/32))`, 32 x 8 bit, index = 5 bits below the leading one of S (`softmax_recip_lut.h`) | Our design; replaces the run-time `recip_fixed()` for Softmax |
| Softmax output unsigned Q0.8: 1.0 is not representable (n = 1 gives 254/256) | Consequence of the format |
| LayerNorm: NR on a wide variance, one integer divider per iteration | [PAPER] divider in the sqrt module; widths ours |

`python Python_Simulation/test_fixed_c.py` checks the C integer code bit-exactly against an
independent NumPy model (`fixed_point.py`) for 6 to 12 bits and all h, N, LUT sizes used.

## Build and run (Windows)

Requires GCC (MSYS2 UCRT64: `pacman -S mingw-w64-ucrt-x86_64-gcc make`). From Git Bash or the
MSYS2 terminal:

```sh
cd C_Simulation
mingw32-make          # builds build/dlha_approx.dll and the C sanity test
mingw32-make test     # runs the C sanity tests
cd ..
python Python_Simulation/c_bridge.py        # smoke test through ctypes
python Python_Simulation/test_softmax_c.py   # C vs. Python model, edge cases, paper's 8.62% at h=1
python Python_Simulation/compare_softmax.py  # h sweep vs. exact Softmax -> Results/softmax_float/
python Python_Simulation/test_layernorm_c.py # C LayerNorm vs. Python model
python Python_Simulation/test_fixed_c.py     # C fixed point vs. NumPy model, bit-exact
```

| Python file | Role |
| --- | --- |
| `softmax_reference.py` | Exact Softmax (golden reference); NumPy chord-PLA model used only to verify the C code |
| `layernorm_reference.py` | Exact LayerNorm (golden reference); NumPy NR and reciprocal models used only to verify C |
| `fixed_point.py` | Quantize / dequantize, format choice; NumPy mirrors of the C integer datapath (verification only) |
| `gen_exp_lut.py` | Generates the Softmax ROM headers `C_Simulation/include/softmax_exp_lut.h` and `softmax_recip_lut.h` |
| `metrics.py` | MAE, max abs, RMSE, relative error (entries above a threshold), sum error, KL, TV, argmax match |
| `test_softmax_c.py`, `test_layernorm_c.py`, `test_fixed_c.py` | Correctness tests of the C library |
| `compare_softmax.py` | Sweep over h and max-subtraction on 6 input distributions (seed 0): CSV + plots |
| `compare_layernorm.py` | Sweep over N and LUT size at 5 input scales: CSV + plots |
| `maxsub_bias.py` | Shows why max-subtraction hurts at large h |

From Python:

```python
from c_bridge import softmax_approx, pla_exp
y = softmax_approx(x, h=1.0)       # x: shape (n,) or (rows, n), float64
e = pla_exp(x, h=4.0)
```
