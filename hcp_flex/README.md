# Flexible HCP search

The bundled integer certificate proves **m₁(ℝ³) > 0.099502216882844**. The supplied v2 rounded density was about 0.099236206240657. The absolute gain is 0.000266010642187, about 0.2681% relative. This package makes no claim of global optimality or literature priority.

The four-page METHOD.pdf gives the construction and proof. In particular it explains why one chamber covers the entire body, why changing the separating normals is valid, and why the volume calculation is a lower bound. All inputs needed to check this result are here. The old archive, compilers and external solvers are unnecessary for the standard commands.

## Get started

Unzip the archive and open a terminal in the directory containing this README. Use Python 3.10 or newer. A virtual environment is recommended. On Linux or macOS, run the following.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py --target 0.099502216882844
python search.py
```

On Windows PowerShell the corresponding commands are

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe verify.py --target 0.099502216882844
.venv\Scripts\python.exe search.py
```

Verification alone requires just NumPy. The main result is in `strict_lower_bound`. The verifier ignores the stored JSON report and checks the integer geometry from scratch. The exact rational lower bound is

```
17711541608994996761701549 / 178001477392697784017339526
```

The default search is a short new experiment starting from a spherical support function and the v2 rounded parameter. It took about 10 seconds on the development machine. At level 240 it verified 0.099501222866654. The much finer level 1100 produced the headline result. Durations and the last digits of a fresh optimization vary with hardware and libraries. The integer certificate can be checked independently of these differences.

## Send the result back

The default search writes **run/share.zip** after each verified level. Upload that single file in the chat. It contains the best certified chamber, the floating state for further optimization, the history of tested levels and the code used to run the search. The program makes no uploads. With a custom `--out`, look for `share.zip` in that directory. To check a shared run after extracting it, use `python code/verify.py wedge.npz` from its root.

## Continue the best supplied shape

To try for a stronger result, start with the stored level-1100 search state and refine it. The following command is a larger CPU and memory job. Allow several GB of free memory. The output to share will be **finer/share.zip**.

```bash
python search.py --start example/state.npz --levels 1300 --iterations 30 --out finer
```

If memory permits, add another level later by repeating the command with the list expanded and `--resume`.

```bash
python search.py --start example/state.npz --levels 1300,1500 --iterations 30 --out finer --resume
```

Results are selected among the completed levels of that run. A new run can score below the bundled example, which is always retained separately. Refinement has shown diminishing returns. The gain from level 810 to 1100 was about 0.000000041. A material further jump may require new geometric freedom such as varying the relative horizontal offset of layers. That would require new separation checks.

For a smaller job starting from the bundled supports, try `--levels 240,360` instead. This interpolates down to a coarser mesh. In all cases use a new output directory or resume the original command. Existing unrelated directories are refused.

## Reproduce or inspect the experiments

| Command | Purpose |
|---|---|
| `python verify.py` | Check all constraints and the determinant sum of the main witness |
| `python verify.py example/small.npz --exhaustive` | Check a 4,336-point witness over 0.09949532 by direct quadratic enumeration |
| `python verify.py example/fixed.npz` | Read `fixed_v2_geometry_bound` for the exact old-centre comparison |
| `python rebuild.py` | Recreate a witness from stored level-1100 supports and verify it, without fitting |
| `python -m unittest -v test_flex.py` | Test the orbit formula, gradients, tree, exhaustive check and invalid inputs |
| `python search.py --resume` | Recheck and finish the default run |
| `python search.py --help` | List all options |

To replay the full multilevel search from scratch use

```bash
python search.py --levels 24,48,90,150,240,360,540,810,1100 --iterations 95,95,95,95,95,95,55,45,16 --out replay
```

For the controlled comparison keeping v2's rounded HCP geometry, use

```bash
python search.py --geometry fixed --levels 24,48,90,150,240,360 --out fixed_run
```

The fixed optimizer sets a = b = 0.4570911548 and sin(theta) = 1/sqrt(3). The verifier gives two entries. `fixed_v2_geometry_bound` uses exactly D = 1.9141823096 and H = D sqrt(2/3), while `strict_lower_bound` uses rational separators fitted to the rounded vertices. The two are slightly different. A null fixed value means the fixed placement did not pass the extra check. The optional `--geometry equal` fits one common offset with regular HCP cuts. The default `free` fits two offsets and the tilt. The search does not require any truncated-ball core.

The optimizer uses finite width constraints, so `relaxed_score` can be infeasible. It is never used as a proved density, an upper bound on the full problem, or a basis for selecting the best certificate. Each level is repaired and certified independently. The state used for interpolation stores support offsets before repair. The witness contains the accepted integer points after repair. A level can be certified even if its optimizer hit the iteration cap.

## Recovery, files and resources

- Each level has a directory with `state.npz`, `wedge.npz` and `result.json`. Each search records its settings in `config.json`. The results are summarized in `results.json`.
- Intermediate support values are checkpointed every 20 optimizer steps and before certification. Press Ctrl+C and repeat the same command with `--resume`. The unfinished level restarts L-BFGS-B with a new iteration budget from the latest saved offsets, or from the previous level if no checkpoint was reached. Earlier verified levels are rechecked. Use one process per output directory.
- Large levels use roughly quadratic storage in the level parameter. The standard verifier uses integer pruning. The Python `--exhaustive` option takes quadratic time in the number of points and is intended for small witnesses. The optional faster C++ audit below is suitable for the main file.
- Development versions were Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 on x86-64 Linux. The search limits BLAS thread counts to one per process. No GPU is used.
- The proof source is METHOD.tex. Recompile with pdflatex, using the supplied section.pdf. Regenerating just that plot with `python section_plot.py` also needs Matplotlib.

## Independent direct scan of the main diameter

This optional C++17 program enumerates every unordered pair including self-pairs and the cone centre, with no pruning. It only checks diameter. Run the Python verifier as well. For a Linux machine with GCC, use

```bash
g++ -O3 -std=c++17 -march=native -fopenmp audit.cpp -o audit
OMP_NUM_THREADS=4 python audit.py
```

Omit `-fopenmp` for a serial build. The expected result is 181645644216 pairs and maximum squared distance 749999998104608220/750000000000000000. The recorded independent scan is in example/audit.json.

## Certificate format

The NPZ has signed int64 arrays `points`, `triangles` and `parameters`. The last array is [version, T, d, h, k, l]. T = 500000000. A row (X,Y,Z) denotes (X/T, Y/(sqrt(3)T), Z/T). Triangles use zero-based indices. The two spacings are d/T and h/T. The rational tilt parameter k/l is tan(theta/2)/sqrt(3). The verifier uses exact integer comparisons, a closed oriented surface and a degree-one ray check. See METHOD.pdf for the underlying argument.
