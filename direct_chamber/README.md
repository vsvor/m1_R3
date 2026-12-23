# Direct chamber optimization and exact packing certificates

See direct_chamber.pdf (LaTeX source included). Work in this directory. These are
lower bounds for the density of a periodic set avoiding distance one in 3D.
The upper estimates in upper/ apply only with the specified periods, directed
separating normals and component hypotheses. They are NOT upper bounds for m1.

## Verification, no search required

Python 3.9+ standard library, no SciPy needed:

    python3 check.py body.txt --exhaustive
    python3 compare_check.py
    python3 check.py fixed.txt
    python3 check.py improved.txt
    python3 upper/check_both.py

For the large files we recommend the following faster alternatives on Linux
with g++ (C++17 and __int128). Allow several GB of RAM. Run one at a time:

    python3 fast_check.py fixed.txt
    python3 fast_check.py improved.txt

The exact Python verifier check.py and numerical generator generate.py are
unchanged from the supplied certificate. fast_check.py replaces only the integer
tree for diameter with verify_distance.cpp. Do not use --exhaustive for the
largest body: it would loop over 89 billion pairs in Python. The accelerated
checker is the one used for the largest body. The supplied body was checked
exhaustively and its generator reproduced it byte for byte. compare_check.py
runs all geometric checks on the two 216-band controls; it replaces the
original 0.0995 reporting threshold with each control's own stricter digits.
The upper verifier uses rational arithmetic and the saved dual, no LP solver.

| Point file | Strict lower bound |
|---|---:|
| comparisons/trial-old216.txt | 0.099495196276744 |
| comparisons/trial-fresh216.txt | 0.099500488461475 |
| body.txt (supplied) | 0.099501271410833 |
| stages/insertions.txt | 0.099502012309531 |
| fixed.txt (same periods and normals as body.txt) | 0.099502096091190 |
| stages/add512.txt | 0.099502123766516 |
| improved.txt | 0.099502183945151 |

## Reproducing the searches, optional

Linux, Python with NumPy and SciPy, and a C++17 compiler. Tested with
Python 3.12, NumPy 2.3.5, SciPy 1.17.0. Select fresh output names.
For a quick experiment starting from the supplied file:

    python3 insert.py body.txt myinsert.txt --passes 2
    python3 fast_check.py myinsert.txt

For the best body use the saved 512-band intermediate stages/c512.txt
as the input to insert.py, or rebuild it as follows:

    g++ -std=c++17 -O3 -fPIC -shared near.cpp -o near.so
    python3 refine.py body.txt my512.txt --bands 512 --margin 3.3 --step 5 --iterations 8 --A .45810 --F .45249 --delta .02193
    python3 insert.py my512.txt mybest.txt --passes 2
    python3 fast_check.py mybest.txt

For comparison, the best fixed-spacing run (saved intermediate stages/c480.txt):

    python3 refine.py body.txt my480.txt --bands 480 --step 3.5 --margin 2.8 --iterations 29
    python3 insert.py my480.txt myfixed.txt --passes 1
    python3 fast_check.py myfixed.txt

To repeat the supplied search or the two controls after compiling near.so:

    python3 generate.py replay.txt
    python3 compare.py old
    python3 compare.py fresh

The comparison writes trial-*.txt in the current directory. The archived
controls remain in comparisons/. Parameters A,F in refine.py are distances
to the physical horizontal and slant support planes; delta in radians is
subtracted from asin(sqrt(2/3)) to obtain the normal's elevation. The final
integer header determines the actual periods and slope. The 512-band run
stopped the linearized search at 8 steps, then shrank the endpoints of
remaining conflicts before rounding. Unrounded solver scores and intermediate
meshes are not certificates. Floating-point searches may differ across
platforms. Always verify the final point file. For larger gains the most
useful next experiments are to vary the contact directions and site pattern,
not simply repeat identical deterministic runs.

