# Erdos Problem #213: Symmetry Obstructions, Conformal Orbits, and Multi-Characteristic Integral 7-Point Sets

Archival C++20/OpenMP search engines, raw discovery logs, and standalone Python verifier for:
**Ahmed Falah Hassan**, *Euclidean and Conformal Symmetry Obstructions, Inversion Orbits, and Multi-Characteristic Integral 7-Point Sets for Erdos Problem #213* (December 2026).

## Instant Verification
Run the standalone exact verifier (Python standard library only, zero floating-point predicates):

    python verify_all.py

## Reproducing the Exact Certificates
- **C3-symmetric certificate (Theorem 5.1, k = 3):**

    g++ -O3 -march=native -std=c++20 -fopenmp erdos213_c3_sym_exact.cpp -o erdos213_c3_sym_exact
    ./erdos213_c3_sym_exact --U-max 3000000 --K-max 3000000

- **C2-symmetric certificates (Section 5.1):**

    g++ -O3 -march=native -std=c++20 -fopenmp erdos213_central_sym_exact.cpp -o erdos213_central_sym_exact
    ./erdos213_central_sym_exact --N 110 --k-max 200000 --out central_sym_exact_hits.jsonl

- **Additional engines:** `erdos213_hunter.cpp`, `erdos213_extender.cpp`, `erdos213_allk_hex.cpp`, `erdos213_arctan_v2.cpp`, `erdos213_arctan_v3.cpp`, `erdos213_sniper.cpp`.
- **Raw discovery logs:** `data/*.jsonl`.

## License
MIT License.
