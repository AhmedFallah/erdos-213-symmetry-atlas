// erdos213_hunter.cpp
// Stage 2 Discovery Engine for Erdős Problem #213
// Features: Exact __int128 arithmetic, OpenMP parallelism, primitive filtering,
//           canonical deduplication, split-prime algebraic targeting, JSONL logging.
//
// Compile (Windows MinGW-w64 / Linux GCC):
//   g++ -O3 -march=native -std=c++20 -fopenmp erdos213_hunter.cpp -o erdos213_hunter.exe

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct Point {
    int64_t X;
    int64_t Y;
    int64_t a2;
    uint32_t a;
    uint32_t b;
};

struct VEntry {
    uint64_t q2;
    uint64_t r2;
    uint32_t v;
};

using CanonSig = std::vector<std::vector<uint64_t>>;

static bool is_squarefree(uint64_t n) {
    if (n == 0) return false;
    for (uint64_t p = 2; p * p <= n; ++p) {
        if (n % (p * p) == 0) return false;
        while (n % p == 0) n /= p;
    }
    return true;
}

static uint64_t mod_pow(uint64_t base, uint64_t exp, uint64_t mod) {
    unsigned __int128 res = 1;
    unsigned __int128 b = base % mod;
    while (exp > 0) {
        if (exp & 1) res = (res * b) % mod;
        b = (b * b) % mod;
        exp >>= 1;
    }
    return static_cast<uint64_t>(res);
}

static int legendre_neg_k(uint64_t k, uint32_t p) {
    uint64_t rem = k % p;
    if (rem == 0) return 0;
    uint64_t neg_k = (p - rem) % p;
    uint64_t r = mod_pow(neg_k, (p - 1) / 2, p);
    return (r == 1) ? 1 : -1;
}

static inline uint64_t isqrt128(unsigned __int128 n) {
    if (n == 0) return 0;
    uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<long double>(n)));
    if (r > 0) {
        r = static_cast<uint64_t>((r + n / r) >> 1);
        r = static_cast<uint64_t>((r + n / r) >> 1);
    }
    while (static_cast<unsigned __int128>(r + 1) * (r + 1) <= n) ++r;
    while (static_cast<unsigned __int128>(r) * r > n) --r;
    return r;
}

static inline uint64_t exact_dist(const Point& p1, const Point& p2, uint64_t k, uint64_t d) {
    __int128 dx = static_cast<__int128>(p1.X) - p2.X;
    __int128 dy = static_cast<__int128>(p1.Y) - p2.Y;
    unsigned __int128 M2 = static_cast<unsigned __int128>(dx * dx) +
                           static_cast<unsigned __int128>(k) * static_cast<unsigned __int128>(dy * dy);
    unsigned __int128 two_d2 = static_cast<unsigned __int128>(2) * d * d;
    unsigned __int128 max_M2 = two_d2 * two_d2;
    if (M2 == 0 || M2 > max_M2) return 0;
    uint64_t r = isqrt128(M2);
    if (static_cast<unsigned __int128>(r) * r != M2) return 0;
    if (r % (2 * d) != 0) return 0;
    return r / (2 * d);
}

static inline bool is_collinear(const Point& p1, const Point& p2, const Point& p3) {
    __int128 dx1 = static_cast<__int128>(p2.X) - p1.X;
    __int128 dy1 = static_cast<__int128>(p2.Y) - p1.Y;
    __int128 dx2 = static_cast<__int128>(p3.X) - p1.X;
    __int128 dy2 = static_cast<__int128>(p3.Y) - p1.Y;
    return dx1 * dy2 == dy1 * dx2;
}

static inline bool is_concyclic(const Point& p1, const Point& p2, const Point& p3, const Point& p4) {
    __int128 a1 = static_cast<__int128>(p2.a2) - p1.a2;
    __int128 x1 = static_cast<__int128>(p2.X)  - p1.X;
    __int128 y1 = static_cast<__int128>(p2.Y)  - p1.Y;

    __int128 a2 = static_cast<__int128>(p3.a2) - p1.a2;
    __int128 x2 = static_cast<__int128>(p3.X)  - p1.X;
    __int128 y2 = static_cast<__int128>(p3.Y)  - p1.Y;

    __int128 a3 = static_cast<__int128>(p4.a2) - p1.a2;
    __int128 x3 = static_cast<__int128>(p4.X)  - p1.X;
    __int128 y3 = static_cast<__int128>(p4.Y)  - p1.Y;

    __int128 det = a1 * (x2 * y3 - y2 * x3)
                 - x1 * (a2 * y3 - y2 * a3)
                 + y1 * (a2 * x3 - x2 * a3);
    return det == 0;
}

static void build_sieve(uint32_t max_n, std::vector<uint32_t>& sf, std::vector<uint32_t>& sq) {
    std::vector<uint32_t> spf(max_n + 1, 0);
    sf.assign(max_n + 1, 1);
    sq.assign(max_n + 1, 1);
    for (uint32_t i = 2; i <= max_n; ++i) {
        if (spf[i] == 0) {
            spf[i] = i;
            if (static_cast<uint64_t>(i) * i <= max_n) {
                for (uint32_t j = i * i; j <= max_n; j += i) {
                    if (spf[j] == 0) spf[j] = i;
                }
            }
        }
    }
    for (uint32_t i = 2; i <= max_n; ++i) {
        uint32_t p = spf[i];
        uint32_t prev = i / p;
        if (sf[prev] % p == 0) {
            sf[i] = sf[prev] / p;
            sq[i] = sq[prev] * p;
        } else {
            sf[i] = sf[prev] * p;
            sq[i] = sq[prev];
        }
    }
}

static void build_split_tau(uint32_t max_d, uint64_t k, std::vector<uint32_t>& split_tau) {
    split_tau.assign(max_d + 1, 1);
    std::vector<uint8_t> is_comp(max_d + 1, 0);
    for (uint32_t p = 2; p <= max_d; ++p) {
        if (is_comp[p]) continue;
        if (static_cast<uint64_t>(p) * p <= max_d) {
            for (uint32_t j = p * p; j <= max_d; j += p) is_comp[j] = 1;
        }
        if (p == 2) continue;
        if (legendre_neg_k(k, p) == 1) {
            for (uint32_t m = p; m <= max_d; m += p) {
                uint32_t tmp = m;
                uint32_t e = 0;
                while (tmp % p == 0) { tmp /= p; ++e; }
                split_tau[m] *= (2 * e + 1);
            }
        }
    }
}

struct SharedState {
    std::set<CanonSig> seen;
    std::ofstream out_file;
    bool has_file = false;
    bool primitive_only = true;
};

static bool record_solution(
    uint64_t k,
    uint64_t d,
    const std::vector<Point>& clique,
    SharedState& state
) {
    size_t n = clique.size();
    std::vector<std::vector<uint64_t>> inc(n);
    uint64_t g = 0;

    for (size_t i = 0; i < n; ++i) {
        inc[i].reserve(n - 1);
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            uint64_t dist = exact_dist(clique[i], clique[j], k, d);
            if (dist == 0) return false;
            g = (g == 0) ? dist : std::gcd(g, dist);
            inc[i].push_back(dist);
            inc[j].push_back(dist);
        }
    }
    if (state.primitive_only && g > 1) return false;

    for (auto& row : inc) std::sort(row.begin(), row.end());
    std::sort(inc.begin(), inc.end());

    bool is_new = false;
#ifdef _OPENMP
    #pragma omp critical
#endif
    {
        if (state.seen.insert(inc).second) {
            is_new = true;
            std::string line = "SOLUTION {\"n\":" + std::to_string(n) +
                               ",\"k\":" + std::to_string(k) +
                               ",\"d\":" + std::to_string(d) +
                               ",\"gcd\":" + std::to_string(g) +
                               ",\"points\":[";
            for (size_t i = 0; i < n; ++i) {
                if (i > 0) line += ",";
                line += "[" + std::to_string(clique[i].X) + "," + std::to_string(clique[i].Y) + "]";
            }
            line += "]}";

            std::cout << line << std::endl;
            if (state.has_file) {
                state.out_file << line << '\n';
                state.out_file.flush();
            }
            if (n >= 8) {
                std::cerr << "\n======================================================\n"
                          << "  *** HISTORIC DISCOVERY: n=" << n << " FOUND! k=" << k << " d=" << d << " ***\n"
                          << "======================================================\n" << std::endl;
            }
        }
    }
    return is_new;
}

static void dfs(
    std::vector<Point>& clique,
    const std::vector<uint32_t>& cands,
    const std::vector<Point>& pts,
    const std::vector<std::vector<uint32_t>>& adj,
    size_t min_target,
    uint64_t k,
    uint64_t d,
    SharedState& state,
    uint64_t& solutions_found
) {
    if (clique.size() >= min_target) {
        if (record_solution(k, d, clique, state)) {
            ++solutions_found;
        }
    }
    if (clique.size() + cands.size() < min_target) return;

    std::vector<uint32_t> next_cands;
    next_cands.reserve(cands.size());

    for (size_t i = 0; i < cands.size(); ++i) {
        if (clique.size() + (cands.size() - i) < min_target) break;

        uint32_t v_idx = cands[i];
        const Point& v = pts[v_idx];
        const auto& v_adj = adj[v_idx];

        next_cands.clear();
        for (size_t j = i + 1; j < cands.size(); ++j) {
            uint32_t w_idx = cands[j];
            if (!std::binary_search(v_adj.begin(), v_adj.end(), w_idx)) continue;

            const Point& w = pts[w_idx];
            bool ok = true;

            for (size_t p = 0; p < clique.size(); ++p) {
                if (is_collinear(clique[p], v, w)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;

            for (size_t p1 = 0; p1 < clique.size() && ok; ++p1) {
                for (size_t p2 = p1 + 1; p2 < clique.size(); ++p2) {
                    if (is_concyclic(clique[p1], clique[p2], v, w)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) next_cands.push_back(w_idx);
        }

        clique.push_back(v);
        dfs(clique, next_cands, pts, adj, min_target, k, d, state, solutions_found);
        clique.pop_back();
    }
}

static uint64_t solve_single_d(
    uint64_t k,
    uint32_t d,
    size_t min_target,
    const std::vector<uint32_t>& sf,
    const std::vector<uint32_t>& sq,
    SharedState& state
) {
    std::vector<VEntry> v_table[2];
    v_table[0].reserve(d / 2 + 1);
    v_table[1].reserve(d / 2 + 1);

    for (uint32_t v = 0; v < d; ++v) {
        uint32_t m1 = d - v;
        uint32_t m2 = d + v;
        uint32_t qa = sf[m1], ra = sq[m1];
        uint32_t qb = sf[m2], rb = sq[m2];
        uint32_t g = std::gcd(qa, qb);
        uint64_t q2 = static_cast<uint64_t>(qa / g) * (qb / g);
        uint64_t r2 = static_cast<uint64_t>(ra) * rb * g;
        v_table[v & 1].push_back({q2, r2, v});
    }

    auto cmp = [](const VEntry& a, const VEntry& b) {
        if (a.q2 != b.q2) return a.q2 < b.q2;
        return a.v < b.v;
    };
    std::sort(v_table[0].begin(), v_table[0].end(), cmp);
    std::sort(v_table[1].begin(), v_table[1].end(), cmp);

    std::vector<Point> pts_q1;
    std::vector<Point> pts_other;
    const uint64_t max_q2 = static_cast<uint64_t>(d) * d;
    const int64_t d2 = static_cast<int64_t>(d) * d;

    for (uint32_t u = d + 1; u <= 2 * d; ++u) {
        uint32_t m1 = u - d;
        uint32_t m2 = u + d;
        uint32_t qa = sf[m1], ra = sq[m1];
        uint32_t qb = sf[m2], rb = sq[m2];
        uint32_t gu = std::gcd(qa, qb);
        uint64_t q1 = static_cast<uint64_t>(qa / gu) * (qb / gu);
        uint64_t r1 = static_cast<uint64_t>(ra) * rb * gu;

        uint64_t gk = std::gcd(q1, k);
        unsigned __int128 tq2 = static_cast<unsigned __int128>(q1 / gk) * (k / gk);
        if (tq2 > max_q2) continue;
        uint64_t target_q2 = static_cast<uint64_t>(tq2);

        const auto& vt = v_table[u & 1];
        auto it = std::lower_bound(vt.begin(), vt.end(), target_q2,
                                   [](const VEntry& e, uint64_t val) { return e.q2 < val; });
        uint32_t max_v = 2 * d - u;

        for (; it != vt.end() && it->q2 == target_q2 && it->v <= max_v; ++it) {
            uint32_t v = it->v;
            uint64_t g12 = std::gcd(q1, target_q2);
            int64_t s = static_cast<int64_t>(
                static_cast<unsigned __int128>(r1) * it->r2 * g12
            );

            {
                uint32_t a = (u + v) >> 1;
                uint32_t b = (u - v) >> 1;
                int64_t X = d2 + static_cast<int64_t>(u) * v;
                int64_t a2 = static_cast<int64_t>(a) * a;
                pts_q1.push_back({X, s, a2, a, b});
                pts_other.push_back({X, -s, a2, a, b});
            }
            if (v > 0) {
                uint32_t a = (u - v) >> 1;
                uint32_t b = (u + v) >> 1;
                int64_t X = d2 - static_cast<int64_t>(u) * v;
                int64_t a2 = static_cast<int64_t>(a) * a;
                pts_other.push_back({X, s, a2, a, b});
                pts_other.push_back({X, -s, a2, a, b});
            }
        }
    }

    size_t sym_limit = pts_q1.size();
    std::vector<Point> pts;
    pts.reserve(sym_limit + pts_other.size());
    pts.insert(pts.end(), pts_q1.begin(), pts_q1.end());
    pts.insert(pts.end(), pts_other.begin(), pts_other.end());
    size_t N = pts.size();
    if (N + 2 < min_target) return 0;

    std::vector<std::vector<uint32_t>> adj(N);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            if (exact_dist(pts[i], pts[j], k, d) > 0) {
                adj[i].push_back(static_cast<uint32_t>(j));
            }
        }
    }

    Point A{0, 0, 0, 0, d};
    Point B{2 * d2, 0, d2, d, 0};

    uint64_t solutions_found = 0;
    std::vector<Point> clique;
    clique.reserve(16);
    clique.push_back(A);
    clique.push_back(B);

    std::vector<uint32_t> init_cands;
    for (size_t i = 0; i < sym_limit; ++i) {
        const auto& nbrs = adj[i];
        if (nbrs.size() + 3 < min_target) continue;

        const Point& pi = pts[i];
        init_cands.clear();
        for (uint32_t j : nbrs) {
            const Point& pj = pts[j];
            if (is_collinear(A, pi, pj)) continue;
            if (is_collinear(B, pi, pj)) continue;
            if (is_concyclic(A, B, pi, pj)) continue;
            init_cands.push_back(j);
        }

        clique.push_back(pi);
        dfs(clique, init_cands, pts, adj, min_target, k, d, state, solutions_found);
        clique.pop_back();
    }

    return solutions_found;
}

int main(int argc, char** argv) {
    uint64_t k = 2002;
    uint32_t d_min = 1;
    uint32_t d_max = 50000;
    size_t min_target = 7;
    uint32_t min_split_tau = 1;
    std::string out_path;
    bool primitive_only = true;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--k" && i + 1 < argc) k = std::stoull(argv[++i]);
        else if (arg == "--d-min" && i + 1 < argc) d_min = std::stoul(argv[++i]);
        else if (arg == "--d-max" && i + 1 < argc) d_max = std::stoul(argv[++i]);
        else if (arg == "--min-size" && i + 1 < argc) min_target = std::stoul(argv[++i]);
        else if (arg == "--min-split-tau" && i + 1 < argc) min_split_tau = std::stoul(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--allow-non-primitive") primitive_only = false;
        else {
            std::cerr << "Usage: " << argv[0]
                      << " --k <sf> --d-min <val> --d-max <val> --min-size <n>"
                      << " [--min-split-tau <T>] [--out <file.jsonl>] [--allow-non-primitive]\n";
            return 1;
        }
    }

    if (!is_squarefree(k)) {
        std::cerr << "[Error] k=" << k << " is NOT squarefree!\n";
        return 1;
    }
    if (d_min == 0 || d_min > d_max || d_max > 500000) {
        std::cerr << "[Error] Require 1 <= d_min <= d_max <= 500,000 (strict __int128 overflow safety).\n";
        return 1;
    }

    SharedState state;
    state.primitive_only = primitive_only;
    if (!out_path.empty()) {
        state.out_file.open(out_path, std::ios::app);
        state.has_file = state.out_file.is_open();
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> sf, sq;
    build_sieve(3 * d_max, sf, sq);

    std::vector<uint32_t> target_ds;
    if (min_split_tau <= 1) {
        target_ds.reserve(d_max - d_min + 1);
        for (uint32_t d = d_min; d <= d_max; ++d) target_ds.push_back(d);
    } else {
        std::vector<uint32_t> split_tau;
        build_split_tau(d_max, k, split_tau);
        for (uint32_t d = d_min; d <= d_max; ++d) {
            if (split_tau[d] >= min_split_tau) target_ds.push_back(d);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[Init] k=" << k << " | d in [" << d_min << ", " << d_max << "]"
              << " | min_split_tau=" << min_split_tau
              << " | selected diameters=" << target_ds.size()
              << " | init_time=" << std::chrono::duration<double>(t1 - t0).count() << " s\n";

    uint64_t total_unique = 0;
    uint64_t done = 0;
    uint64_t total_jobs = target_ds.size();

#ifdef _OPENMP
    std::cerr << "[Run] Launching on " << omp_get_max_threads()
              << " OpenMP threads | min_size=" << min_target << "\n";
    #pragma omp parallel for schedule(dynamic, 8) reduction(+:total_unique)
#endif
    for (size_t idx = 0; idx < total_jobs; ++idx) {
        uint32_t d = target_ds[idx];
        total_unique += solve_single_d(k, d, min_target, sf, sq, state);
#ifdef _OPENMP
        #pragma omp atomic
#endif
        ++done;
        if (done % 2500 == 0 || done == total_jobs) {
#ifdef _OPENMP
            #pragma omp critical
#endif
            std::cerr << "[Progress] k=" << k << " | " << done << " / " << total_jobs
                      << " diameters | unique hits=" << state.seen.size() << "\n";
        }
    }

    auto t2 = std::chrono::steady_clock::now();
    std::cerr << "[Done] k=" << k << " | unique primitive solutions: " << state.seen.size()
              << " | elapsed: " << std::chrono::duration<double>(t2 - t1).count() << " s\n";
    return 0;
}