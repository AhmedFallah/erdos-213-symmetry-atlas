// erdos213_allk_hex.cpp
// Characteristic-Agnostic (ALL-k) Exact Integral Point Set Harvester for Erdős #213
// Simultaneously searches EVERY squarefree characteristic k in [1, infinity)
// for each diameter d in [d_min, d_max] using exact 32-bit/128-bit arithmetic + OpenMP.
//
// Compile (Windows MinGW-w64 / Linux GCC):
//   g++ -O3 -march=native -std=c++20 -fopenmp erdos213_allk_hex.cpp -o erdos213_allk_hex.exe

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <utility>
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

struct KPair {
    uint64_t k;
    uint16_t u;
    uint16_t v;
};

using CanonKey = std::pair<uint64_t, std::vector<std::vector<uint64_t>>>;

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

struct SharedState {
    std::set<CanonKey> seen;
    std::map<uint64_t, uint64_t> hits_by_k;
    std::ofstream out_file;
    bool has_file = false;
    uint64_t hits_n6 = 0;
    uint64_t hits_n7plus = 0;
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
    for (size_t i = 0; i < n; ++i) inc[i].reserve(n - 1);

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            uint64_t dist = exact_dist(clique[i], clique[j], k, d);
            if (dist == 0) return false;
            g = (g == 0) ? dist : std::gcd(g, dist);
            inc[i].push_back(dist);
            inc[j].push_back(dist);
        }
    }
    if (g > 1) return false;  // primitive only

    for (auto& row : inc) std::sort(row.begin(), row.end());
    std::sort(inc.begin(), inc.end());

    bool is_new = false;
#ifdef _OPENMP
    #pragma omp critical
#endif
    {
        if (state.seen.insert({k, inc}).second) {
            is_new = true;
            state.hits_by_k[k]++;
            if (n >= 7) state.hits_n7plus++;
            else state.hits_n6++;

            std::string line = "SOLUTION {\"n\":" + std::to_string(n) +
                               ",\"k\":" + std::to_string(k) +
                               ",\"d\":" + std::to_string(d) +
                               ",\"gcd\":1,\"points\":[";
            for (size_t i = 0; i < n; ++i) {
                if (i > 0) line += ",";
                line += "[" + std::to_string(clique[i].X) + "," + std::to_string(clique[i].Y) + "]";
            }
            line += "]}";

            if (state.has_file) {
                state.out_file << line << '\n';
                state.out_file.flush();
            } else {
                std::cout << line << '\n';
            }
            if (n >= 7) {
                std::cerr << "\n==========================================================\n"
                          << " *** DIRECT n=" << n << " DISCOVERY! k=" << k << " d=" << d << " ***\n"
                          << "==========================================================\n" << std::endl;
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
    SharedState& state
) {
    if (clique.size() >= min_target) {
        record_solution(k, d, clique, state);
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
                if (is_collinear(clique[p], v, w)) { ok = false; break; }
            }
            if (!ok) continue;

            for (size_t p1 = 0; p1 < clique.size() && ok; ++p1) {
                for (size_t p2 = p1 + 1; p2 < clique.size(); ++p2) {
                    if (is_concyclic(clique[p1], clique[p2], v, w)) { ok = false; break; }
                }
            }
            if (ok) next_cands.push_back(w_idx);
        }

        clique.push_back(v);
        dfs(clique, next_cands, pts, adj, min_target, k, d, state);
        clique.pop_back();
    }
}

static void solve_k_bucket(
    uint64_t k,
    uint32_t d,
    size_t min_target,
    const KPair* begin_it,
    const KPair* end_it,
    const std::vector<uint32_t>& q1_arr,
    const std::vector<uint64_t>& r1_arr,
    const std::vector<uint32_t>& q2_arr,
    const std::vector<uint64_t>& r2_arr,
    SharedState& state
) {
    const int64_t d2 = static_cast<int64_t>(d) * d;
    std::vector<Point> pts_q1;
    std::vector<Point> pts_other;
    size_t m = static_cast<size_t>(end_it - begin_it);
    pts_q1.reserve(m);
    pts_other.reserve(3 * m);

    for (const KPair* it = begin_it; it != end_it; ++it) {
        uint32_t u = it->u;
        uint32_t v = it->v;
        uint32_t q1 = q1_arr[u - d - 1];
        uint32_t q2 = q2_arr[v];
        uint32_t g = std::gcd(q1, q2);
        int64_t s = static_cast<int64_t>(r1_arr[u - d - 1] * r2_arr[v] * g);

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

    size_t sym_limit = pts_q1.size();
    std::vector<Point> pts;
    pts.reserve(sym_limit + pts_other.size());
    pts.insert(pts.end(), pts_q1.begin(), pts_q1.end());
    pts.insert(pts.end(), pts_other.begin(), pts_other.end());
    size_t N = pts.size();
    if (N + 2 < min_target) return;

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
        dfs(clique, init_cands, pts, adj, min_target, k, d, state);
        clique.pop_back();
    }
}

int main(int argc, char** argv) {
    uint32_t d_min = 1;
    uint32_t d_max = 2500;
    size_t min_target = 6;
    std::string out_path = "allk_hex_pool.jsonl";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--d-min" && i + 1 < argc) d_min = std::stoul(argv[++i]);
        else if (arg == "--d-max" && i + 1 < argc) d_max = std::stoul(argv[++i]);
        else if (arg == "--min-size" && i + 1 < argc) min_target = std::stoul(argv[++i]);
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    if (d_min == 0 || d_min > d_max || d_max > 10000) {
        std::cerr << "[Error] Require 1 <= d_min <= d_max <= 10,000.\n";
        return 1;
    }

    SharedState state;
    if (!out_path.empty()) {
        state.out_file.open(out_path, std::ios::out);
        state.has_file = state.out_file.is_open();
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> sf, sq;
    build_sieve(3 * d_max, sf, sq);
    auto t1 = std::chrono::steady_clock::now();

    const size_t min_pairs_needed = (min_target >= 6) ? 2 : 1;
    std::cerr << "[Init] ALL-k exhaustive scan | d in [" << d_min << ", " << d_max
              << "] | min_size=" << min_target << " | out=" << out_path << "\n";

    uint64_t done = 0;
    uint64_t total_d = d_max - d_min + 1;

#ifdef _OPENMP
    std::cerr << "[Run] Launching on " << omp_get_max_threads() << " OpenMP threads...\n";
#endif

#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        std::vector<KPair> pairs;
        std::vector<uint32_t> q1_arr, q2_arr;
        std::vector<uint64_t> r1_arr, r2_arr;
        pairs.reserve(static_cast<size_t>(d_max) * d_max / 4 + 16);
        q1_arr.reserve(d_max);
        r1_arr.reserve(d_max);
        q2_arr.reserve(d_max);
        r2_arr.reserve(d_max);

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (uint32_t d = d_min; d <= d_max; ++d) {
            q1_arr.resize(d);
            r1_arr.resize(d);
            for (uint32_t u = d + 1; u <= 2 * d; ++u) {
                uint32_t m1 = u - d, m2 = u + d;
                uint32_t qa = sf[m1], qb = sf[m2];
                uint32_t g = std::gcd(qa, qb);
                q1_arr[u - d - 1] = (qa / g) * (qb / g);
                r1_arr[u - d - 1] = static_cast<uint64_t>(sq[m1]) * sq[m2] * g;
            }

            q2_arr.resize(d);
            r2_arr.resize(d);
            for (uint32_t v = 0; v < d; ++v) {
                uint32_t m1 = d - v, m2 = d + v;
                uint32_t qa = sf[m1], qb = sf[m2];
                uint32_t g = std::gcd(qa, qb);
                q2_arr[v] = (qa / g) * (qb / g);
                r2_arr[v] = static_cast<uint64_t>(sq[m1]) * sq[m2] * g;
            }

            pairs.clear();
            for (uint32_t u = d + 1; u <= 2 * d; ++u) {
                uint32_t q1 = q1_arr[u - d - 1];
                uint32_t max_v = 2 * d - u;
                for (uint32_t v = (u & 1); v <= max_v; v += 2) {
                    uint32_t q2 = q2_arr[v];
                    uint32_t g = std::gcd(q1, q2);
                    uint64_t k = static_cast<uint64_t>(q1 / g) * (q2 / g);
                    pairs.push_back({k, static_cast<uint16_t>(u), static_cast<uint16_t>(v)});
                }
            }

            std::sort(pairs.begin(), pairs.end(), [](const KPair& a, const KPair& b) {
                return a.k < b.k;
            });

            size_t n_pairs = pairs.size();
            for (size_t l = 0; l < n_pairs; ) {
                size_t r = l + 1;
                while (r < n_pairs && pairs[r].k == pairs[l].k) ++r;
                if (r - l >= min_pairs_needed) {
                    solve_k_bucket(
                        pairs[l].k, d, min_target,
                        pairs.data() + l, pairs.data() + r,
                        q1_arr, r1_arr, q2_arr, r2_arr, state
                    );
                }
                l = r;
            }

#ifdef _OPENMP
            #pragma omp atomic
#endif
            ++done;
            if (done % 250 == 0 || done == total_d) {
#ifdef _OPENMP
                #pragma omp critical
#endif
                std::cerr << "[Progress] " << done << " / " << total_d
                          << " diameters | unique n=6: " << state.hits_n6
                          << " | n>=7: " << state.hits_n7plus
                          << " | distinct k: " << state.hits_by_k.size() << "\n";
            }
        }
    }

    auto t2 = std::chrono::steady_clock::now();
    std::cerr << "\n[Done] ALL-k scan d in [" << d_min << ", " << d_max << "]"
              << " | unique n=6: " << state.hits_n6
              << " | unique n>=7: " << state.hits_n7plus
              << " | distinct k: " << state.hits_by_k.size()
              << " | elapsed: " << std::chrono::duration<double>(t2 - t1).count() << " s\n";

    std::vector<std::pair<uint64_t, uint64_t>> top_k(state.hits_by_k.begin(), state.hits_by_k.end());
    std::sort(top_k.begin(), top_k.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    std::cerr << "\n[Top 20 Most Fertile Characteristics k (by unique primitive n>=6 count)]:\n";
    for (size_t i = 0; i < std::min<size_t>(20, top_k.size()); ++i) {
        std::cerr << "  #" << (i + 1) << "  k=" << top_k[i].first << "  -> " << top_k[i].second << " set(s)\n";
    }
    return 0;
}