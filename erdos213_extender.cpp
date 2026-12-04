// erdos213_extender.cpp
// Linear-Streaming Rational-Denominator Extender for Erdős Problem #213
// Given m-point seeds rotated onto a short base edge d0, tests rational extensions
// with denominator q in [q_min, q_max] using O(U) Heronian factor-splitting.
// Catches both NEW 7-point sets (hits >= 6) and HISTORIC 8-point sets (hits == 7).
//
// Compile (Windows MinGW-w64 / Linux GCC):
//   g++ -O3 -march=native -std=c++20 -fopenmp erdos213_extender.cpp -o erdos213_extender.exe

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct Seed {
    std::string label;
    uint64_t k;
    uint64_t d0;
    uint64_t D0;
    std::vector<int64_t> X;
    std::vector<int64_t> Y;
};

struct VEntry {
    uint64_t q2;
    uint64_t r2;
    uint32_t v;
};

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

static inline uint64_t exact_dist_unbounded(
    int64_t x1, int64_t y1, int64_t x2, int64_t y2, uint64_t k, uint64_t d
) {
    __int128 dx = static_cast<__int128>(x1) - x2;
    __int128 dy = static_cast<__int128>(y1) - y2;
    unsigned __int128 M2 = static_cast<unsigned __int128>(dx * dx) +
                           static_cast<unsigned __int128>(k) * static_cast<unsigned __int128>(dy * dy);
    if (M2 == 0) return 0;
    uint64_t r = isqrt128(M2);
    if (static_cast<unsigned __int128>(r) * r != M2) return 0;
    uint64_t two_d = 2 * d;
    if (r % two_d != 0) return 0;
    return r / two_d;
}

static inline bool is_collinear(int64_t x1, int64_t y1, int64_t x2, int64_t y2, int64_t x3, int64_t y3) {
    __int128 dx1 = static_cast<__int128>(x2) - x1;
    __int128 dy1 = static_cast<__int128>(y2) - y1;
    __int128 dx2 = static_cast<__int128>(x3) - x1;
    __int128 dy2 = static_cast<__int128>(y3) - y1;
    return dx1 * dy2 == dy1 * dx2;
}

static inline uint64_t mod_norm(__int128 x, uint64_t mod) {
    __int128 r = x % static_cast<__int128>(mod);
    if (r < 0) r += mod;
    return static_cast<uint64_t>(r);
}

static inline uint64_t mod_mul(uint64_t a, uint64_t b, uint64_t mod) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % mod);
}

static inline uint64_t mod_sub(uint64_t a, uint64_t b, uint64_t mod) {
    return (a >= b) ? (a - b) : (a + mod - b);
}

static inline uint64_t mod_add(uint64_t a, uint64_t b, uint64_t mod) {
    uint64_t s = a + b;
    return (s >= mod) ? (s - mod) : s;
}

static bool is_concyclic_mod_p(
    int64_t x0, int64_t y0, int64_t x1, int64_t y1,
    int64_t x2, int64_t y2, int64_t x3, int64_t y3,
    uint64_t k, uint64_t P
) {
    auto calc_R = [k, P](int64_t x, int64_t y) {
        uint64_t xm = mod_norm(x, P);
        uint64_t ym = mod_norm(y, P);
        uint64_t km = k % P;
        return mod_add(mod_mul(xm, xm, P), mod_mul(km, mod_mul(ym, ym, P), P), P);
    };
    uint64_t R0 = calc_R(x0, y0), R1 = calc_R(x1, y1), R2 = calc_R(x2, y2), R3 = calc_R(x3, y3);
    uint64_t X0 = mod_norm(x0, P), X1 = mod_norm(x1, P), X2 = mod_norm(x2, P), X3 = mod_norm(x3, P);
    uint64_t Y0 = mod_norm(y0, P), Y1 = mod_norm(y1, P), Y2 = mod_norm(y2, P), Y3 = mod_norm(y3, P);

    uint64_t a1 = mod_sub(R1, R0, P), b1 = mod_sub(X1, X0, P), c1 = mod_sub(Y1, Y0, P);
    uint64_t a2 = mod_sub(R2, R0, P), b2 = mod_sub(X2, X0, P), c2 = mod_sub(Y2, Y0, P);
    uint64_t a3 = mod_sub(R3, R0, P), b3 = mod_sub(X3, X0, P), c3 = mod_sub(Y3, Y0, P);

    uint64_t t1 = mod_mul(a1, mod_sub(mod_mul(b2, c3, P), mod_mul(c2, b3, P), P), P);
    uint64_t t2 = mod_mul(b1, mod_sub(mod_mul(a2, c3, P), mod_mul(c2, a3, P), P), P);
    uint64_t t3 = mod_mul(c1, mod_sub(mod_mul(a2, b3, P), mod_mul(b2, a3, P), P), P);
    uint64_t det = mod_add(mod_sub(t1, t2, P), t3, P);
    return det == 0;
}

static bool is_concyclic_safe(
    int64_t x0, int64_t y0, int64_t x1, int64_t y1,
    int64_t x2, int64_t y2, int64_t x3, int64_t y3, uint64_t k
) {
    // 3 verified primes: M_61 = 2^61 - 1, 10^9 + 7, 10^9 + 9
    static constexpr uint64_t P1 = 2305843009213693951ULL;
    static constexpr uint64_t P2 = 1000000007ULL;
    static constexpr uint64_t P3 = 1000000009ULL;
    if (!is_concyclic_mod_p(x0, y0, x1, y1, x2, y2, x3, y3, k, P1)) return false;
    if (!is_concyclic_mod_p(x0, y0, x1, y1, x2, y2, x3, y3, k, P2)) return false;
    if (!is_concyclic_mod_p(x0, y0, x1, y1, x2, y2, x3, y3, k, P3)) return false;
    return true;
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

using CanonSig = std::vector<std::vector<uint64_t>>;

struct OutputCtx {
    std::set<CanonSig> seen;
    std::ofstream out_file;
    bool has_file = false;
    uint64_t new_n7 = 0;
    uint64_t new_n8 = 0;
};

static void check_and_record(
    const Seed& seed,
    uint32_t q,
    uint64_t d,
    const std::vector<int64_t>& sX,
    const std::vector<int64_t>& sY,
    int64_t cx,
    int64_t cy,
    size_t min_hits,
    OutputCtx& ctx
) {
    size_t m = sX.size();
    // Skip if identical to an existing vertex
    for (size_t i = 0; i < m; ++i) {
        if (cx == sX[i] && cy == sY[i]) return;
    }

    // Points 0 and 1 are already compatible by construction!
    std::vector<size_t> compat;
    compat.reserve(m);
    compat.push_back(0);
    compat.push_back(1);

    for (size_t i = 2; i < m; ++i) {
        if (exact_dist_unbounded(cx, cy, sX[i], sY[i], seed.k, d) > 0) {
            compat.push_back(i);
        }
        // Early exit if impossible to reach min_hits
        if (compat.size() + (m - 1 - i) < min_hits) return;
    }

    if (compat.size() < min_hits) return;

    // General position check of cand against compat subset
    size_t cs = compat.size();
    for (size_t a = 0; a < cs; ++a) {
        size_t ia = compat[a];
        for (size_t b = a + 1; b < cs; ++b) {
            size_t ib = compat[b];
            if (is_collinear(sX[ia], sY[ia], sX[ib], sY[ib], cx, cy)) return;
        }
    }
    for (size_t a = 0; a < cs; ++a) {
        size_t ia = compat[a];
        for (size_t b = a + 1; b < cs; ++b) {
            size_t ib = compat[b];
            for (size_t c = b + 1; c < cs; ++c) {
                size_t ic = compat[c];
                if (is_concyclic_safe(sX[ia], sY[ia], sX[ib], sY[ib], sX[ic], sY[ic], cx, cy, seed.k)) {
                    return;
                }
            }
        }
    }

    // Build point list and primitive canonical signature
    std::vector<int64_t> px, py;
    px.reserve(cs + 1);
    py.reserve(cs + 1);
    for (size_t idx : compat) {
        px.push_back(sX[idx]);
        py.push_back(sY[idx]);
    }
    px.push_back(cx);
    py.push_back(cy);

    size_t N = px.size();
    std::vector<std::vector<uint64_t>> inc(N);
    uint64_t g = 0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            uint64_t dist = exact_dist_unbounded(px[i], py[i], px[j], py[j], seed.k, d);
            if (dist == 0) return;
            g = (g == 0) ? dist : std::gcd(g, dist);
            inc[i].push_back(dist);
            inc[j].push_back(dist);
        }
    }
    for (auto& row : inc) {
        for (auto& val : row) val /= g;
        std::sort(row.begin(), row.end());
    }
    std::sort(inc.begin(), inc.end());

#ifdef _OPENMP
    #pragma omp critical
#endif
    {
        if (ctx.seen.insert(inc).second) {
            std::string line = "SOLUTION {\"n\":" + std::to_string(N) +
                               ",\"k\":" + std::to_string(seed.k) +
                               ",\"d\":" + std::to_string(d) +
                               ",\"seed\":\"" + seed.label + "\"" +
                               ",\"q\":" + std::to_string(q) +
                               ",\"gcd\":" + std::to_string(g) +
                               ",\"points\":[";
            for (size_t i = 0; i < N; ++i) {
                if (i > 0) line += ",";
                line += "[" + std::to_string(px[i]) + "," + std::to_string(py[i]) + "]";
            }
            line += "]}";
            std::cout << line << std::endl;
            if (ctx.has_file) {
                ctx.out_file << line << '\n';
                ctx.out_file.flush();
            }
            if (N >= 8) {
                ++ctx.new_n8;
                std::cerr << "\n==========================================================\n"
                          << " *** HISTORIC n=" << N << " FOUND! seed=" << seed.label
                          << " q=" << q << " k=" << seed.k << " ***\n"
                          << "==========================================================\n" << std::endl;
            } else {
                ++ctx.new_n7;
                std::cerr << "[HIT n=" << N << "] seed=" << seed.label
                          << " | q=" << q << " | k=" << seed.k << " | gcd=" << g << "\n";
            }
        }
    }
}

static void register_initial_seed(const Seed& seed, OutputCtx& ctx) {
    size_t N = seed.X.size();
    std::vector<std::vector<uint64_t>> inc(N);
    uint64_t g = 0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            uint64_t dist = exact_dist_unbounded(seed.X[i], seed.Y[i], seed.X[j], seed.Y[j], seed.k, seed.d0);
            if (dist == 0) return;
            g = (g == 0) ? dist : std::gcd(g, dist);
            inc[i].push_back(dist);
            inc[j].push_back(dist);
        }
    }
    for (auto& row : inc) {
        for (auto& val : row) val /= g;
        std::sort(row.begin(), row.end());
    }
    std::sort(inc.begin(), inc.end());
    ctx.seen.insert(inc);
}

static uint64_t process_seed_q(
    const Seed& seed,
    uint32_t q,
    double radius_mult,
    uint32_t max_u_cap,
    uint32_t sieve_max,
    size_t min_hits,
    const std::vector<uint32_t>& sf,
    const std::vector<uint32_t>& sq,
    OutputCtx& ctx
) {
    uint64_t d = static_cast<uint64_t>(q) * seed.d0;
    if (d == 0 || 2 * d >= sieve_max) return 0;

    uint64_t u_max_raw = static_cast<uint64_t>(2.0 * radius_mult * q * static_cast<double>(seed.D0));
    if (u_max_raw <= d) u_max_raw = 2 * d;
    uint64_t u_max = std::min<uint64_t>(u_max_raw, max_u_cap);
    if (u_max + d > sieve_max) u_max = sieve_max - d;
    if (u_max <= d) return 0;

    // Check int64 / __int128 coordinate safety
    __int128 q2_128 = static_cast<__int128>(q) * q;
    std::vector<int64_t> sX(seed.X.size()), sY(seed.Y.size());
    for (size_t i = 0; i < seed.X.size(); ++i) {
        __int128 sx = q2_128 * seed.X[i];
        __int128 sy = q2_128 * seed.Y[i];
        if (sx > 500000000000000LL || sx < -500000000000000LL ||
            sy > 500000000000000LL || sy < -500000000000000LL) {
            return 0;
        }
        sX[i] = static_cast<int64_t>(sx);
        sY[i] = static_cast<int64_t>(sy);
    }

    std::vector<VEntry> v_table[2];
    v_table[0].reserve(d / 2 + 1);
    v_table[1].reserve(d / 2 + 1);

    for (uint32_t v = 0; v < d; ++v) {
        uint32_t m1 = static_cast<uint32_t>(d - v);
        uint32_t m2 = static_cast<uint32_t>(d + v);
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

    const uint64_t max_q2 = d * d;
    const int64_t d2 = static_cast<int64_t>(d * d);
    uint64_t candidates_tested = 0;

    for (uint32_t u = static_cast<uint32_t>(d + 1); u <= u_max; ++u) {
        uint32_t m1 = static_cast<uint32_t>(u - d);
        uint32_t m2 = static_cast<uint32_t>(u + d);
        uint32_t qa = sf[m1], ra = sq[m1];
        uint32_t qb = sf[m2], rb = sq[m2];
        uint32_t gu = std::gcd(qa, qb);
        uint64_t q1 = static_cast<uint64_t>(qa / gu) * (qb / gu);
        uint64_t r1 = static_cast<uint64_t>(ra) * rb * gu;

        uint64_t gk = std::gcd(q1, seed.k);
        unsigned __int128 tq2 = static_cast<unsigned __int128>(q1 / gk) * (seed.k / gk);
        if (tq2 > max_q2) continue;
        uint64_t target_q2 = static_cast<uint64_t>(tq2);

        const auto& vt = v_table[u & 1];
        auto it = std::lower_bound(vt.begin(), vt.end(), target_q2,
                                   [](const VEntry& e, uint64_t val) { return e.q2 < val; });

        for (; it != vt.end() && it->q2 == target_q2; ++it) {
            uint32_t v = it->v;
            uint64_t g12 = std::gcd(q1, target_q2);
            unsigned __int128 s128 = static_cast<unsigned __int128>(r1) * it->r2 * g12;
            if (s128 > 500000000000000ULL) continue;
            int64_t s = static_cast<int64_t>(s128);

            int64_t uv = static_cast<int64_t>(u) * v;
            int64_t Xp = d2 + uv;
            check_and_record(seed, q, d, sX, sY, Xp, s, min_hits, ctx);
            check_and_record(seed, q, d, sX, sY, Xp, -s, min_hits, ctx);
            candidates_tested += 2;

            if (v > 0) {
                int64_t Xm = d2 - uv;
                check_and_record(seed, q, d, sX, sY, Xm, s, min_hits, ctx);
                check_and_record(seed, q, d, sX, sY, Xm, -s, min_hits, ctx);
                candidates_tested += 2;
            }
        }
    }
    return candidates_tested;
}

int main(int argc, char** argv) {
    std::string seeds_path = "extender_seeds.txt";
    std::string out_path = "extended_hits.jsonl";
    uint32_t q_min = 1;
    uint32_t q_max = 60;
    double radius_mult = 1.5;
    uint32_t max_u_cap = 12000000;
    size_t min_hits = 6;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 1 < argc) seeds_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--q-min" && i + 1 < argc) q_min = std::stoul(argv[++i]);
        else if (arg == "--q-max" && i + 1 < argc) q_max = std::stoul(argv[++i]);
        else if (arg == "--radius" && i + 1 < argc) radius_mult = std::stod(argv[++i]);
        else if (arg == "--max-u" && i + 1 < argc) max_u_cap = std::stoul(argv[++i]);
        else if (arg == "--min-hits" && i + 1 < argc) min_hits = std::stoul(argv[++i]);
    }

    std::ifstream fin(seeds_path);
    if (!fin) {
        std::cerr << "[Error] Cannot open seeds file: " << seeds_path << "\n";
        return 1;
    }

    std::vector<Seed> seeds;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        Seed s;
        size_t n;
        iss >> s.label >> s.k >> s.d0 >> s.D0 >> n;
        s.X.resize(n);
        s.Y.resize(n);
        for (size_t i = 0; i < n; ++i) iss >> s.X[i] >> s.Y[i];
        seeds.push_back(std::move(s));
    }

    OutputCtx ctx;
    ctx.out_file.open(out_path, std::ios::app);
    ctx.has_file = ctx.out_file.is_open();
    for (const auto& s : seeds) register_initial_seed(s, ctx);

    uint32_t sieve_max = std::min<uint32_t>(max_u_cap + 3000000, 25000000);
    auto t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> sf, sq;
    build_sieve(sieve_max, sf, sq);
    auto t1 = std::chrono::steady_clock::now();

    std::cerr << "[Init] Loaded " << seeds.size() << " edge-frame seed(s) | "
              << "registered " << ctx.seen.size() << " known heptagon(s)\n"
              << "[Init] Sieve up to " << sieve_max << " built in "
              << std::chrono::duration<double>(t1 - t0).count() << " s\n";

    uint64_t total_cands = 0;
    for (size_t si = 0; si < seeds.size(); ++si) {
        const Seed& seed = seeds[si];
        if (seed.d0 * q_min >= max_u_cap / 2) {
            std::cerr << "[Skip] " << seed.label << " (d0=" << seed.d0 << " too large for max_u=" << max_u_cap << ")\n";
            continue;
        }
        auto ts = std::chrono::steady_clock::now();
        uint64_t seed_cands = 0;
        uint32_t effective_q_max = static_cast<uint32_t>(
            std::min<uint64_t>(q_max, (max_u_cap / 2) / std::max<uint64_t>(1, seed.d0))
        );

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) reduction(+:seed_cands)
#endif
        for (uint32_t q = q_min; q <= effective_q_max; ++q) {
            seed_cands += process_seed_q(seed, q, radius_mult, max_u_cap, sieve_max, min_hits, sf, sq, ctx);
        }

        total_cands += seed_cands;
        auto te = std::chrono::steady_clock::now();
        std::cerr << "[Seed " << (si + 1) << "/" << seeds.size() << "] " << seed.label
                  << " | d0=" << seed.d0 << " | q in [" << q_min << "," << effective_q_max << "]"
                  << " | candidates tested=" << seed_cands
                  << " | time=" << std::chrono::duration<double>(te - ts).count() << " s\n";
    }

    auto t2 = std::chrono::steady_clock::now();
    std::cerr << "\n[Done] Total candidates tested: " << total_cands
              << " | New n=7 hits: " << ctx.new_n7
              << " | New n>=8 hits: " << ctx.new_n8
              << " | Total search time: " << std::chrono::duration<double>(t2 - t1).count() << " s\n";
    return 0;
}