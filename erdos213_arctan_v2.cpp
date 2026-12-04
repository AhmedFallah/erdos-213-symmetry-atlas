// erdos213_arctan_v2.cpp
// Upgraded Generalized Pythagorean Arctangent Hunter for Erdős Problem #213
// Upgrades over v1:
//   1. Balanced angle-slope parameter --S (q <= S, |p| <= floor(S / sqrt(k)))
//      for uniform angular density and zero overflow across ANY squarefree k >= 1.
//   2. Automatic symmetric-base orientation for isosceles triangles (a < b == c).
//   3. Strict sqrt(k)-scaled coordinate cap guaranteeing 100% __int128 safety.
//
// Compile (Windows MinGW-w64 / Linux GCC):
//   g++ -O3 -march=native -std=c++20 -fopenmp erdos213_arctan_v2.cpp -o erdos213_arctan_v2.exe

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct RatPt {
    int64_t X, Y, W;  // (X/W, Y/W * sqrt(k)), W > 0
};

struct Frac {
    int64_t p, q;
    int64_t pq;
    int64_t q2_m_kp2;
};

struct BaseTri {
    int64_t a, b, c;  // BC = a, AC = b, base AB = c
    int64_t xc, yc, wc;
};

static uint64_t QR_MASK_64 = 0;
static uint64_t QR_MASK_63 = 0;
static uint64_t QR_MASK_55 = 0;

static void init_qr_masks() {
    for (uint64_t x = 0; x < 64; ++x) QR_MASK_64 |= (1ULL << ((x * x) % 64));
    for (uint64_t x = 0; x < 63; ++x) QR_MASK_63 |= (1ULL << ((x * x) % 63));
    for (uint64_t x = 0; x < 55; ++x) QR_MASK_55 |= (1ULL << ((x * x) % 55));
}

static bool is_squarefree(uint64_t n) {
    if (n == 0) return false;
    for (uint64_t p = 2; p * p <= n; ++p) {
        if (n % (p * p) == 0) return false;
        while (n % p == 0) n /= p;
    }
    return true;
}

static inline unsigned __int128 abs128(__int128 x) {
    return (x < 0) ? static_cast<unsigned __int128>(-x) : static_cast<unsigned __int128>(x);
}

static unsigned __int128 gcd128(unsigned __int128 a, unsigned __int128 b) {
    while (b != 0) {
        unsigned __int128 t = a % b;
        a = b;
        b = t;
    }
    return a;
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

static inline bool is_square128(unsigned __int128 n) {
    if (n == 0) return false;
    if (!((QR_MASK_64 >> (static_cast<uint32_t>(n) & 63U)) & 1ULL)) return false;
    if (!((QR_MASK_63 >> static_cast<uint32_t>(n % 63U)) & 1ULL)) return false;
    if (!((QR_MASK_55 >> static_cast<uint32_t>(n % 55U)) & 1ULL)) return false;
    uint64_t r = isqrt128(n);
    return static_cast<unsigned __int128>(r) * r == n;
}

static inline bool same_pt(const RatPt& a, const RatPt& b) {
    return a.X == b.X && a.Y == b.Y && a.W == b.W;
}

static inline bool is_rat_dist(const RatPt& a, const RatPt& b, uint64_t k, uint64_t max_dy) {
    __int128 dx = static_cast<__int128>(a.X) * b.W - static_cast<__int128>(b.X) * a.W;
    __int128 dy = static_cast<__int128>(a.Y) * b.W - static_cast<__int128>(b.Y) * a.W;
    unsigned __int128 adx = abs128(dx), ady = abs128(dy);
    if (adx == 0 && ady == 0) return false;
    if (adx > 1000000000000000000ULL || ady > max_dy) return false;
    unsigned __int128 M2 = adx * adx + static_cast<unsigned __int128>(k) * (ady * ady);
    return is_square128(M2);
}

// ---- Exact 3-Prime Modular Collinearity & Concyclicity (Zero Overflow) ----

static inline uint64_t mnorm(__int128 x, uint64_t P) {
    __int128 r = x % static_cast<__int128>(P);
    if (r < 0) r += P;
    return static_cast<uint64_t>(r);
}
static inline uint64_t madd(uint64_t a, uint64_t b, uint64_t P) {
    uint64_t s = a + b;
    return (s >= P) ? (s - P) : s;
}
static inline uint64_t msub(uint64_t a, uint64_t b, uint64_t P) {
    return (a >= b) ? (a - b) : (a + P - b);
}
static inline uint64_t mmul(uint64_t a, uint64_t b, uint64_t P) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % P);
}

static inline uint64_t det3_mod(
    uint64_t a0, uint64_t a1, uint64_t a2,
    uint64_t b0, uint64_t b1, uint64_t b2,
    uint64_t c0, uint64_t c1, uint64_t c2,
    uint64_t P
) {
    uint64_t t1 = mmul(a0, msub(mmul(b1, c2, P), mmul(b2, c1, P), P), P);
    uint64_t t2 = mmul(a1, msub(mmul(b0, c2, P), mmul(b2, c0, P), P), P);
    uint64_t t3 = mmul(a2, msub(mmul(b0, c1, P), mmul(b1, c0, P), P), P);
    return madd(msub(t1, t2, P), t3, P);
}

static bool is_collinear_mod(const RatPt& a, const RatPt& b, const RatPt& c, uint64_t P) {
    return det3_mod(
        mnorm(a.X, P), mnorm(a.Y, P), mnorm(a.W, P),
        mnorm(b.X, P), mnorm(b.Y, P), mnorm(b.W, P),
        mnorm(c.X, P), mnorm(c.Y, P), mnorm(c.W, P), P
    ) == 0;
}

static bool is_collinear(const RatPt& a, const RatPt& b, const RatPt& c) {
    static constexpr uint64_t P1 = 2305843009213693951ULL;
    static constexpr uint64_t P2 = 1000000007ULL;
    static constexpr uint64_t P3 = 1000000009ULL;
    return is_collinear_mod(a, b, c, P1) && is_collinear_mod(a, b, c, P2) && is_collinear_mod(a, b, c, P3);
}

static bool is_concyclic_mod(const RatPt& p0, const RatPt& p1, const RatPt& p2, const RatPt& p3, uint64_t k, uint64_t P) {
    const RatPt* pts[4] = {&p0, &p1, &p2, &p3};
    uint64_t M[4][4];
    uint64_t km = k % P;
    for (int i = 0; i < 4; ++i) {
        uint64_t x = mnorm(pts[i]->X, P);
        uint64_t y = mnorm(pts[i]->Y, P);
        uint64_t w = mnorm(pts[i]->W, P);
        M[i][0] = madd(mmul(x, x, P), mmul(km, mmul(y, y, P), P), P);
        M[i][1] = mmul(x, w, P);
        M[i][2] = mmul(y, w, P);
        M[i][3] = mmul(w, w, P);
    }
    uint64_t d0 = mmul(M[0][0], det3_mod(M[1][1], M[1][2], M[1][3], M[2][1], M[2][2], M[2][3], M[3][1], M[3][2], M[3][3], P), P);
    uint64_t d1 = mmul(M[1][0], det3_mod(M[0][1], M[0][2], M[0][3], M[2][1], M[2][2], M[2][3], M[3][1], M[3][2], M[3][3], P), P);
    uint64_t d2 = mmul(M[2][0], det3_mod(M[0][1], M[0][2], M[0][3], M[1][1], M[1][2], M[1][3], M[3][1], M[3][2], M[3][3], P), P);
    uint64_t d3 = mmul(M[3][0], det3_mod(M[0][1], M[0][2], M[0][3], M[1][1], M[1][2], M[1][3], M[2][1], M[2][2], M[2][3], P), P);
    return msub(madd(msub(d0, d1, P), d2, P), d3, P) == 0;
}

static bool is_concyclic(const RatPt& p0, const RatPt& p1, const RatPt& p2, const RatPt& p3, uint64_t k) {
    static constexpr uint64_t P1 = 2305843009213693951ULL;
    static constexpr uint64_t P2 = 1000000007ULL;
    static constexpr uint64_t P3 = 1000000009ULL;
    return is_concyclic_mod(p0, p1, p2, p3, k, P1) &&
           is_concyclic_mod(p0, p1, p2, p3, k, P2) &&
           is_concyclic_mod(p0, p1, p2, p3, k, P3);
}

static bool is_strictly_convex_approx(const std::vector<RatPt>& pts) {
    struct D2 { long double x, y; };
    std::vector<D2> p;
    p.reserve(pts.size());
    for (const auto& q : pts) {
        p.push_back({static_cast<long double>(q.X) / q.W, static_cast<long double>(q.Y) / q.W});
    }
    std::sort(p.begin(), p.end(), [](const D2& a, const D2& b) {
        return (a.x != b.x) ? (a.x < b.x) : (a.y < b.y);
    });
    auto cross = [](const D2& O, const D2& A, const D2& B) {
        return (A.x - O.x) * (B.y - O.y) - (A.y - O.y) * (B.x - O.x);
    };
    std::vector<D2> h;
    for (const auto& pt : p) {
        while (h.size() >= 2 && cross(h[h.size() - 2], h.back(), pt) <= 0) h.pop_back();
        h.push_back(pt);
    }
    size_t lower_sz = h.size();
    for (int i = static_cast<int>(p.size()) - 2; i >= 0; --i) {
        while (h.size() > lower_sz && cross(h[h.size() - 2], h.back(), p[i]) <= 0) h.pop_back();
        h.push_back(p[i]);
    }
    if (!h.empty()) h.pop_back();
    return h.size() == pts.size();
}

struct HitStats {
    std::ofstream out_file;
    bool has_file = false;
    uint64_t n7_hits = 0;
    uint64_t n7_convex = 0;
    uint64_t n8_hits = 0;
};

static void emit_hit(
    uint64_t k,
    const BaseTri& tri,
    const std::vector<RatPt>& clique,
    HitStats& stats
) {
    size_t n = clique.size();
    bool conv = is_strictly_convex_approx(clique);
#ifdef _OPENMP
    #pragma omp critical
#endif
    {
        if (n >= 8) stats.n8_hits++;
        else {
            stats.n7_hits++;
            if (conv) stats.n7_convex++;
        }

        std::string line = "ARCTAN_HIT {\"n\":" + std::to_string(n) +
                           ",\"k\":" + std::to_string(k) +
                           ",\"tri\":[" + std::to_string(tri.a) + "," + std::to_string(tri.b) + "," + std::to_string(tri.c) + "]" +
                           ",\"convex_flag\":" + (conv ? "true" : "false") +
                           ",\"rat_points\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i > 0) line += ",";
            line += "[" + std::to_string(clique[i].X) + "," + std::to_string(clique[i].Y) + "," + std::to_string(clique[i].W) + "]";
        }
        line += "]}";

        if (stats.has_file) {
            stats.out_file << line << '\n';
            stats.out_file.flush();
        }
        if (n >= 8) {
            std::cerr << "\n==============================================================\n"
                      << "  *** HISTORIC n=" << n << " DISCOVERY! k=" << k
                      << " tri=(" << tri.a << "," << tri.b << "," << tri.c << ") ***\n"
                      << "==============================================================\n" << std::endl;
            std::cout << line << std::endl;
        } else if (conv) {
            std::cerr << "\n*** POTENTIAL CONVEX n=7 FOUND! k=" << k
                      << " tri=(" << tri.a << "," << tri.b << "," << tri.c << ") ***\n" << std::endl;
            std::cout << line << std::endl;
        }
    }
}

static void dfs_cliques(
    std::vector<RatPt>& clique,
    const std::vector<uint32_t>& cands,
    const std::vector<RatPt>& pts,
    const std::vector<std::vector<uint32_t>>& adj,
    size_t min_target,
    uint64_t k,
    const BaseTri& tri,
    HitStats& stats,
    uint64_t& local_hits
) {
    if (clique.size() >= min_target) {
        emit_hit(k, tri, clique, stats);
        ++local_hits;
    }
    if (clique.size() + cands.size() < min_target) return;

    std::vector<uint32_t> next_cands;
    next_cands.reserve(cands.size());

    for (size_t i = 0; i < cands.size(); ++i) {
        if (clique.size() + (cands.size() - i) < min_target) break;
        uint32_t v_idx = cands[i];
        const RatPt& v = pts[v_idx];
        const auto& v_adj = adj[v_idx];

        next_cands.clear();
        for (size_t j = i + 1; j < cands.size(); ++j) {
            uint32_t w_idx = cands[j];
            if (!std::binary_search(v_adj.begin(), v_adj.end(), w_idx)) continue;

            const RatPt& w = pts[w_idx];
            bool ok = true;
            for (size_t p = 3; p < clique.size(); ++p) {
                if (is_collinear(clique[p], v, w)) { ok = false; break; }
            }
            if (!ok) continue;

            for (size_t p1 = 0; p1 < clique.size() && ok; ++p1) {
                size_t start_p2 = (p1 < 3) ? 3 : (p1 + 1);
                for (size_t p2 = start_p2; p2 < clique.size(); ++p2) {
                    if (is_concyclic(clique[p1], clique[p2], v, w, k)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) next_cands.push_back(w_idx);
        }

        clique.push_back(v);
        dfs_cliques(clique, next_cands, pts, adj, min_target, k, tri, stats, local_hits);
        clique.pop_back();
    }
}

static void push_tri_orientation(std::vector<BaseTri>& tris, int64_t side_a, int64_t side_b, int64_t base_c, int64_t s) {
    int64_t X = base_c * base_c + side_b * side_b - side_a * side_a;
    int64_t W = 2 * base_c;
    int64_t g = std::gcd(std::gcd(std::abs(X), s), W);
    tris.push_back({side_a, side_b, base_c, X / g, s / g, W / g});
}

static std::vector<BaseTri> generate_base_triangles(uint64_t k, int64_t max_c, bool isosceles_only) {
    std::vector<BaseTri> tris;
    for (int64_t c = 3; c <= max_c; ++c) {
        for (int64_t b = (c + 1) / 2; b <= c; ++b) {
            for (int64_t a = c - b + 1; a <= b; ++a) {
                if (isosceles_only && a != b && b != c) continue;
                if (std::gcd(std::gcd(a, b), c) != 1) continue;
                __int128 s1 = a + b + c;
                __int128 s2 = a + b - c;
                __int128 s3 = a - b + c;
                __int128 s4 = -a + b + c;
                unsigned __int128 H = static_cast<unsigned __int128>(s1) * s2 * s3 * s4;
                if (H == 0 || (H % k) != 0) continue;
                unsigned __int128 Q = H / k;
                if (!is_square128(Q)) continue;
                int64_t s = static_cast<int64_t>(isqrt128(Q));

                push_tri_orientation(tris, a, b, c, s);
                // If isosceles with unique short side a (a < b == c), also add base = a orientation!
                if (a < b && b == c) {
                    push_tri_orientation(tris, b, c, a, s);
                }
            }
        }
    }
    return tris;
}

static void process_triangle(
    const BaseTri& tri,
    uint64_t k,
    const std::vector<Frac>& fracs,
    int64_t coord_cap,
    int64_t y_cap,
    size_t min_target,
    uint64_t max_dy,
    HitStats& stats,
    size_t tri_idx,
    size_t total_tris
) {
    const RatPt A{0, 0, 1};
    const RatPt B{tri.c, 0, 1};
    const RatPt C{tri.xc, tri.yc, tri.wc};

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    std::vector<std::vector<RatPt>> local_pts(n_threads);
    const size_t F = fracs.size();
    const __int128 c128 = tri.c;
    const __int128 wc128 = tri.wc;
    const __int128 xc128 = tri.xc;
    const __int128 yc128 = tri.yc;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
#endif
    for (size_t ir = 0; ir < F; ++ir) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& loc = local_pts[tid];
        const auto& fr = fracs[ir];
        const __int128 pr = fr.p;
        const __int128 qr = fr.q;
        const __int128 pr_qr = fr.pq;
        const __int128 qr2_m_kpr2 = fr.q2_m_kp2;
        const __int128 k_pr = static_cast<__int128>(k) * pr;

        for (size_t is = 0; is < F; ++is) {
            const auto& fs = fracs[is];
            __int128 denom1 = fs.p * qr - pr * fs.q;
            if (denom1 == 0) continue;
            __int128 denom2 = qr * fs.q + k_pr * fs.p;
            if (denom2 == 0) continue;

            __int128 WD = denom1 * denom2;
            __int128 c_ps_qs = c128 * fs.pq;
            __int128 XD = c_ps_qs * qr2_m_kpr2;
            __int128 YD = (2 * c_ps_qs) * pr_qr;

            __int128 dx = XD * wc128 - xc128 * WD;
            __int128 dy = YD * wc128 - yc128 * WD;
            unsigned __int128 adx = abs128(dx);
            unsigned __int128 ady = abs128(dy);
            if (adx == 0 && ady == 0) continue;
            if (adx > 1000000000000000000ULL || ady > max_dy) continue;

            unsigned __int128 M2 = adx * adx + static_cast<unsigned __int128>(k) * (ady * ady);
            if (!is_square128(M2)) continue;

            if (WD < 0) { WD = -WD; XD = -XD; YD = -YD; }
            unsigned __int128 g = gcd128(abs128(XD), gcd128(abs128(YD), static_cast<unsigned __int128>(WD)));
            XD /= static_cast<__int128>(g);
            YD /= static_cast<__int128>(g);
            WD /= static_cast<__int128>(g);

            if (abs128(XD) > static_cast<unsigned __int128>(coord_cap) ||
                abs128(YD) > static_cast<unsigned __int128>(y_cap) ||
                static_cast<unsigned __int128>(WD) > static_cast<unsigned __int128>(coord_cap)) continue;

            RatPt D{static_cast<int64_t>(XD), static_cast<int64_t>(YD), static_cast<int64_t>(WD)};
            if (same_pt(D, C)) continue;
            if (is_collinear(A, C, D) || is_collinear(B, C, D)) continue;
            if (is_concyclic(A, B, C, D, k)) continue;
            loc.push_back(D);
        }
    }

    std::vector<RatPt> pts;
    for (auto& v : local_pts) {
        pts.insert(pts.end(), v.begin(), v.end());
        v.clear();
    }
    std::sort(pts.begin(), pts.end(), [](const RatPt& a, const RatPt& b) {
        return std::make_tuple(a.W, a.X, a.Y) < std::make_tuple(b.W, b.X, b.Y);
    });
    pts.erase(std::unique(pts.begin(), pts.end(), same_pt), pts.end());

    size_t M = pts.size();
    if (M + 3 < min_target) return;

    std::vector<std::vector<uint32_t>> adj(M);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
#endif
    for (size_t i = 0; i < M; ++i) {
        const RatPt& pi = pts[i];
        auto& row = adj[i];
        for (size_t j = i + 1; j < M; ++j) {
            const RatPt& pj = pts[j];
            if (!is_rat_dist(pi, pj, k, max_dy)) continue;
            if (is_collinear(A, pi, pj) || is_collinear(B, pi, pj) || is_collinear(C, pi, pj)) continue;
            if (is_concyclic(A, B, pi, pj, k) || is_concyclic(A, C, pi, pj, k) || is_concyclic(B, C, pi, pj, k)) continue;
            row.push_back(static_cast<uint32_t>(j));
        }
    }

    uint64_t local_hits = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:local_hits)
#endif
    for (size_t i = 0; i < M; ++i) {
        if (adj[i].size() + 4 < min_target) continue;
        std::vector<RatPt> clique;
        clique.reserve(12);
        clique.push_back(A);
        clique.push_back(B);
        clique.push_back(C);
        clique.push_back(pts[i]);
        dfs_cliques(clique, adj[i], pts, adj, min_target, k, tri, stats, local_hits);
    }

    if (local_hits > 0 || (tri_idx + 1) % 25 == 0 || tri_idx + 1 == total_tris) {
        std::cerr << "[Tri " << (tri_idx + 1) << "/" << total_tris << "] ("
                  << tri.a << "," << tri.b << "," << tri.c << ") | valid D=" << M
                  << " | hits=" << local_hits
                  << " | tot n7=" << stats.n7_hits
                  << " (conv=" << stats.n7_convex << ")"
                  << " | tot n>=8=" << stats.n8_hits << "\n";
    }
}

int main(int argc, char** argv) {
    init_qr_masks();

    uint64_t k = 1;
    int64_t max_c = 65;
    int S = 70;
    int64_t coord_cap = 500000000LL;
    size_t min_target = 7;
    bool isosceles_only = false;
    std::string out_path = "arctan_v2_hits.jsonl";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--k" && i + 1 < argc) k = std::stoull(argv[++i]);
        else if (arg == "--max-c" && i + 1 < argc) max_c = std::stoll(argv[++i]);
        else if (arg == "--S" && i + 1 < argc) S = std::stoi(argv[++i]);
        else if (arg == "--coord-cap" && i + 1 < argc) coord_cap = std::stoll(argv[++i]);
        else if (arg == "--min-size" && i + 1 < argc) min_target = std::stoul(argv[++i]);
        else if (arg == "--isosceles-only") isosceles_only = true;
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    if (!is_squarefree(k)) {
        std::cerr << "[Error] k=" << k << " is NOT squarefree!\n";
        return 1;
    }

    uint64_t sqrt_k_ceil = isqrt128(k) + 1;
    uint64_t max_dy = 1000000000000000000ULL / sqrt_k_ceil;
    int64_t y_cap = std::max<int64_t>(1, coord_cap / static_cast<int64_t>(sqrt_k_ceil));

    int p_max = std::max(1, static_cast<int>(std::floor(static_cast<double>(S) / std::sqrt(static_cast<double>(k)))));
    std::vector<Frac> fracs;
    for (int q = 1; q <= S; ++q) {
        for (int p = 1; p <= p_max; ++p) {
            if (std::gcd(p, q) != 1) continue;
            int64_t q2_m_kp2 = static_cast<int64_t>(q) * q - static_cast<int64_t>(k) * p * p;
            fracs.push_back({ p, q,  static_cast<int64_t>(p) * q, q2_m_kp2});
            fracs.push_back({-p, q, -static_cast<int64_t>(p) * q, q2_m_kp2});
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    auto tris = generate_base_triangles(k, max_c, isosceles_only);
    auto t1 = std::chrono::steady_clock::now();

    std::cerr << "[Init] k=" << k << " | max_c=" << max_c
              << (isosceles_only ? " (isosceles)" : " (all)")
              << " | tris=" << tris.size()
              << " | S=" << S << " (p_max=" << p_max << ") | slopes=" << fracs.size()
              << " (" << (static_cast<uint64_t>(fracs.size()) * fracs.size()) << " pairs/tri)\n";

    HitStats stats;
    stats.out_file.open(out_path, std::ios::app);
    stats.has_file = stats.out_file.is_open();

    for (size_t i = 0; i < tris.size(); ++i) {
        process_triangle(tris[i], k, fracs, coord_cap, y_cap, min_target, max_dy, stats, i, tris.size());
    }

    auto t2 = std::chrono::steady_clock::now();
    std::cerr << "\n[Done] k=" << k << " | tris=" << tris.size()
              << " | raw n=7=" << stats.n7_hits
              << " (conv=" << stats.n7_convex << ")"
              << " | raw n>=8=" << stats.n8_hits
              << " | elapsed=" << std::chrono::duration<double>(t2 - t1).count() << " s\n";
    return 0;
}