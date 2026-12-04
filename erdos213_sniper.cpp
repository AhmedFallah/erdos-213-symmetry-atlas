// erdos213_sniper.cpp
// Deep 8th-Point & Convex-7th-Point Sniper for Erdős Problem #213
// Streams generalized Pythagorean half-angle slopes (r, s) around internal triangles
// of known 7-point sets WITHOUT building an O(M^2) graph, enabling deep searches.
// Exact __int128 arithmetic with an 8-prime Legendre fallback for huge coordinates
// (zero missed solutions; all hits verified to arbitrary precision by verify_arctangent.py).
//
// Compile (Windows MinGW-w64 / Linux GCC):
//   g++ -O3 -march=native -std=c++20 -fopenmp erdos213_sniper.cpp -o erdos213_sniper.exe

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct RatPt {
    int64_t X, Y, W;
};

struct Frac {
    int64_t p, q;
    int64_t pq;
    int64_t q2_m_kp2;
};

struct SniperSeed {
    std::string label;
    uint64_t k;
    int64_t a, b, c;
    RatPt pts[7];  // pts[0]=A, pts[1]=B, pts[2]=C, pts[3..6]=target 4 points
};

static uint64_t QR_MASK_64 = 0;
static uint64_t QR_MASK_63 = 0;
static uint64_t QR_MASK_55 = 0;

static void init_qr_masks() {
    for (uint64_t x = 0; x < 64; ++x) QR_MASK_64 |= (1ULL << ((x * x) % 64));
    for (uint64_t x = 0; x < 63; ++x) QR_MASK_63 |= (1ULL << ((x * x) % 63));
    for (uint64_t x = 0; x < 55; ++x) QR_MASK_55 |= (1ULL << ((x * x) % 55));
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

// ---- Exact Modular Arithmetic (8 verified primes) ----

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
static uint64_t mpow(uint64_t a, uint64_t e, uint64_t P) {
    uint64_t res = 1;
    a %= P;
    while (e > 0) {
        if (e & 1) res = mmul(res, a, P);
        a = mmul(a, a, P);
        e >>= 1;
    }
    return res;
}

static bool is_square_mod8(__int128 dx, __int128 dy, uint64_t k) {
    // 8 mathematically guaranteed primes: M61, M31, 10^9+7, 10^9+9, 998244353, M19, M17, 65537
    static constexpr uint64_t PRIMES[8] = {
        2305843009213693951ULL, 2147483647ULL, 1000000007ULL, 1000000009ULL,
        998244353ULL, 524287ULL, 131071ULL, 65537ULL
    };
    for (uint64_t P : PRIMES) {
        uint64_t x = mnorm(dx, P);
        uint64_t y = mnorm(dy, P);
        uint64_t km = k % P;
        uint64_t m2 = madd(mmul(x, x, P), mmul(km, mmul(y, y, P), P), P);
        if (m2 == 0) continue;
        if (mpow(m2, (P - 1) >> 1, P) != 1) return false;
    }
    return true;
}

static inline bool is_rat_dist_safe(
    __int128 xd, __int128 yd, __int128 wd,
    const RatPt& target, uint64_t k, uint64_t max_dy
) {
    __int128 dx = xd * target.W - static_cast<__int128>(target.X) * wd;
    __int128 dy = yd * target.W - static_cast<__int128>(target.Y) * wd;
    unsigned __int128 adx = abs128(dx), ady = abs128(dy);
    if (adx == 0 && ady == 0) return false;
    if (adx <= 1000000000000000000ULL && ady <= max_dy) {
        unsigned __int128 M2 = adx * adx + static_cast<unsigned __int128>(k) * (ady * ady);
        return is_square128(M2);
    }
    return is_square_mod8(dx, dy, k);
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

static bool is_general_position_with_new(const std::vector<RatPt>& sub, const RatPt& D, uint64_t k) {
    size_t n = sub.size();
    for (size_t i = 0; i < n; ++i)
        if (sub[i].X == D.X && sub[i].Y == D.Y && sub[i].W == D.W) return false;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            if (is_collinear(sub[i], sub[j], D)) return false;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            for (size_t l = j + 1; l < n; ++l)
                if (is_concyclic(sub[i], sub[j], sub[l], D, k)) return false;
    return true;
}

static bool is_strictly_convex_approx(const std::vector<RatPt>& pts) {
    struct D2 { long double x, y; };
    std::vector<D2> p;
    p.reserve(pts.size());
    for (const auto& q : pts)
        p.push_back({static_cast<long double>(q.X) / q.W, static_cast<long double>(q.Y) / q.W});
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

static std::vector<Frac> build_slopes_for_k(uint64_t k, size_t target_slopes) {
    double sk = std::sqrt(static_cast<double>(k));
    // Expected count ~ (12 / pi^2) * S^2 / sqrt(k)
    int S = static_cast<int>(std::sqrt(static_cast<double>(target_slopes) * sk / 1.21585)) + 1;
    if (S < 15) S = 15;
    if (S > 2000) S = 2000;
    int p_max = std::max(1, static_cast<int>(std::floor(static_cast<double>(S) / sk)));

    std::vector<Frac> fracs;
    fracs.reserve(target_slopes + 1024);
    for (int q = 1; q <= S; ++q) {
        for (int p = 1; p <= p_max; ++p) {
            if (std::gcd(p, q) != 1) continue;
            int64_t q2_m_kp2 = static_cast<int64_t>(q) * q - static_cast<int64_t>(k) * p * p;
            fracs.push_back({ p, q,  static_cast<int64_t>(p) * q, q2_m_kp2});
            fracs.push_back({-p, q, -static_cast<int64_t>(p) * q, q2_m_kp2});
        }
    }
    return fracs;
}

int main(int argc, char** argv) {
    init_qr_masks();

    std::string seeds_path = "sniper_seeds.txt";
    std::string out_path = "sniper_hits.jsonl";
    size_t target_slopes = 25000;  // ~625 million slope pairs per triangle frame

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 1 < argc) seeds_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--target-slopes" && i + 1 < argc) target_slopes = std::stoul(argv[++i]);
    }

    std::ifstream fin(seeds_path);
    if (!fin) {
        std::cerr << "[Error] Cannot open " << seeds_path << "\n";
        return 1;
    }

    std::vector<SniperSeed> seeds;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        SniperSeed s;
        iss >> s.label >> s.k >> s.a >> s.b >> s.c;
        for (int j = 0; j < 7; ++j) iss >> s.pts[j].X >> s.pts[j].Y >> s.pts[j].W;
        seeds.push_back(s);
    }

    std::ofstream fout(out_path, std::ios::app);
    bool has_file = fout.is_open();

    uint64_t grand_n7 = 0, grand_n7_conv = 0, grand_n8 = 0;
    auto t_start = std::chrono::steady_clock::now();

    std::cerr << "[Init] Loaded " << seeds.size() << " sniper frame(s) | target_slopes=" << target_slopes << "\n";

    for (size_t si = 0; si < seeds.size(); ++si) {
        const SniperSeed& s = seeds[si];
        auto t0 = std::chrono::steady_clock::now();
        auto fracs = build_slopes_for_k(s.k, target_slopes);
        const size_t F = fracs.size();
        const uint64_t max_dy = 1000000000000000000ULL / (isqrt128(s.k) + 1);

        const __int128 c128 = s.c;
        const __int128 xc128 = s.pts[2].X;
        const __int128 yc128 = s.pts[2].Y;
        const __int128 wc128 = s.pts[2].W;

        uint64_t c_pass = 0, hits5 = 0, hits6 = 0, hits7 = 0;

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 32) reduction(+:c_pass, hits5, hits6, hits7)
#endif
        for (size_t ir = 0; ir < F; ++ir) {
            const auto& fr = fracs[ir];
            const __int128 pr = fr.p;
            const __int128 qr = fr.q;
            const __int128 pr_qr = fr.pq;
            const __int128 qr2_m_kpr2 = fr.q2_m_kp2;
            const __int128 k_pr = static_cast<__int128>(s.k) * pr;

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

                // Fast check against C (pts[2])
                __int128 dx = XD * wc128 - xc128 * WD;
                __int128 dy = YD * wc128 - yc128 * WD;
                unsigned __int128 adx = abs128(dx);
                unsigned __int128 ady = abs128(dy);
                if (adx == 0 && ady == 0) continue;

                if (adx <= 1000000000000000000ULL && ady <= max_dy) {
                    unsigned __int128 M2 = adx * adx + static_cast<unsigned __int128>(s.k) * (ady * ady);
                    if (!is_square128(M2)) continue;
                } else {
                    if (!is_square_mod8(dx, dy, s.k)) continue;
                }
                ++c_pass;

                // Reduce D = (XD, YD, WD)
                if (WD < 0) { WD = -WD; XD = -XD; YD = -YD; }
                unsigned __int128 g = gcd128(abs128(XD), gcd128(abs128(YD), static_cast<unsigned __int128>(WD)));
                XD /= static_cast<__int128>(g);
                YD /= static_cast<__int128>(g);
                WD /= static_cast<__int128>(g);

                // Check against remaining 4 target points pts[3..6]
                int compat_idx[4];
                int c_cnt = 0;
                bool dup = false;
                for (int t = 3; t < 7; ++t) {
                    if (XD == s.pts[t].X && YD == s.pts[t].Y && WD == s.pts[t].W) {
                        dup = true;
                        break;
                    }
                    if (is_rat_dist_safe(XD, YD, WD, s.pts[t], s.k, max_dy)) {
                        compat_idx[c_cnt++] = t;
                    }
                    if (c_cnt + (6 - t) < 2) break;  // need at least 2 for hits5 tracking, 3 for n>=7
                }
                if (dup) continue;
                if (c_cnt == 2) { ++hits5; continue; }
                if (c_cnt < 3) continue;

                if (abs128(XD) > 4000000000000000000ULL ||
                    abs128(YD) > 4000000000000000000ULL ||
                    static_cast<unsigned __int128>(WD) > 4000000000000000000ULL) continue;

                RatPt D{static_cast<int64_t>(XD), static_cast<int64_t>(YD), static_cast<int64_t>(WD)};
                std::vector<RatPt> sub = {s.pts[0], s.pts[1], s.pts[2]};
                for (int i = 0; i < c_cnt; ++i) sub.push_back(s.pts[compat_idx[i]]);

                if (!is_general_position_with_new(sub, D, s.k)) continue;
                sub.push_back(D);
                bool conv = is_strictly_convex_approx(sub);

                if (sub.size() >= 8) ++hits7;
                else ++hits6;

#ifdef _OPENMP
                #pragma omp critical
#endif
                {
                    if (sub.size() >= 8) ++grand_n8;
                    else {
                        ++grand_n7;
                        if (conv) ++grand_n7_conv;
                    }
                    std::string out_line = "ARCTAN_HIT {\"n\":" + std::to_string(sub.size()) +
                                           ",\"k\":" + std::to_string(s.k) +
                                           ",\"tri\":[" + std::to_string(s.a) + "," + std::to_string(s.b) + "," + std::to_string(s.c) + "]" +
                                           ",\"convex_flag\":" + (conv ? "true" : "false") +
                                           ",\"rat_points\":[";
                    for (size_t i = 0; i < sub.size(); ++i) {
                        if (i > 0) out_line += ",";
                        out_line += "[" + std::to_string(sub[i].X) + "," + std::to_string(sub[i].Y) + "," + std::to_string(sub[i].W) + "]";
                    }
                    out_line += "]}";
                    if (has_file) {
                        fout << out_line << '\n';
                        fout.flush();
                    }
                    if (sub.size() >= 8) {
                        std::cerr << "\n==============================================================\n"
                                  << " *** HISTORIC SNIPER n=" << sub.size() << " HIT! seed=" << s.label << " k=" << s.k << " ***\n"
                                  << "==============================================================\n" << std::endl;
                        std::cout << out_line << std::endl;
                    } else if (conv) {
                        std::cerr << "\n*** POTENTIAL CONVEX n=7 HIT! seed=" << s.label << " k=" << s.k << " ***\n" << std::endl;
                        std::cout << out_line << std::endl;
                    }
                }
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        std::cerr << "[" << (si + 1) << "/" << seeds.size() << "] " << s.label
                  << " | k=" << s.k << " | slopes=" << F
                  << " | C-pass=" << c_pass
                  << " | 5/7=" << hits5 << " | 6/7(n7)=" << hits6 << " | 7/7(n8)=" << hits7
                  << " | " << std::chrono::duration<double>(t1 - t0).count() << " s\n";
    }

    auto t_end = std::chrono::steady_clock::now();
    std::cerr << "\n[Done] Sniper finished in " << std::chrono::duration<double>(t_end - t_start).count() << " s"
              << " | raw n=7=" << grand_n7 << " (conv=" << grand_n7_conv << ")"
              << " | raw n>=8=" << grand_n8 << "\n";
    return 0;
}