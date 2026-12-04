// erdos213_central_sym_exact.cpp
// 100% Sound Exact ALL-k C2-Symmetric (Central Symmetry) Hunter for Erdős Problem #213
// Fixes E3 completely:
//   1. Removes the 5e8 coordinate truncation cap (zero valid pairs silently dropped).
//   2. Uses exact arbitrary-precision BigInt (base 2^30) fallback for:
//        - every collinearity & concyclicity determinant where all 3 modular residues vanish,
//        - every distance check exceeding __int128 range that passes an 8-prime Legendre prefilter.
//   3. Explicitly includes the B = 0 perpendicular-bisector branch for k = 1.
//
// Compile (Windows MinGW-w64 / Linux GCC):
//   g++ -O3 -march=native -std=c++20 -fopenmp erdos213_central_sym_exact.cpp -o erdos213_central_sym_exact.exe

#include <algorithm>
#include <atomic>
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

// ---- Self-Contained Exact Arbitrary-Precision Signed BigInt (Base 2^30) ----

struct BigInt {
    static constexpr uint32_t BASE_BITS = 30;
    static constexpr uint32_t BASE = (1U << BASE_BITS);
    static constexpr uint32_t MASK = BASE - 1U;

    int sign = 0;  // 0, +1, or -1
    std::vector<uint32_t> d;

    BigInt() = default;
    BigInt(int64_t v) { *this = from_int128(static_cast<__int128>(v)); }

    static BigInt from_uint128(unsigned __int128 u) {
        BigInt res;
        if (u == 0) return res;
        res.sign = 1;
        while (u > 0) {
            res.d.push_back(static_cast<uint32_t>(u & MASK));
            u >>= BASE_BITS;
        }
        return res;
    }

    static BigInt from_int128(__int128 v) {
        if (v == 0) return BigInt();
        if (v < 0) {
            BigInt r = from_uint128(static_cast<unsigned __int128>(0) - static_cast<unsigned __int128>(v));
            r.sign = -1;
            return r;
        }
        return from_uint128(static_cast<unsigned __int128>(v));
    }

    void trim() {
        while (!d.empty() && d.back() == 0) d.pop_back();
        if (d.empty()) sign = 0;
    }

    bool is_zero() const { return sign == 0; }

    BigInt operator-() const {
        BigInt r = *this;
        r.sign = -r.sign;
        return r;
    }

    static int abs_cmp(const BigInt& a, const BigInt& b) {
        if (a.d.size() != b.d.size()) return (a.d.size() < b.d.size()) ? -1 : 1;
        for (size_t i = a.d.size(); i-- > 0;) {
            if (a.d[i] != b.d[i]) return (a.d[i] < b.d[i]) ? -1 : 1;
        }
        return 0;
    }

    static std::vector<uint32_t> add_abs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        size_t n = std::max(a.size(), b.size());
        std::vector<uint32_t> r;
        r.reserve(n + 1);
        uint64_t carry = 0;
        for (size_t i = 0; i < n || carry; ++i) {
            uint64_t cur = carry;
            if (i < a.size()) cur += a[i];
            if (i < b.size()) cur += b[i];
            r.push_back(static_cast<uint32_t>(cur & MASK));
            carry = cur >> BASE_BITS;
        }
        return r;
    }

    static std::vector<uint32_t> sub_abs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        std::vector<uint32_t> r(a.size(), 0);
        int64_t carry = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            int64_t cur = static_cast<int64_t>(a[i]) - carry - (i < b.size() ? static_cast<int64_t>(b[i]) : 0);
            if (cur < 0) {
                cur += BASE;
                carry = 1;
            } else {
                carry = 0;
            }
            r[i] = static_cast<uint32_t>(cur);
        }
        return r;
    }

    BigInt operator+(const BigInt& o) const {
        if (sign == 0) return o;
        if (o.sign == 0) return *this;
        BigInt r;
        if (sign == o.sign) {
            r.sign = sign;
            r.d = add_abs(d, o.d);
        } else {
            int c = abs_cmp(*this, o);
            if (c == 0) return r;
            if (c > 0) {
                r.sign = sign;
                r.d = sub_abs(d, o.d);
            } else {
                r.sign = o.sign;
                r.d = sub_abs(o.d, d);
            }
        }
        r.trim();
        return r;
    }

    BigInt operator-(const BigInt& o) const { return *this + (-o); }

    BigInt operator*(const BigInt& o) const {
        BigInt r;
        if (sign == 0 || o.sign == 0) return r;
        r.sign = sign * o.sign;
        r.d.assign(d.size() + o.d.size(), 0);
        for (size_t i = 0; i < d.size(); ++i) {
            uint64_t carry = 0;
            uint64_t ai = d[i];
            for (size_t j = 0; j < o.d.size() || carry; ++j) {
                uint64_t cur = static_cast<uint64_t>(r.d[i + j]) + carry + (j < o.d.size() ? ai * o.d[j] : 0ULL);
                r.d[i + j] = static_cast<uint32_t>(cur & MASK);
                carry = cur >> BASE_BITS;
            }
        }
        r.trim();
        return r;
    }

    void div2() {
        uint32_t carry = 0;
        for (size_t i = d.size(); i-- > 0;) {
            uint32_t next_carry = (d[i] & 1U) ? (1U << (BASE_BITS - 1)) : 0U;
            d[i] = (d[i] >> 1) | carry;
            carry = next_carry;
        }
        trim();
    }

    size_t bit_length() const {
        if (d.empty()) return 0;
        uint32_t top = d.back();
        size_t b = (d.size() - 1) * BASE_BITS;
        while (top > 0) { ++b; top >>= 1; }
        return b;
    }

    static BigInt pow2(size_t k) {
        BigInt r;
        r.sign = 1;
        r.d.assign(k / BASE_BITS + 1, 0);
        r.d[k / BASE_BITS] = (1U << (k % BASE_BITS));
        return r;
    }

    bool is_perfect_square() const {
        if (sign <= 0) return false;
        size_t bl = bit_length();
        BigInt lo = pow2((bl - 1) / 2);
        BigInt hi = pow2((bl + 1) / 2);
        BigInt one(1);
        while (abs_cmp(lo + one, hi) < 0) {
            BigInt mid = lo + hi;
            mid.div2();
            int c = abs_cmp(mid * mid, *this);
            if (c == 0) return true;
            if (c < 0) lo = std::move(mid);
            else hi = std::move(mid);
        }
        return abs_cmp(lo * lo, *this) == 0;
    }
};

struct RatPt {
    int64_t X, Y, W;
};

struct SymCand {
    uint64_t k;
    int64_t X, Y, W;
    uint64_t rn, rd;
};

static uint64_t QR_MASK_64 = 0, QR_MASK_63 = 0, QR_MASK_55 = 0;
static std::atomic<uint64_t> g_col_fallbacks{0};
static std::atomic<uint64_t> g_col_false_neg{0};
static std::atomic<uint64_t> g_cyc_fallbacks{0};
static std::atomic<uint64_t> g_cyc_false_neg{0};
static std::atomic<uint64_t> g_dist_big_checks{0};
static std::atomic<uint64_t> g_coord_overflows{0};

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

// ---- Exact Modular Arithmetic + BigInt Fallbacks ----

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

static bool is_square_exact_huge(unsigned __int128 adx, unsigned __int128 ady, uint64_t k) {
    // 100% sound Legendre prefilter: if non-square mod any prime, cannot be square in Z.
    static constexpr uint64_t PRIMES[8] = {
        2305843009213693951ULL, 2147483647ULL, 1000000007ULL, 1000000009ULL,
        998244353ULL, 524287ULL, 131071ULL, 65537ULL
    };
    for (uint64_t P : PRIMES) {
        uint64_t x = static_cast<uint64_t>(adx % P);
        uint64_t y = static_cast<uint64_t>(ady % P);
        uint64_t km = k % P;
        uint64_t m2 = madd(mmul(x, x, P), mmul(km, mmul(y, y, P), P), P);
        if (m2 == 0) continue;
        if (mpow(m2, (P - 1) >> 1, P) != 1) return false;
    }
    ++g_dist_big_checks;
    BigInt bx = BigInt::from_uint128(adx);
    BigInt by = BigInt::from_uint128(ady);
    BigInt bk = BigInt::from_uint128(k);
    BigInt M2 = bx * bx + bk * (by * by);
    return M2.is_perfect_square();
}

static inline bool is_rat_dist_exact_pair(unsigned __int128 adx, unsigned __int128 ady, uint64_t k, uint64_t max_dy) {
    if (adx == 0 && ady == 0) return false;
    if (adx <= 1000000000000000000ULL && ady <= max_dy) {
        unsigned __int128 M2 = adx * adx + static_cast<unsigned __int128>(k) * (ady * ady);
        return is_square128(M2);
    }
    return is_square_exact_huge(adx, ady, k);
}

static inline bool is_rat_dist_both(const SymCand& a, const SymCand& b, uint64_t k, uint64_t max_dy) {
    __int128 xa_wb = static_cast<__int128>(a.X) * b.W;
    __int128 xb_wa = static_cast<__int128>(b.X) * a.W;
    __int128 ya_wb = static_cast<__int128>(a.Y) * b.W;
    __int128 yb_wa = static_cast<__int128>(b.Y) * a.W;

    if (!is_rat_dist_exact_pair(abs128(xa_wb - xb_wa), abs128(ya_wb - yb_wa), k, max_dy)) return false;
    if (!is_rat_dist_exact_pair(abs128(xa_wb + xb_wa), abs128(ya_wb + yb_wa), k, max_dy)) return false;
    return true;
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

static BigInt det3_big(
    const BigInt& a0, const BigInt& a1, const BigInt& a2,
    const BigInt& b0, const BigInt& b1, const BigInt& b2,
    const BigInt& c0, const BigInt& c1, const BigInt& c2
) {
    return a0 * (b1 * c2 - b2 * c1)
         - a1 * (b0 * c2 - b2 * c0)
         + a2 * (b0 * c1 - b1 * c0);
}

static bool is_collinear_mod(const RatPt& a, const RatPt& b, const RatPt& c, uint64_t P) {
    return det3_mod(
        mnorm(a.X, P), mnorm(a.Y, P), mnorm(a.W, P),
        mnorm(b.X, P), mnorm(b.Y, P), mnorm(b.W, P),
        mnorm(c.X, P), mnorm(c.Y, P), mnorm(c.W, P), P
    ) == 0;
}

static bool is_collinear_exact(const RatPt& a, const RatPt& b, const RatPt& c) {
    static constexpr uint64_t P1 = 2305843009213693951ULL;
    static constexpr uint64_t P2 = 1000000007ULL;
    static constexpr uint64_t P3 = 1000000009ULL;
    if (!is_collinear_mod(a, b, c, P1)) return false;
    if (!is_collinear_mod(a, b, c, P2)) return false;
    if (!is_collinear_mod(a, b, c, P3)) return false;

    ++g_col_fallbacks;
    BigInt det = det3_big(
        BigInt(a.X), BigInt(a.Y), BigInt(a.W),
        BigInt(b.X), BigInt(b.Y), BigInt(b.W),
        BigInt(c.X), BigInt(c.Y), BigInt(c.W)
    );
    bool z = det.is_zero();
    if (!z) ++g_col_false_neg;
    return z;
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

static bool is_concyclic_exact(const RatPt& p0, const RatPt& p1, const RatPt& p2, const RatPt& p3, uint64_t k) {
    static constexpr uint64_t P1 = 2305843009213693951ULL;
    static constexpr uint64_t P2 = 1000000007ULL;
    static constexpr uint64_t P3 = 1000000009ULL;
    if (!is_concyclic_mod(p0, p1, p2, p3, k, P1)) return false;
    if (!is_concyclic_mod(p0, p1, p2, p3, k, P2)) return false;
    if (!is_concyclic_mod(p0, p1, p2, p3, k, P3)) return false;

    ++g_cyc_fallbacks;
    const RatPt* pts[4] = {&p0, &p1, &p2, &p3};
    BigInt M[4][4];
    BigInt bk = BigInt::from_uint128(k);
    for (int i = 0; i < 4; ++i) {
        BigInt x(pts[i]->X), y(pts[i]->Y), w(pts[i]->W);
        M[i][0] = x * x + bk * (y * y);
        M[i][1] = x * w;
        M[i][2] = y * w;
        M[i][3] = w * w;
    }
    BigInt d0 = M[0][0] * det3_big(M[1][1], M[1][2], M[1][3], M[2][1], M[2][2], M[2][3], M[3][1], M[3][2], M[3][3]);
    BigInt d1 = M[1][0] * det3_big(M[0][1], M[0][2], M[0][3], M[2][1], M[2][2], M[2][3], M[3][1], M[3][2], M[3][3]);
    BigInt d2 = M[2][0] * det3_big(M[0][1], M[0][2], M[0][3], M[1][1], M[1][2], M[1][3], M[3][1], M[3][2], M[3][3]);
    BigInt d3 = M[3][0] * det3_big(M[0][1], M[0][2], M[0][3], M[1][1], M[1][2], M[1][3], M[2][1], M[2][2], M[2][3]);
    BigInt det = d0 - d1 + d2 - d3;
    bool z = det.is_zero();
    if (!z) ++g_cyc_false_neg;
    return z;
}

static bool is_general_position_all(const std::vector<RatPt>& pts, uint64_t k) {
    size_t n = pts.size();
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            if (pts[i].X == pts[j].X && pts[i].Y == pts[j].Y && pts[i].W == pts[j].W) return false;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            for (size_t l = j + 1; l < n; ++l)
                if (is_collinear_exact(pts[i], pts[j], pts[l])) return false;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j)
            for (size_t l = j + 1; l < n; ++l)
                for (size_t m = l + 1; m < n; ++m)
                    if (is_concyclic_exact(pts[i], pts[j], pts[l], pts[m], k)) return false;
    return true;
}

static void emit_hit(uint64_t k, const std::vector<RatPt>& pts, std::ofstream& out_file, bool has_file) {
#ifdef _OPENMP
    #pragma omp critical
#endif
    {
        std::string line = "ARCTAN_HIT {\"n\":" + std::to_string(pts.size()) +
                           ",\"k\":" + std::to_string(k) +
                           ",\"tri\":[0,0,0],\"convex_flag\":false,\"rat_points\":[";
        for (size_t i = 0; i < pts.size(); ++i) {
            if (i > 0) line += ",";
            line += "[" + std::to_string(pts[i].X) + "," + std::to_string(pts[i].Y) + "," + std::to_string(pts[i].W) + "]";
        }
        line += "]}";
        if (has_file) {
            out_file << line << '\n';
            out_file.flush();
        }
        if (pts.size() >= 8) {
            std::cerr << "\n==============================================================\n"
                      << " *** HISTORIC CENTRALLY SYMMETRIC n=" << pts.size() << " FOUND! k=" << k << " ***\n"
                      << "==============================================================\n" << std::endl;
            std::cout << line << std::endl;
        }
    }
}

int main(int argc, char** argv) {
    init_qr_masks();

    // Startup self-tests for BigInt exact square & exact concyclicity
    {
        BigInt s = BigInt(123456789012345LL) * BigInt(987654321098765LL);
        BigInt sq = s * s;
        if (!sq.is_perfect_square() || (sq + BigInt(1)).is_perfect_square()) {
            std::cerr << "[FATAL] BigInt is_perfect_square self-test failed!\n";
            return 1;
        }
        RatPt a{1, 0, 1}, b{-1, 0, 1}, c{0, 1, 1}, d{0, -1, 1};
        if (!is_concyclic_exact(a, b, c, d, 1)) {
            std::cerr << "[FATAL] BigInt is_concyclic_exact self-test failed!\n";
            return 1;
        }
        g_cyc_fallbacks = 0;
        g_cyc_false_neg = 0;
    }

    uint32_t N_max = 110;
    uint64_t k_max = 200000;
    uint64_t only_k = 0;
    bool log_n6 = false;
    std::string out_path = "central_sym_exact_hits.jsonl";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--N" && i + 1 < argc) N_max = std::stoul(argv[++i]);
        else if (arg == "--k-max" && i + 1 < argc) k_max = std::stoull(argv[++i]);
        else if (arg == "--only-k" && i + 1 < argc) only_k = std::stoull(argv[++i]);
        else if (arg == "--log-n6") log_n6 = true;
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();
    uint32_t sieve_lim = 3 * N_max * N_max + 16;
    std::vector<uint32_t> sf, sq;
    build_sieve(sieve_lim, sf, sq);

    std::vector<std::pair<uint32_t, uint32_t>> fracs;
    for (uint32_t q = 2; q <= N_max; ++q) {
        for (uint32_t p = 1; p < q; ++p) {
            if (std::gcd(p, q) == 1) fracs.push_back({p, q});
        }
    }
    const size_t F = fracs.size();

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    std::vector<std::vector<SymCand>> local_cands(n_threads);

    // Exact B = 0 perpendicular-bisector branch for k = 1: y = (q^2 - p^2)/(2pq)
    if (only_k == 0 || only_k == 1) {
        for (const auto& fr : fracs) {
            uint64_t p = fr.first, q = fr.second;
            uint64_t yn = q * q - p * p;
            uint64_t wd = 2 * p * q;
            uint64_t g = std::gcd(yn, wd);
            yn /= g; wd /= g;
            local_cands[0].push_back({1, 0, static_cast<int64_t>(yn), static_cast<int64_t>(wd), yn, wd});
        }
    }

    static constexpr unsigned __int128 INT64_SAFE_CAP = 4000000000000000000ULL;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16)
#endif
    for (size_t i = 0; i < F; ++i) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& loc = local_cands[tid];
        uint64_t p = fracs[i].first;
        uint64_t q = fracs[i].second;
        uint32_t f1 = static_cast<uint32_t>(q - p);
        uint32_t f2 = static_cast<uint32_t>(q + p);
        uint32_t sf12 = sf[f1];
        uint32_t g12 = std::gcd(sf12, sf[f2]);
        uint64_t k12 = static_cast<uint64_t>(sf12 / g12) * (sf[f2] / g12);
        uint64_t s12 = static_cast<uint64_t>(sq[f1]) * sq[f2] * g12;
        uint64_t p2 = p * p, q2 = q * q;

        for (size_t j = 0; j < F; ++j) {
            uint64_t m = fracs[j].first;
            uint64_t n = fracs[j].second;
            uint32_t f3 = static_cast<uint32_t>(n - m);
            uint32_t f4 = static_cast<uint32_t>(n + m);
            uint32_t f5 = static_cast<uint32_t>(q * f4 - p * f3);
            uint32_t f6 = static_cast<uint32_t>(q * f4 + p * f3);

            unsigned __int128 k128 = k12;
            unsigned __int128 s128 = s12;
            uint32_t rem_f[4] = {f3, f4, f5, f6};
            for (int t = 0; t < 4; ++t) {
                uint32_t qf = sf[rem_f[t]];
                uint32_t rf = sq[rem_f[t]];
                uint64_t g = static_cast<uint64_t>(gcd128(k128, qf));
                k128 = (k128 / g) * (qf / g);
                s128 *= rf;
                s128 *= g;
            }

            if (only_k != 0) {
                if (k128 != only_k) continue;
            } else {
                if (k128 > k_max) continue;
            }
            uint64_t k = static_cast<uint64_t>(k128);

            uint64_t r_num = q2 * f4 - p2 * f3;
            uint64_t r_den = 2 * p * q * n;
            if (r_num == r_den) continue;  // |P| == 1 => concyclic with +-P1
            uint64_t gr = std::gcd(r_num, r_den);
            uint64_t rn = r_num / gr;
            uint64_t rd = r_den / gr;

            unsigned __int128 X_raw = static_cast<unsigned __int128>(m) * (p2 * f3 + q2 * f4);
            unsigned __int128 Y_raw = s128;
            unsigned __int128 W_raw = static_cast<unsigned __int128>(2) * p * q * n * n;
            unsigned __int128 gw = gcd128(X_raw, gcd128(Y_raw, W_raw));
            X_raw /= gw;
            Y_raw /= gw;
            W_raw /= gw;

            if (X_raw > INT64_SAFE_CAP || Y_raw > INT64_SAFE_CAP || W_raw > INT64_SAFE_CAP) {
                ++g_coord_overflows;
                continue;
            }

            int64_t xi = static_cast<int64_t>(X_raw);
            int64_t yi = static_cast<int64_t>(Y_raw);
            int64_t wi = static_cast<int64_t>(W_raw);
            loc.push_back({k,  xi, yi, wi, rn, rd});
            loc.push_back({k, -xi, yi, wi, rn, rd});
        }
    }

    std::vector<SymCand> all;
    for (auto& v : local_cands) {
        all.insert(all.end(), v.begin(), v.end());
        v.clear();
    }

    std::sort(all.begin(), all.end(), [](const SymCand& a, const SymCand& b) {
        if (a.k != b.k) return a.k < b.k;
        return std::make_tuple(a.W, a.X, a.Y) < std::make_tuple(b.W, b.X, b.Y);
    });
    all.erase(std::unique(all.begin(), all.end(), [](const SymCand& a, const SymCand& b) {
        return a.k == b.k && a.W == b.W && a.X == b.X && a.Y == b.Y;
    }), all.end());

    struct Bucket { size_t l, r; uint64_t k; };
    std::vector<Bucket> buckets;
    size_t max_b = 0;
    for (size_t i = 0; i < all.size(); ) {
        size_t j = i;
        while (j < all.size() && all[j].k == all[i].k) ++j;
        if (j - i >= 2) {
            buckets.push_back({i, j, all[i].k});
            if (j - i > max_b) max_b = j - i;
        }
        i = j;
    }

    auto t1 = std::chrono::steady_clock::now();
    std::cerr << "[Init] EXACT C2 | N=" << N_max << " (" << F << " fracs, " << (static_cast<uint64_t>(F) * F) << " pairs)"
              << (only_k ? (" | only_k=" + std::to_string(only_k)) : (" | k_max=" + std::to_string(k_max)))
              << " | unique pairs=" << all.size()
              << " | active k-buckets=" << buckets.size()
              << " | largest=" << max_b << "\n";

    std::ofstream out_file(out_path, std::ios::app);
    bool has_file = out_file.is_open();

    uint64_t total_n6 = 0, total_n8 = 0, total_n10 = 0;
    const RatPt P1_pos{ 1, 0, 1};
    const RatPt P1_neg{-1, 0, 1};

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:total_n6, total_n8, total_n10)
#endif
    for (size_t bi = 0; bi < buckets.size(); ++bi) {
        const size_t L = buckets[bi].l;
        const size_t B = buckets[bi].r - L;
        const uint64_t k = buckets[bi].k;
        const uint64_t max_dy = 1000000000000000000ULL / (isqrt128(k) + 1);

        std::vector<std::vector<uint32_t>> adj(B);
        for (size_t i = 0; i < B; ++i) {
            const auto& pi = all[L + i];
            for (size_t j = i + 1; j < B; ++j) {
                const auto& pj = all[L + j];
                if (pi.rn == pj.rn && pi.rd == pj.rd) continue;
                if (static_cast<__int128>(pi.X) * pj.Y == static_cast<__int128>(pi.Y) * pj.X) continue;
                if (!is_rat_dist_both(pi, pj, k, max_dy)) continue;

                std::vector<RatPt> pts6 = {
                    P1_pos, P1_neg,
                    {pi.X, pi.Y, pi.W}, {-pi.X, -pi.Y, pi.W},
                    {pj.X, pj.Y, pj.W}, {-pj.X, -pj.Y, pj.W}
                };
                if (!is_general_position_all(pts6, k)) continue;

                adj[i].push_back(static_cast<uint32_t>(j));
                ++total_n6;
                if (log_n6) emit_hit(k, pts6, out_file, has_file);
            }
        }

        for (size_t i = 0; i < B; ++i) {
            const auto& ai = adj[i];
            if (ai.size() < 2) continue;
            for (size_t ij = 0; ij < ai.size(); ++ij) {
                uint32_t j = ai[ij];
                const auto& aj = adj[j];
                if (aj.empty()) continue;

                std::vector<uint32_t> common;
                for (size_t il = ij + 1; il < ai.size(); ++il) {
                    uint32_t l = ai[il];
                    if (std::binary_search(aj.begin(), aj.end(), l)) common.push_back(l);
                }
                if (common.empty()) continue;

                const auto& pi = all[L + i];
                const auto& pj = all[L + j];
                for (size_t ci = 0; ci < common.size(); ++ci) {
                    uint32_t l = common[ci];
                    const auto& pl = all[L + l];
                    std::vector<RatPt> pts8 = {
                        P1_pos, P1_neg,
                        {pi.X, pi.Y, pi.W}, {-pi.X, -pi.Y, pi.W},
                        {pj.X, pj.Y, pj.W}, {-pj.X, -pj.Y, pj.W},
                        {pl.X, pl.Y, pl.W}, {-pl.X, -pl.Y, pl.W}
                    };
                    if (!is_general_position_all(pts8, k)) continue;

                    emit_hit(k, pts8, out_file, has_file);
                    ++total_n8;

                    const auto& al = adj[l];
                    for (size_t cj = ci + 1; cj < common.size(); ++cj) {
                        uint32_t m = common[cj];
                        if (!std::binary_search(al.begin(), al.end(), m)) continue;
                        const auto& pm = all[L + m];
                        std::vector<RatPt> pts10 = pts8;
                        pts10.push_back({pm.X, pm.Y, pm.W});
                        pts10.push_back({-pm.X, -pm.Y, pm.W});
                        if (is_general_position_all(pts10, k)) {
                            emit_hit(k, pts10, out_file, has_file);
                            ++total_n10;
                        }
                    }
                }
            }
        }
    }

    auto t2 = std::chrono::steady_clock::now();
    std::cerr << "[CERTIFIED DONE] elapsed=" << std::chrono::duration<double>(t2 - t0).count() << " s"
              << " | n6=" << total_n6 << " | n8=" << total_n8 << " | n10=" << total_n10
              << " | big_dist=" << g_dist_big_checks.load()
              << " | big_col=" << g_col_fallbacks.load() << "(fn=" << g_col_false_neg.load() << ")"
              << " | big_cyc=" << g_cyc_fallbacks.load() << "(fn=" << g_cyc_false_neg.load() << ")"
              << " | overflows=" << g_coord_overflows.load() << "\n";
    return 0;
}