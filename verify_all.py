#!/usr/bin/env python3
"""
verify_all.py
Standalone arbitrary-precision verifier for all explicit constructions,
distance matrices, convex hull sizes, and conformal Mobius automorphism groups
published in:
  "Euclidean and Conformal Symmetry Obstructions, Inversion Orbits, and
   Multi-Characteristic Integral 7-Point Sets for Erdos Problem #213"
   (Ahmed Falah Hassan, Dec. 2026)

Uses ONLY Python standard library exact arithmetic (fractions.Fraction, math.isqrt).
Zero floating-point predicates.
"""

import math
from fractions import Fraction
from itertools import combinations


C3_SET = {
    "k": 3,
    "expected_d": 713,
    "expected_min": 323,
    "expected_hull": 6,
    "coords": [
        (0, 1, 1), (-3, -1, 2), (3, -1, 2),
        (42504, 9683, 15059), (-71553, 32821, 30118), (-13455, -52187, 30118),
    ],
    "expected_matrix": [
        [0, 407, 407, 392, 323, 645],
        [407, 0, 407, 645, 392, 323],
        [407, 407, 0, 323, 645, 392],
        [392, 645, 323, 0, 713, 713],
        [323, 392, 645, 713, 0, 713],
        [645, 323, 392, 713, 713, 0],
    ],
}

K7_EXPECTED_MATRIX = [
    [0, 269008, 252195, 300288, 528384, 840048, 759552],
    [269008, 0, 184943, 406640, 325424, 715520, 491920],
    [252195, 184943, 0, 235773, 285219, 596367, 577533],
    [300288, 406640, 235773, 0, 463104, 627120, 798720],
    [528384, 325424, 285219, 463104, 0, 414864, 363264],
    [840048, 715520, 596367, 627120, 414864, 0, 670800],
    [759552, 491920, 577533, 798720, 363264, 670800, 0],
]

APPENDIX_7SETS = [
    (1, 1, 5348064, 825265, 4, 5, 0, 8, "{e}",
     [(0,0,1),(50,0,1),(133,156,5),(175,-420,17),(756,192,25),(-5074,1632,175),(392350,546000,12769)]),
    (2, 1, 173500470, 32996730, 4, 5, 0, 8, "{e}",
     [(0,0,1),(51,0,1),(525,280,17),(6450,8120,187),(65875,14280,1014),(110208,43056,2125),(117273,164736,2975)]),
    (3, 1, 173500470, 32996730, 4, 5, 0, 8, "{e}",
     [(0,0,1),(187,0,1),(2052,1680,17),(2608650,-565488,18605),(6114544128,980328096,39535625),(2102958,1915056,14875),(70686,17952,625)]),
    (4, 1, 809763500, 182979720, 5, 5, 3, 2, "V4",
     [(0,0,1),(37,0,1),(1081,840,37),(-28305,19240,483),(-10545,32560,483),(-67155,613756,16905),(861175,1010100,18491)]),
    (5, 5, 9292404, 1271123, 5, 5, 0, 8, "{e}",
     [(0,0,1),(41,0,1),(1054,408,41),(82,5904,343),(7421,4592,594),(25871,6396,1372),(-1181456,518568,50421)]),
    (6, 5, 407545740, 27192348, 4, 6, 0, 8, "{e}",
     [(0,0,1),(41,0,1),(1061,240,41),(10906,-2296,297),(143705,63960,5819),(209551,-7872,5819),(538535,-182040,7921)]),
    (7, 7, 840048, 184943, 5, 5, 3, 2, "V4",
     [(0,0,1),(16,0,1),(45,15,4),(-576,12480,1849),(244224,53760,8993),(264528,137280,8993),(404928,12480,8993)]),
    (8, 7, 48677200, 8752535, 4, 5, 3, 2, "V4",
     [(0,0,1),(23,0,1),(332,60,23),(667,276,65),(4071,-828,325),(54027,4761,4160),(146901,33120,15059)]),
    (9, 11, 2489175, 171088, 4, 5, 3, 2, "V4",
     [(0,0,1),(35,0,1),(133,24,5),(167,24,5),(875,225,16),(-740,300,17),(32865,12000,1369)]),
    (10, 13, 273705355, 6023640, 5, 6, 0, 8, "{e}",
     [(0,0,1),(35,0,1),(144,24,7),(8694,-336,361),(97209,6384,5041),(1940211,336336,98549),(2313486,-104664,98549)]),
    (11, 2002, 22270, 5780, 5, 5, 3, 2, "V4",
     [(0,0,1),(22270,0,1),(30516246,54168,2227),(31979322,-238464,2227),(133227,-3144,17),(322522,-3144,17),(23468272,-932064,2227)]),
    (12, 2002, 66810, 16637, 4, 5, 3, 2, "V4",
     [(0,0,1),(66810,0,1),(91548738,162504,2227),(98596712,1148736,2227),(7690545,91800,131),(78381054,2796192,2227),(3314490,91800,131)]),
]


def rat_sqrt(q: Fraction):
    if q < 0:
        return None
    if q == 0:
        return Fraction(0)
    sn, sd = math.isqrt(q.numerator), math.isqrt(q.denominator)
    return Fraction(sn, sd) if sn * sn == q.numerator and sd * sd == q.denominator else None


def hull_size(pts) -> int:
    p = sorted(pts)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for pt in p:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], pt) <= 0:
            lo.pop()
        lo.append(pt)
    for pt in reversed(p):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], pt) <= 0:
            hi.pop()
        hi.append(pt)
    return len(lo[:-1] + hi[:-1])


def invert_at(pts, c_idx, k):
    xc, yc = pts[c_idx]
    out = []
    for i, (x, y) in enumerate(pts):
        if i == c_idx:
            out.append((Fraction(0), Fraction(0)))
        else:
            dx, dy = x - xc, y - yc
            r2 = dx * dx + k * dy * dy
            out.append((dx / r2, dy / r2))
    return out


def verify_set(pts, k):
    n = len(pts)
    assert len(set(pts)) == n, "Duplicate vertices!"
    dists, lcm_den = {}, 1
    for i in range(n):
        for j in range(i + 1, n):
            r = rat_sqrt((pts[i][0] - pts[j][0]) ** 2 + k * (pts[i][1] - pts[j][1]) ** 2)
            assert r is not None and r > 0, f"Irrational distance ({i},{j})!"
            dists[(i, j)] = r
            lcm_den = math.lcm(lcm_den, r.denominator)

    for i, j, l in combinations(range(n), 3):
        x1, y1, x2, y2, x3, y3 = *pts[i], *pts[j], *pts[l]
        assert (x2 - x1) * (y3 - y1) != (y2 - y1) * (x3 - x1), f"Collinear {(i,j,l)}!"

    R = [x * x + k * y * y for x, y in pts]
    for i, j, l, m in combinations(range(n), 4):
        a1, x1, y1 = R[j] - R[i], pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]
        a2, x2, y2 = R[l] - R[i], pts[l][0] - pts[i][0], pts[l][1] - pts[i][1]
        a3, x3, y3 = R[m] - R[i], pts[m][0] - pts[i][0], pts[m][1] - pts[i][1]
        assert a1 * (x2 * y3 - y2 * x3) - x1 * (a2 * y3 - y2 * a3) + y1 * (a2 * x3 - x2 * a3) != 0

    int_d = {pair: int(r * lcm_den) for pair, r in dists.items()}
    g = math.gcd(*int_d.values())
    int_d = {pair: val // g for pair, val in int_d.items()}

    mat = [[0] * n for _ in range(n)]
    inc = [[] for _ in range(n)]
    for (i, j), val in int_d.items():
        mat[i][j] = mat[j][i] = val
        inc[i].append(val)
        inc[j].append(val)
    sig = (k, tuple(sorted(tuple(sorted(r)) for r in inc)))
    return sig, max(int_d.values()), min(int_d.values()), hull_size(pts), mat


def find_isometry(mq, mp):
    n = len(mq)
    rq = [tuple(sorted(r)) for r in mq]
    rp = [tuple(sorted(r)) for r in mp]
    cands = [[j for j in range(n) if rp[j] == rq[i]] for i in range(n)]
    if any(not c for c in cands):
        return None
    pi, used = [-1] * n, [False] * n

    def bt(i):
        if i == n:
            return True
        for j in cands[i]:
            if not used[j] and all(mq[p][i] == mp[pi[p]][j] for p in range(i)):
                pi[i], used[j] = j, True
                if bt(i + 1):
                    return True
                pi[i], used[j] = -1, False
        return False

    return pi if bt(0) else None


def orient(a, b, c):
    v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return 1 if v > 0 else -1


def perm_order(d):
    lcm_o, vis = 1, set()
    for x in d:
        if x in vis:
            continue
        cur, c = x, 0
        while cur not in vis:
            vis.add(cur)
            cur = d[cur]
            c += 1
        lcm_o = math.lcm(lcm_o, c)
    return lcm_o


def main():
    # 1. Verify C3-symmetric 6-set
    c3_pts = [(Fraction(x, w), Fraction(y, w)) for x, y, w in C3_SET["coords"]]
    _, cd, cmin, ch, cmat = verify_set(c3_pts, C3_SET["k"])
    assert cd == C3_SET["expected_d"] and cmin == C3_SET["expected_min"]
    assert ch == C3_SET["expected_hull"] and cmat == C3_SET["expected_matrix"]
    print("[PASS] Theorem 5.1 C3-symmetric 6-set (k=3, d=713, convex 6/6, exact matrix).")

    # 2. Verify all 12 7-point sets in Table 1 & Appendix A
    all_sigs = {}
    for idx, k, exp_d, exp_min, exp_h, exp_hmax, exp_vs, exp_orb, exp_g, coords in APPENDIX_7SETS:
        pts = [(Fraction(x, w), Fraction(y, w)) for x, y, w in coords]
        sig, d, dmin, h, mat = verify_set(pts, k)
        assert d == exp_d and dmin == exp_min and h == exp_h, f"Mismatch on #{idx}"
        assert sig not in all_sigs, f"Duplicate set detected: #{idx} equals #{all_sigs[sig]}"
        all_sigs[sig] = idx
        if idx == 7:
            assert mat == K7_EXPECTED_MATRIX, "k=7 distance matrix mismatch!"

        orb_sigs = {sig}
        hmax = h
        elems = []
        for v in range(7):
            qpts = invert_at(pts, v, k)
            qsig, _, _, qh, qmat = verify_set(qpts, k)
            orb_sigs.add(qsig)
            hmax = max(hmax, qh)
            if qsig == sig:
                pi = find_isometry(qmat, mat)
                assert pi is not None
                g_pres = (orient(qpts[0], qpts[1], qpts[2]) != orient(pts[pi[0]], pts[pi[1]], pts[pi[2]]))
                gp = {"inf": pi[v], v: "inf"}
                for i in range(7):
                    if i != v:
                        gp[i] = pi[i]
                elems.append((perm_order(gp), g_pres))

        assert hmax == exp_hmax and len(elems) == exp_vs and len(orb_sigs) == exp_orb
        if exp_g == "{e}":
            assert len(elems) == 0
        elif exp_g == "V4":
            assert sorted(e[0] for e in elems) == [2, 2, 2] and all(e[1] for e in elems)

        print(f"[PASS] Set #{idx:02d} (k={k:4d}, d={d:10d}, h={h}/7, h_max={hmax}/7, G={exp_g})")

    print("\nALL 13 EXPLICIT SETS, DISTANCE MATRICES, NON-ISOMETRY CHECKS, AND MOBIUS GROUPS VERIFIED 100% EXACTLY.")


if __name__ == "__main__":
    main()