#pragma once
#include "../control.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <numeric>
#include <chrono>
#include <iomanip>
#include <omp.h>
using namespace std;
using namespace Eigen;
using V = VectorXd;
using V2 = Vector2d;
using V3 = Vector3d;
using M3 = Matrix3d;
using V9 = Matrix<double, 9, 1>;
using M9 = Matrix<double, 9, 9>;
using M39 = Matrix<double, 3, 9>;
using M29 = Matrix<double, 2, 9>;
using M23 = Matrix<double, 2, 3>;
const double INF = numeric_limits<double>::infinity();
double now() {
    return omp_get_wtime();
}
M3 hat(const V3 &a) {
    M3 R;
    R << 0, -a.z(), a.y(), a.z(), 0, -a.x(), -a.y(), a.x(), 0;
    return R;
}
M3 cay(const V3 &a) {
    M3 Z = hat(a);
    return M3::Identity() + (Z + .5 * Z * Z) / (1 + .25 * a.squaredNorm());
}
struct Camera {
    M3 R;
    V3 C, f;
};
struct State {
    vector<Camera> c;
    vector<V3> p;
};
struct Graph {
    int n, k, m, root;
    vector<int> a, off, ord, par, anchor;
    vector<vector<int>> slot;
    vector<V2> y;
    vector<vector<int>> nb;
    struct Slice {
        int start = 0, stop = 0, count = 0;
        // All Schur blocks are lower triangular, including the diagonal.
        static size_t row(int i) { return size_t(i) * (i + 1) / 2; }
        vector<int> lookup;
    };
    vector<Slice> pieces;
    // Reverse incidence in input order. The anchor and measurement order stay fixed.
    struct Incident {
        int point, obs;
    };
    vector<int> rowStart;
    vector<Incident> incident;
    bool byRow = false, implicit = false;
    vector<pair<int, int>> pairlist;
    void load(const char *path, State &s) {
        ifstream f(path, ios::binary);
        f.exceptions(ios::failbit | ios::badbit);
        auto rd = [&](auto *a, size_t n) { f.read((char *)a, sizeof(*a) * n); };
        rd(&n, 1);
        rd(&k, 1);
        rd(&m, 1);
        if (n < 2 || n > 5000 || k < 1 || k > 2000000 || m < 1 || m > 10000000)
            throw runtime_error("bad counts");
        s.c.resize(n);
        s.p.resize(k);
        off.resize(k + 1);
        ord.resize(n);
        par.resize(n);
        a.resize(m);
        y.resize(m);
        for (auto &c : s.c) {
            V3 w, t;
            rd(w.data(), 3);
            rd(t.data(), 3);
            rd(c.f.data(), 3);
            c.R =
                w.norm() > 0 ? AngleAxisd(w.norm(), w.normalized()).toRotationMatrix() : M3::Identity();
            c.C = -c.R.transpose() * t;
        }
        static_assert(sizeof(V3) == 24 && sizeof(V2) == 16);
        rd(s.p.data(), k);
        rd(off.data(), k + 1);
        rd(a.data(), m);
        rd(y.data(), m);
        rd(ord.data(), n);
        rd(par.data(), n);
        root = ord.front();
        vector<bool> seen(n);
        for (int i : ord) {
            if (i < 0 || i >= n || seen[i])
                throw runtime_error("invalid camera ordering");
            int parent = par[i];
            if (i == root ? parent != -1 : (parent < 0 || parent >= n || !seen[parent]))
                throw runtime_error("invalid camera tree");
            seen[i] = true;
        }
        if (off.front() != 0 || off.back() != m || f.peek() != EOF)
            throw runtime_error("invalid graph layout");
    }
    int find(int i, int j) const {
        const auto &b = nb[i];
        auto it = lower_bound(b.begin(), b.end(), j);
        return it == b.end() || *it != j ? -1 : slot[i][it - b.begin()];
    }
    // Conservative dense upper bound before considering explicit assembly.
    // Equating 9x3 by 3x9 pair updates to repeated 3x9 products gives an
    // arithmetic ratio of 4.5. Allow extra traffic for the scattered blocks.
    bool worthForming(int iterations) const {
        const size_t blocks = Slice::row(n), nt = pieces.size();
        if (!iterations || blocks * sizeof(M9) > size_t(m) * sizeof(M39) / 2)
            return false;
        const size_t bytes = blocks * ((2 + nt) * sizeof(M9) + nt * sizeof(int)) +
                             size_t(m) * (sizeof(M39) + sizeof(V2)) +
                             size_t(k) * (sizeof(M3) + 3 * sizeof(V3));
        if (bytes > (size_t(8) << 30))
            return false;
        long long pairs = 0;
        for (int j = 0; j < k; j++) {
            long long d = off[j + 1] - off[j];
            pairs += d * (d + 1) / 2;
        }
        return iterations * 1LL * m > 8 * pairs;
    }
    void index(bool rowAssembly = false, bool matrixFree = false) {
        pieces.clear();
        nb.clear();
        slot.clear();
        pairlist.clear();
        incident.clear();
        rowStart.clear();
        implicit = matrixFree;
        byRow = rowAssembly;
        // Partition by the actual number of Schur outer products. In each
        // partition visit each observation once and keep track rows contiguous.
        const int nt = min(omp_get_max_threads(), 8);
        vector<long> work(k + 1);
        anchor.resize(k);
        nb.resize(n);
        slot.resize(n);
        pieces.resize(nt);
        for (int j = 0; j < k; j++) {
            int l = off[j], r = off[j + 1];
            if (l < 0 || l > m || r > m || r < l + 2)
                throw runtime_error("track");
            anchor[j] = a[(l + r) / 2];
            work[j + 1] = work[j] + long(r - l) * (implicit ? 1 : r - l + 4);
        }
        for (int i : a)
            if (i < 0 || i >= n)
                throw runtime_error("camera index");
        if (implicit) {
            // Only the reduced diagonal is required for block Jacobi. Avoid the
            // visibility clique and the per-worker square index altogether.
            vector<int> seen(n, -1);
            for (int j = 0; j < k; j++)
                for (int h = off[j]; h < off[j + 1]; h++) {
                    int i = a[h];
                    if (seen[i] == j)
                        throw runtime_error("duplicate camera in track");
                    seen[i] = j;
                }
            for (int i = 0; i < n; i++) {
                if (seen[i] < 0)
                    throw runtime_error("unobserved camera");
                nb[i].push_back(i);
                slot[i].push_back(i);
                pairlist.emplace_back(i, i);
            }
            for (int t = 0; t < nt; t++) {
                auto &s = pieces[t];
                s.count = n;
                s.start = lower_bound(work.begin(), work.end(), work[k] * t / nt) - work.begin();
                s.stop = lower_bound(work.begin(), work.end(), work[k] * (t + 1) / nt) - work.begin();
            }
            return;
        }
#pragma omp parallel for schedule(static)
        for (int t = 0; t < nt; t++) {
            auto &slice = pieces[t];
            slice.start = lower_bound(work.begin(), work.end(), work[k] * t / nt) - work.begin();
            slice.stop = lower_bound(work.begin(), work.end(), work[k] * (t + 1) / nt) - work.begin();
            slice.lookup.assign(Slice::row(n), -1);
            for (int j = slice.start; j < slice.stop; j++) {
                for (int h = off[j]; h < off[j + 1]; h++) {
                    int i = a[h];
                    int *table = slice.lookup.data() + Slice::row(i);
                    for (int l = off[j]; l < off[j + 1]; l++) {
                        int v = a[l];
                        if (v <= i && table[v] == -1)
                            table[v] = slice.count++;
                    }
                }
            }
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++) {
                bool present = false;
                for (const auto &piece : pieces)
                    if (piece.lookup[Slice::row(i) + j] >= 0) {
                        present = true;
                        break;
                    }
                if (!present)
                    continue;
                nb[i].push_back(j);
                slot[i].push_back(pairlist.size());
                if (i != j) {
                    nb[j].push_back(i);
                    slot[j].push_back(pairlist.size());
                }
                pairlist.emplace_back(i, j);
            }
        for (int i = 0; i < n; i++)
            if (find(i, i) < 0)
                throw runtime_error("unobserved camera");
        size_t blocks = 2 * pairlist.size();
        if (byRow) {
            rowStart.assign(n + 1, 0);
            for (int i : a)
                ++rowStart[i + 1];
            partial_sum(rowStart.begin(), rowStart.end(), rowStart.begin());
            auto cursor = rowStart;
            incident.resize(m);
            for (int j = 0; j < k; j++)
                for (int h = off[j]; h < off[j + 1]; h++)
                    incident[cursor[a[h]]++] = {j, h};
            for (auto &piece : pieces)
                vector<int>().swap(piece.lookup);
        } else
            for (const auto &piece : pieces)
                blocks += piece.count;
        // Protect the local benchmark from inputs with dense camera cliques.
        const size_t bytes = blocks * sizeof(M9) + size_t(m) * (sizeof(M39) + sizeof(V2)) +
                             size_t(k) * (sizeof(M3) + 3 * sizeof(V3)) +
                             (byRow ? m * sizeof(Incident) + size_t(nt) * n * sizeof(M9)
                                    : nt * Slice::row(n) * sizeof(int));
        if (bytes > (size_t(8) << 30))
            throw runtime_error("Schur workspace exceeds 8 GiB");
    }
};
inline V2 project(const V3 &q, const V3 &f) {
    double d = -1. / q[2];
    V2 u = q.head<2>() * d;
    double r = u.squaredNorm();
    return (f[0] * (1 + r * (f[1] + f[2] * r))) * u;
}
// Right world-frame rotation: R_new=R*Cay(w)^T. Center is additive.
struct Row {
    M29 A;
    M23 B;
    V2 residual;
    Row(const Camera &c, const V3 &p, const V2 &obs) {
        V3 t = p - c.C, q = c.R * t;
        double z = -1. / q[2];
        V2 u = z * q.head<2>();
        double r = u.squaredNorm();
        double d = 1 + r * (c.f[1] + r * c.f[2]), f = c.f[0];
        residual = f * d * u - obs;
        Matrix2d J =
            (f * z) * (d * Matrix2d::Identity() + (2 * (c.f[1] + 2 * c.f[2] * r)) * u * u.transpose());
        B.noalias() = J * (c.R.topRows<2>() + u * c.R.row(2));
        A.leftCols<3>().noalias() = B * hat(t);
        A.middleCols<3>(3) = -B;
        A.col(6) = d * u;
        A.col(7) = (f * r) * u;
        A.col(8) = (f * r * r) * u;
    }
};
double loss(const Graph &z, const State &s) {
    double out[64]{};
#pragma omp parallel for schedule(dynamic, 1)
    for (int w = 0; w < 64; w++) {
        double sum = 0;
        for (int j = z.k * w / 64; j < z.k * (w + 1) / 64; j++)
            for (int h = z.off[j]; h < z.off[j + 1]; h++) {
                auto &c = s.c[z.a[h]];
                V3 q = c.R * (s.p[j] - c.C);
                sum += (project(q, c.f) - z.y[h]).squaredNorm();
            }
        out[w] = sum;
    }
    double val = accumulate(out, out + 64, 0.);
    return isfinite(val) ? val : INF;
}
struct Chart {
    vector<V3> w, b, h;
    vector<double> r;
    void form(const Graph &z, const State &s, const V &d, const vector<V3> &p) {
        w.resize(z.n);
        b.resize(z.n);
        h.resize(z.k);
        r.resize(z.k);
        for (int i : z.ord) {
            int f = z.par[i];
            if (f < 0) {
                w[i].setZero();
                b[i].setZero();
                continue;
            }
            auto A = d.segment<3>(9 * f);
            w[i] = d.segment<3>(9 * i) - A;
            b[i] = d.segment<3>(9 * i + 3) - d.segment<3>(9 * f + 3) - A.cross(s.c[i].C - s.c[f].C);
        }
#pragma omp parallel for
        for (int j = 0; j < z.k; j++) {
            int i = z.anchor[j];
            auto &c = s.c[i];
            V3 t = s.p[j] - c.C;
            h[j] = p[j] - d.segment<3>(9 * i + 3) - d.segment<3>(9 * i).cross(t);
            r[j] = c.R.row(2).dot(h[j]) / c.R.row(2).dot(t);
        }
    }
    void trial(const Graph &z, const State &s, State &v, const V &d, double a, double l) const {
        vector<M3> Q(z.n);
        v.c.resize(z.n);
        v.p.resize(z.k);
        for (int i : z.ord) {
            auto &t = v.c[i];
            auto &c = s.c[i];
            int f = z.par[i];
            t.f = c.f + l * d.segment<3>(9 * i + 6);
            if (f < 0) {
                t.C = c.C;
                t.R = c.R;
                Q[i].setIdentity();
                continue;
            }
            Q[i] = Q[f] * cay(a * w[i]);
            t.R = c.R * Q[i].transpose();
            t.C = v.c[f].C + Q[f] * (c.C - s.c[f].C + l * b[i]);
        }
#pragma omp parallel for
        for (int j = 0; j < z.k; j++) {
            int i = z.anchor[j];
            v.p[j] = v.c[i].C + Q[i] * (s.p[j] - s.c[i].C + (l / (1 - l * r[j])) * h[j]);
        }
    }
};
void worldTrial(const Graph &z, const State &s, State &v, const V &d, const vector<V3> &p, double t) {
    v.c.resize(z.n);
    v.p.resize(z.k);
    for (int i = 0; i < z.n; i++) {
        v.c[i] = {s.c[i].R * cay(t * d.segment<3>(9 * i)).transpose(),
                  s.c[i].C + t * d.segment<3>(9 * i + 3), s.c[i].f + t * d.segment<3>(9 * i + 6)};
    }
#pragma omp parallel for
    for (int j = 0; j < z.k; j++)
        v.p[j] = s.p[j] + t * p[j];
}

// Direct LDL^T of a damped point normal block. Store only the symmetric
// inverse, shared by the reduced diagonal, the action and point recovery.
inline bool pointInverse(const M3 &C, M3 &out) {
    if (!(C(0, 0) > 0))
        return false;
    double a = 1. / C(0, 0), x = a * C(1, 0), y = a * C(2, 0);
    double d = C(1, 1) - x * C(1, 0), h = C(2, 1) - x * C(2, 0);
    if (!(d > 0))
        return false;
    double b = 1. / d, z = h * b, e = C(2, 2) - y * C(2, 0) - z * h;
    if (!(e > 0))
        return false;
    double c = 1. / e, t = x * z - y;
    out(0, 0) = a + x * x * b + t * t * c;
    out(1, 0) = out(0, 1) = -x * b - z * t * c;
    out(2, 0) = out(0, 2) = t * c;
    out(1, 1) = b + z * z * c;
    out(2, 1) = out(1, 2) = -z * c;
    out(2, 2) = c;
    return true;
}

struct Linear {
    const Graph &z;
    vector<M9> H, camD;
    vector<M39> cross;
    vector<M3> inv;
    vector<V3> gp, bp, diagP;
    vector<V2> velocity;
    V rhs, endpoint, force, diagC;
    struct Accum {
        vector<M9> lower, cam;
        V ar, br;
        double aa = 0, ab = 0, bb = 0;
    };
    vector<Accum> accum;
    double aa = 0, ab = 0, bb = 0;
    osg::Phase phase;
    Linear(const Graph &g)
        : z(g), H(z.pairlist.size()), camD(z.implicit ? z.n : 0), cross(z.m), inv(z.k), gp(z.k),
          bp(z.k), diagP(z.k), velocity(z.m), rhs(9 * z.n), endpoint(9 * z.n), force(9 * z.n),
          diagC(9 * z.n), accum(z.pieces.size()) {
        for (size_t t = 0; t < accum.size(); t++) {
            auto &c = accum[t];
            if (!z.byRow)
                c.lower.resize(z.pieces[t].count);
            c.cam.resize(z.n);
            c.ar.resize(9 * z.n);
            c.br.resize(9 * z.n);
        }
    }
    // Keep all observation and point storage, including the reference column.
    void materialize() {
        H.resize(z.pairlist.size());
        for (size_t t = 0; t < accum.size(); t++)
            accum[t].lower.resize(z.pieces[t].count);
    }
    // One writer per lower block row. Preserve the original slice reductions
    // so all inner products and merge orders agree with the track implementation.
    void assembleRows() {
#pragma omp parallel num_threads(static_cast<int>(z.pieces.size()))
        {
            vector<M9> row(z.n);
#pragma omp for schedule(dynamic, 1)
            for (int i = 0; i < z.n; i++) {
                int count = upper_bound(z.nb[i].begin(), z.nb[i].end(), i) - z.nb[i].begin();
                for (int t = 0; t < count; t++)
                    H[z.slot[i][t]].setZero();
                int at = z.rowStart[i];
                for (const auto &slice : z.pieces) {
                    if (at == z.rowStart[i + 1])
                        break;
                    if (z.incident[at].point >= slice.stop)
                        continue;
                    for (int t = 0; t < count; t++)
                        row[z.nb[i][t]].setZero();
                    while (at < z.rowStart[i + 1] && z.incident[at].point < slice.stop) {
                        auto [j, h] = z.incident[at++];
                        M39 B = inv[j] * cross[h];
                        for (int k = z.off[j]; k < z.off[j + 1]; k++) {
                            int v = z.a[k];
                            if (v <= i)
                                row[v].noalias() -= B.transpose() * cross[k];
                        }
                    }
                    for (int t = 0; t < count; t++)
                        H[z.slot[i][t]] += row[z.nb[i][t]];
                }
            }
        }
    }
    bool build(const State &s, double mu, bool reset) {
        if (z.implicit)
            return buildImpl<true>(s, mu, reset);
        return buildImpl<false>(s, mu, reset);
    }
    template <bool implicit> bool buildImpl(const State &s, double mu, bool reset) {
        int bad = 0;
#pragma omp parallel for schedule(static) reduction(| : bad)
        for (int t = 0; t < (int)z.pieces.size(); t++) {
            auto &owned = accum[t];
            const auto &slice = z.pieces[t];
            for (auto &A : owned.lower)
                A.setZero();
            for (auto &A : owned.cam)
                A.setZero();
            owned.ar.setZero();
            owned.br.setZero();
            owned.aa = owned.ab = owned.bb = 0.;
            for (int j = slice.start; j < slice.stop; j++) {
                V3 a = V3::Zero(), b = V3::Zero();
                M3 C = M3::Zero();
                int l = z.off[j], r = z.off[j + 1];
                for (int h = l; h < r; h++) {
                    int i = z.a[h];
                    Row J(s.c[i], s.p[j], z.y[h]);
                    if (reset)
                        velocity[h] = -J.residual;
                    C.noalias() += J.B.transpose() * J.B;
                    a.noalias() -= J.B.transpose() * J.residual;
                    if (!reset)
                        b.noalias() += J.B.transpose() * velocity[h];
                    cross[h].noalias() = J.B.transpose() * J.A;
                    owned.cam[i].noalias() += J.A.transpose() * J.A;
                    owned.ar.segment<9>(9 * i).noalias() -= J.A.transpose() * J.residual;
                    if (!reset)
                        owned.br.segment<9>(9 * i).noalias() += J.A.transpose() * velocity[h];
                }
                gp[j] = a;
                bp[j] = reset ? a : b;
                diagP[j] = C.diagonal().cwiseMax(1e-24);
                C.diagonal() += mu * diagP[j];
                if constexpr (implicit) {
                    if (!pointInverse(C, inv[j])) {
                        bad = 1;
                        continue;
                    }
                } else {
                    LLT<M3> dec(C);
                    if (dec.info() != Success) {
                        bad = 1;
                        continue;
                    }
                    inv[j] = dec.solve(M3::Identity());
                }
                const V3 p0 = inv[j] * a;
                owned.aa += a.dot(p0);
                if (!reset) {
                    owned.ab += b.dot(p0);
                    owned.bb += b.dot(inv[j] * b);
                }
                for (int h = l; h < r; h++) {
                    int i = z.a[h];
                    M39 B = inv[j] * cross[h];
                    owned.ar.segment<9>(9 * i).noalias() -= B.transpose() * a;
                    if (!reset)
                        owned.br.segment<9>(9 * i).noalias() -= B.transpose() * b;
                    if constexpr (implicit) {
                        // Each observation contributes one symmetric reduced diagonal.
                        auto &d = owned.lower[i];
                        for (int k = 0; k < 9; ++k)
                            for (int l = k; l < 9; ++l)
                                d(l, k) -= B.col(l).dot(cross[h].col(k));
                        continue;
                    }
                    if (z.byRow)
                        continue;
                    const int *map = slice.lookup.data() + Graph::Slice::row(i);
                    for (int k = l; k < r; k++) {
                        int v = z.a[k];
                        if (v <= i)
                            owned.lower[map[v]].noalias() -= B.transpose() * cross[k];
                    }
                }
            }
        }
        if (bad)
            return false;
        if (z.byRow)
            assembleRows();
        aa = ab = bb = 0;
        endpoint.setZero();
        force.setZero();
        for (const auto &c : accum) {
            endpoint += c.ar;
            aa += c.aa;
            if (!reset) {
                force += c.br;
                ab += c.ab;
                bb += c.bb;
            }
        }
        if (reset) {
            force = endpoint;
            ab = bb = aa;
        }
#pragma omp parallel for schedule(static)
        for (int k = 0; k < (int)H.size(); k++) {
            auto [i, j] = z.pairlist[k];
            auto &A = H[k];
            if (!z.byRow) {
                A.setZero();
                for (size_t t = 0; t < accum.size(); t++) {
                    int id = z.implicit ? i : z.pieces[t].lookup[Graph::Slice::row(i) + j];
                    if (id >= 0)
                        A += accum[t].lower[id];
                }
            }
            if (i == j) {
                M9 C = M9::Zero();
                for (auto &c : accum)
                    C += c.cam[i];
                diagC.segment<9>(9 * i) = C.diagonal().cwiseMax(1e-24);
                A += C;
                A.diagonal() += mu * diagC.segment<9>(9 * i);
                if (z.implicit) {
                    A.triangularView<StrictlyUpper>() = A.transpose().triangularView<StrictlyUpper>();
                    camD[i] = C;
                    camD[i].diagonal() += mu * diagC.segment<9>(9 * i);
                }
                A = (.5 * (A + A.transpose())).eval();
            }
        }
        const int u = z.root;
        endpoint.segment<6>(9 * u).setZero();
        force.segment<6>(9 * u).setZero();
        for (int j : z.nb[u]) {
            auto &B = H[z.find(u, j)];
            if (u >= j)
                B.topRows<6>().setZero();
            if (u <= j)
                B.leftCols<6>().setZero();
            if (u == j)
                B.topLeftCorner<6, 6>().setIdentity();
        }
        rhs = endpoint;
        return rhs.allFinite() && force.allFinite();
    }
    // Block-elimination metric. Include the private coordinates, even when the
    // camera residual vanishes, so that pure landmark motion is represented.
    void blend(const vector<M9> &W, V &white, double cap) {
        double a = aa, c = ab, b = bb;
        for (int i = 0; i < z.n; i++) {
            const V9 u = white.segment<9>(9 * i);
            V9 v = W[i].transpose() * force.segment<9>(9 * i);
            a += u.squaredNorm();
            c += u.dot(v);
            b += v.squaredNorm();
        }
        phase = osg::phase(a, c, b, cap);
        rhs = endpoint + phase.shift * force;
        for (int i = 0; i < z.n; i++)
            white.segment<9>(9 * i).noalias() = W[i].transpose() * rhs.segment<9>(9 * i);
    }
    void recover(const V &d, vector<V3> &p) const {
        p.resize(z.k);
#pragma omp parallel for schedule(static)
        for (int j = 0; j < z.k; j++) {
            V3 b = gp[j] + phase.shift * bp[j];
            for (int h = z.off[j]; h < z.off[j + 1]; h++)
                b.noalias() -= cross[h] * d.segment<9>(9 * z.a[h]);
            p[j] = inv[j] * b;
        }
    }
    // For exact point recovery, the full endpoint slope equals this Schur pairing.
    double slope(const V &d) const { return endpoint.dot(d) + aa + phase.shift * ab; }
    double predicted(const V &d, const vector<V3> &p, double mu,
                     double gain = std::numeric_limits<double>::quiet_NaN()) const {
        // Convert the solver's reduced gain to the original endpoint SSE drop.
        // An exact solve also permits gain = rhs' d (used by the dense check).
        if (std::isnan(gain))
            gain = rhs.dot(d);
        double bound = gain + aa - phase.shift * (2 * force.dot(d) + phase.shift * bb);
        double q = diagC.dot(d.cwiseProduct(d));
#pragma omp parallel for reduction(+ : q) schedule(static)
        for (int j = 0; j < z.k; j++)
            q += diagP[j].dot(p[j].cwiseProduct(p[j]));
        return bound + mu * q;
    }
};
