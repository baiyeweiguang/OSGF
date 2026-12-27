#pragma once
#include <Eigen/Dense>
#include <ceres/ceres.h>
#include <omp.h>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <numeric>
#include <sys/resource.h>
using namespace Eigen;
using namespace std;
using C = Matrix<double, 9, 1>;
using A = Matrix<double, 9, 9>;
using B = Matrix<double, 3, 9>;
using Jc = Matrix<double, 2, 9, RowMajor>;
using Jp = Matrix<double, 2, 3, RowMajor>;
using V = Vector3d;
using M = Matrix3d;
using Vec = VectorXd;
using Clock = chrono::steady_clock;
inline Clock::time_point start;
inline double seconds() {
    return chrono::duration<double>(Clock::now() - start).count();
}
struct Obs {
    int c, p;
    double x, y;
};
struct State {
    vector<C> c;
    vector<V> p;
};
struct Graph {
    vector<Obs> obs;
    vector<int> offset;
    void load(const char *path, State &s) {
        ifstream f(path);
        f.exceptions(ios::failbit | ios::badbit);
        int n, m, q;
        f >> n >> m >> q;
        if (n < 1 || n > 100000 || m < 1 || m > 10000000 || q < 1 || q > 50000000)
            throw runtime_error("invalid header");
        s.c.resize(n);
        s.p.resize(m);
        obs.resize(q);
        offset.resize(m + 1);
        for (auto &o : obs) {
            f >> o.c >> o.p >> o.x >> o.y;
            if (o.c < 0 || o.c >= n || o.p < 0 || o.p >= m || !isfinite(o.x + o.y))
                throw runtime_error("invalid observation");
            offset[o.p + 1]++;
        }
        partial_sum(offset.begin(), offset.end(), offset.begin());
        auto byPoint = [](auto &a, auto &b) { return a.p < b.p; };
        if (!is_sorted(obs.begin(), obs.end(), byPoint))
            stable_sort(obs.begin(), obs.end(), byPoint);
        for (auto &c : s.c)
            for (double &v : c)
                f >> v;
        for (auto &p : s.p)
            for (double &v : p)
                f >> v;
        cerr << "graph " << n << " " << m << " " << q << endl;
    }
};
inline M skew(const V &x) {
    M a;
    a << 0, -x.z(), x.y(), x.z(), 0, -x.x(), -x.y(), x.x(), 0;
    return a;
}
struct Rot {
    M R, L;
    explicit Rot(const double *c) {
        V w = Map<const V>(c);
        double t = w.norm(), u = t * t;
        double a, b, d;
        if (u < 1e-6) {
            a = 1 - u / 6 + u * u / 120;
            b = .5 - u / 24 + u * u / 720;
            d = 1. / 6 - u / 120 + u * u / 5040;
        } else {
            a = sin(t) / t;
            b = (1 - cos(t)) / u;
            d = (1 - a) / u;
        }
        M W = skew(w), S = W * W;
        R = M::Identity() + a * W + b * S;
        L = M::Identity() + b * W + d * S;
    }
};
inline Vector2d eval(const Obs &o, const Rot &rot, const double *c, const V &point, Jc *jc = nullptr,
                     Jp *jp = nullptr) {
    V w = rot.R * point, q = w + Map<const V>(c + 3);
    double z = -1. / q.z();
    Vector2d v = z * q.head<2>();
    double r = v.squaredNorm(), g = 1 + r * (c[7] + r * c[8]);
    Vector2d h = c[6] * v;
    if (jc || jp) {
        Matrix2d d =
            c[6] * z * (g * Matrix2d::Identity() + 2 * (c[7] + 2 * c[8] * r) * v * v.transpose());
        Jp t;
        t.leftCols<2>() = d;
        t.col(2) = d * v;
        if (jp)
            jp->noalias() = t * rot.R;
        if (jc) {
            jc->leftCols<3>() = -t * skew(w) * rot.L;
            jc->middleCols<3>(3) = t;
            jc->col(6) = g * v;
            jc->col(7) = r * h;
            jc->col(8) = r * r * h;
        }
    }
    return g * h - Vector2d(o.x, o.y);
}
inline vector<Rot> rotations(const State &s) {
    vector<Rot> r;
    r.reserve(s.c.size());
    for (auto &c : s.c)
        r.emplace_back(c.data());
    return r;
}
inline double loss(const Graph &g, const State &s) {
    auto R = rotations(s);
    double v = 0;
#pragma omp parallel for reduction(+ : v) schedule(static)
    for (int i = 0; i < int(g.obs.size()); i++) {
        auto &o = g.obs[i];
        v += eval(o, R[o.c], s.c[o.c].data(), s.p[o.p]).squaredNorm();
    }
    return v;
}
inline void report(int i, double sse, int pcg, bool ok) {
    cout << i << "," << sse << "," << seconds() << "," << pcg << "," << ok << endl;
}
inline void check(const Graph &g, const State &s) {
    double worst = 0;
    for (size_t i = 0; i < g.obs.size(); i += 1 + g.obs.size() / 120) {
        auto o = g.obs[i];
        C c = s.c[o.c];
        V p = s.p[o.p];
        Jc jc;
        Jp jp;
        eval(o, Rot(c.data()), c.data(), p, &jc, &jp);
        for (int k = 0; k < 12; k++) {
            double &v = k < 9 ? c[k] : p[k - 9];
            double save = v, h = 1e-6 * max(1., abs(v));
            v = save + h;
            auto a = eval(o, Rot(c.data()), c.data(), p);
            v = save - h;
            auto b = eval(o, Rot(c.data()), c.data(), p);
            v = save;
            Vector2d j;
            if (k < 9)
                j = jc.col(k);
            else
                j = jp.col(k - 9);
            worst = max(worst, ((a - b) / (2 * h) - j).norm() / (1 + j.norm()));
        }
    }
    cerr << "jacobian_error " << worst << endl;
    if (!(worst < 1e-4))
        throw runtime_error("derivative check");
}
