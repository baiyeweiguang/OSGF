// Cross-check the implicit product, fixed-pose projection, and point recovery
// against explicit Schur assembly on a graph with unordered, unequal tracks.
#include "bal.hpp"
#include "basis.hpp"
#include <random>

int main() try {
    mt19937 random(19);
    normal_distribution<double> noise(0, 1);
    Graph g;
    g.n = 15;
    g.k = 512;
    g.root = 10;
    State s;
    for (int i = 0; i < g.n; i++)
        s.c.push_back({cay(V3(.03 * i, .002 * i, 0)), V3(.1 * i, .2, 0), V3(500, .01, .001)});
    g.off.push_back(0);
    vector<int> ids(g.n);
    iota(ids.begin(), ids.end(), 0);
    for (int j = 0; j < g.k; j++) {
        shuffle(ids.begin(), ids.end(), random);
        s.p.emplace_back(noise(random), noise(random), -6. + .5 * noise(random));
        for (int k = 0; k < 2 + j % (g.n - 1); k++) {
            auto &c = s.c[ids[k]];
            g.a.push_back(ids[k]);
            g.y.push_back(project(c.R * (s.p[j] - c.C), c.f) + V2(noise(random), noise(random)));
        }
        g.off.push_back(g.a.size());
    }
    g.m = g.a.size();
    Graph h = g;
    g.index();
    h.index(false, true);
    Linear full(g), fast(h);
    double worst = 0;
    auto match = [&](const V &a, const V &b) {
        double e = (a - b).norm() / max(1., a.norm());
        if (!(e < 1e-9))
            throw runtime_error("operator mismatch: " + to_string(e));
        worst = max(worst, e);
    };
    for (double mu : {.01, 1e-5, 1e-8}) {
        bool reset = mu == .01;
        if (!full.build(s, mu, reset) || !fast.build(s, mu, reset))
            throw runtime_error("assembly");
        LocalOps ref(full), op(fast);
        full.blend(ref.W, ref.rhs, 1.);
        fast.blend(op.W, op.rhs, 1.);
        match(ref.rhs, op.rhs);
        match(full.rhs, fast.rhs);
        for (int k = 0; k < 6; k++) {
            V x = V::Random(9 * g.n), a, b;
            ref.multiply(full.H, x, a);
            op.schur(fast, x, b);
            match(a, b);
            ref.multiply(ref.S, x, a);
            op.schur(fast, op.decode(x), b);
            op.whiten(b);
            match(a, b);
            vector<V3> p, q;
            full.recover(x, p);
            fast.recover(x, q);
            for (int j = 0; j < g.k; j++)
                match(p[j], q[j]);
        }
        // Recompute the reported inexact decrease independently using the
        // explicitly whitened system. A small final increment is not a bound.
        auto apply = [&](const V &x, V &y) {
            op.schur(fast, op.decode(x), y);
            op.whiten(y);
        };
        auto identity = [](const V &x, V &y) { y = x; };
        auto check = [](const V &x) { return x.allFinite(); };
        auto result = osg::solve(op.rhs, apply, identity, check, .005, .05);
        V Ax;
        ref.multiply(ref.S, result.x, Ax);
        const double decrease = result.x.dot(2 * ref.rhs - Ax);
        if (!(decrease > 0 && abs(result.gain - decrease) < 1e-8 * decrease &&
              abs(result.tail - (ref.rhs - Ax).squaredNorm()) < 1e-8 * decrease))
            throw runtime_error("incorrect inexact gain or residual");
        s.c[1].C.x() += .001;
    }
    if (h.worthForming(0) || !h.worthForming(1000))
        throw runtime_error("assembly cost guard");
    h.index();
    fast.materialize();
    if (!full.build(s, .0001, false) || !fast.build(s, .0001, false))
        throw runtime_error("reindex");
    LocalOps left(full), right(fast);
    full.blend(left.W, left.rhs, .5);
    fast.blend(right.W, right.rhs, .5);
    match(left.rhs, right.rhs);
    V x = V::Random(9 * g.n), a, b;
    left.multiply(left.S, x, a);
    right.multiply(right.S, x, b);
    match(a, b);
    Recycle memory;
    memory.record(x, .01 * x);
    memory.apply(x, a);
    if (!(x.dot(a) > 0))
        throw runtime_error("nonpositive recycled action");
    cout << "matched explicit action, whitening, RHS and recovery, max scaled error " << worst << endl;
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
