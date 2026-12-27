#pragma once
using D = MatrixXd;

// Block Cholesky whitening of the Schur system. The same matrix-vector
// kernel serves the iteration and the two true-residual checks.
struct LocalOps {
    const Graph &g;
    int n;
    V rhs;
    vector<M9> W, S;
    vector<V> work;
    explicit LocalOps(const Linear &l)
        : g(l.z), n(g.n), rhs(9 * n), W(n), S(l.H.size()), work(omp_get_max_threads(), V(9 * n)) {
        int bad = 0;
#pragma omp parallel for reduction(| : bad)
        for (int i = 0; i < n; i++) {
            LLT<M9> d(l.H[g.find(i, i)]);
            if (d.info() != Success) {
                bad = 1;
                continue;
            }
            W[i] = d.matrixU().solve(M9::Identity());
            rhs.segment<9>(9 * i).noalias() = W[i].transpose() * l.rhs.segment<9>(9 * i);
        }
        if (bad)
            throw runtime_error("nonpositive camera diagonal");
#pragma omp parallel for schedule(static)
        for (int k = 0; k < int(S.size()); k++) {
            auto [i, j] = g.pairlist[k];
            if (i == j)
                S[k].setIdentity();
            else
                S[k].noalias() = W[i].transpose() * l.H[k] * W[j];
        }
    }
    void multiply(const vector<M9> &A, const V &v, V &out) {
        out.resize(9 * n);
#pragma omp parallel
        {
            auto &y = work[omp_get_thread_num()];
            y.setZero();
#pragma omp for schedule(static)
            for (int k = 0; k < int(A.size()); k++) {
                auto [i, j] = g.pairlist[k];
                y.segment<9>(9 * i).noalias() += A[k] * v.segment<9>(9 * j);
                if (i != j)
                    y.segment<9>(9 * j).noalias() += A[k].transpose() * v.segment<9>(9 * i);
            }
#pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                auto block = out.segment<9>(9 * i);
                block.setZero();
                for (int t = 0; t < omp_get_num_threads(); t++)
                    block += work[t].segment<9>(9 * i);
            }
        }
    }
    // Exact unwhitened action on free coordinates. Project the root before
    // both products, restoring identity on its six constrained coordinates.
    void schur(const Linear &l, const V &input, V &out) {
        V v = input;
        v.segment<6>(9 * g.root).setZero();
        out.resize(9 * n);
#pragma omp parallel for schedule(static)
        for (int t = 0; t < int(g.pieces.size()); t++) {
            auto &y = work[t];
            y.setZero();
            const auto &slice = g.pieces[t];
            for (int j = slice.start; j < slice.stop; j++) {
                V3 u = V3::Zero();
                for (int h = g.off[j]; h < g.off[j + 1]; h++)
                    u.noalias() += l.cross[h] * v.segment<9>(9 * g.a[h]);
                V3 a = l.inv[j] * u;
                for (int h = g.off[j]; h < g.off[j + 1]; h++)
                    y.segment<9>(9 * g.a[h]).noalias() += l.cross[h].transpose() * a;
            }
        }
        for (int i = 0; i < n; i++) {
            auto a = out.segment<9>(9 * i);
            a.noalias() = l.camD[i] * v.segment<9>(9 * i);
            for (size_t t = 0; t < g.pieces.size(); t++)
                a -= work[t].segment<9>(9 * i);
        }
        out.segment<6>(9 * g.root) = input.segment<6>(9 * g.root);
    }
    void whiten(V &v) const {
        for (int i = 0; i < n; i++)
            v.segment<9>(9 * i) = (W[i].transpose() * v.segment<9>(9 * i)).eval();
    }
    V decode(const V &x) const {
        V y(x.size());
        for (int i = 0; i < n; i++)
            y.segment<9>(9 * i).noalias() = W[i] * x.segment<9>(9 * i);
        return y;
    }
    void project(const V &b) {
        for (int i = 0; i < n; i++)
            rhs.segment<9>(9 * i).noalias() = W[i].transpose() * b.segment<9>(9 * i);
    }
};

// Retain low-curvature search directions and the final iterate in whitened coordinates. Each
// pair contributes a positive rank-one term to the next inverse action.
// Decoupled read/write sets keep PCG's preconditioner fixed within a solve.
struct Recycle {
    static constexpr int limit = 48;
    vector<V> modes;
    int cursor = 0;
    void record(const V &p, const V &Ap) {
        const double d = p.dot(Ap);
        if (!(d > 0 && p.squaredNorm() > 2 * d))
            return;
        if (modes.size() < limit)
            modes.emplace_back();
        modes[cursor] = p / sqrt(d);
        cursor = (cursor + 1) % limit;
    }
    void apply(const V &x, V &y) const {
        y = x;
        for (const auto &p : modes)
            y.noalias() += p.dot(x) * p;
    }
};
