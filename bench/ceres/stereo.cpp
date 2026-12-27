#include "model.hpp"
using Pose = Matrix<double, 6, 1>;
using K = Matrix<double, 3, 6, RowMajor>;
struct StereoCache : ceres::EvaluationCallback {
    vector<M> initial, world;
    vector<Pose> pose;
    vector<Rot> change;
    explicit StereoCache(int n)
        : initial(n), world(n), pose(n, Pose::Zero()), change(n, Rot(pose.front().data())) {}
    void PrepareForEvaluation(bool, bool fresh) override {
        if (fresh)
            for (size_t i = 0; i < pose.size(); i++) {
                change[i] = Rot(pose[i].data());
                world[i] = change[i].R * initial[i];
            }
    }
};
struct Stereo : ceres::SizedCostFunction<3, 6, 3> {
    const StereoCache *cache;
    int i;
    double b;
    V meas;
    bool Evaluate(double const *const *p, double *res, double **j) const override {
        auto &R = cache->world[i];
        V q = R * (Map<const V>(p[1]) - Map<const V>(p[0] + 3));
        if (q.z() <= 1e-10)
            return false;
        V y = V(q.x(), q.y(), q.x() - b) / q.z();
        Map<V> out(res);
        out = y - meas;
        if (j) {
            M t;
            t << 1, 0, -y.x(), 0, 1, -y.y(), 1, 0, -y.z();
            t /= q.z();
            M d = t * R;
            if (j[0]) {
                Map<K> a(j[0]);
                a.leftCols<3>() = -t * skew(q) * cache->change[i].L;
                a.rightCols<3>() = -d;
            }
            if (j[1]) {
                Map<Matrix<double, 3, 3, RowMajor>> a(j[1]);
                a = d;
            }
        }
        return true;
    }
};
struct Callback : ceres::IterationCallback {
    double val = 0;
    ceres::CallbackReturnType operator()(const ceres::IterationSummary &i) override {
        if (i.step_is_successful)
            val = 2 * i.cost;
        report(i.iteration, val, i.linear_solver_iterations, i.step_is_successful);
        return ceres::SOLVER_CONTINUE;
    }
};
int main(int argc, char **argv) try {
    if (argc != 4)
        throw runtime_error("stereo graph attempts params.bin");
    ifstream f(argv[1], ios::binary);
    f.exceptions(ios::badbit | ios::failbit);
    auto read = [&](void *p, size_t len) { f.read((char *)p, len); };
    int h[3];
    read(h, 12);
    auto [n, m, q] = h;
    double b;
    read(&b, 8);
    if (n < 2 || n > 100000 || m <= 0 || m > 8000000 || q <= 0 || q > 30000000 || !(b > 0))
        throw runtime_error("header");
    StereoCache c(n);
    for (int i = 0; i < n; i++) {
        Matrix<double, 3, 3, RowMajor> a;
        read(a.data(), 72);
        c.initial[i] = a;
        read(c.pose[i].data() + 3, 24);
    }
    vector<array<int, 2>> tracks(m);
    read(tracks.data(), 8 * m);
    vector<V> point(m), y(q);
    read(point.data(), 24 * m);
    read(y.data(), 24 * q);
    start = Clock::now();
    cout << setprecision(17) << "iteration,sse,wall_s,cg,accepted" << endl;
    vector<Stereo> costs(q);
    ceres::Problem::Options po;
    po.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    po.evaluation_callback = &c;
    ceres::Problem problem(po);
    auto order = make_shared<ceres::ParameterBlockOrdering>();
    for (auto &p : point)
        order->AddElementToGroup(p.data(), 0);
    for (auto &x : c.pose)
        order->AddElementToGroup(x.data(), 1);
    int k = 0;
    for (int j = 0; j < m; j++) {
        auto [lo, len] = tracks[j];
        if (lo < 0 || len < 2 || lo > n - len || k > q - len)
            throw runtime_error("track");
        for (int i = lo; i < lo + len; i++, k++) {
            auto &cost = costs[k];
            cost.i = i;
            cost.cache = &c;
            cost.b = b;
            cost.meas = y[k];
            problem.AddResidualBlock(&cost, nullptr, c.pose[i].data(), point[j].data());
        }
    }
    if (k != q)
        throw runtime_error("count");
    problem.SetParameterBlockConstant(c.pose[0].data());
    Callback cb;
    ceres::Solver::Options o;
    o.num_threads = 2;
    o.linear_solver_type = ceres::SPARSE_SCHUR;
    o.sparse_linear_algebra_library_type = ceres::EIGEN_SPARSE;
    o.linear_solver_ordering = order;
    o.max_num_iterations = stoi(argv[2]);
    o.initial_trust_region_radius = 1e8;
    o.function_tolerance = 1e-10;
    o.callbacks.push_back(&cb);
    cerr << "problem_setup " << seconds() << endl;
    ceres::Solver::Summary summary;
    ceres::Solve(o, &problem, &summary);
    cerr << "through_solve " << seconds() << endl << summary.FullReport() << endl;
    if (!summary.IsSolutionUsable())
        throw runtime_error("Ceres failed");
    c.PrepareForEvaluation(false, true);
    double sse = 0;
    for (int j = 0, r = 0; j < m; j++)
        for (int l = 0; l < tracks[j][1]; l++, r++) {
            int i = tracks[j][0] + l;
            V p = c.world[i] * (point[j] - c.pose[i].tail<3>());
            if (p.z() <= 0)
                throw runtime_error("visibility");
            sse += (V(p.x(), p.y(), p.x() - b) / p.z() - y[r]).squaredNorm();
        }
    if (!(abs(sse - 2 * summary.final_cost) < 1e-8 * max(1., sse)))
        throw runtime_error("loss mismatch");
    cerr << setprecision(16) << "verified " << sse << endl;
    ofstream out;
    out.exceptions(ios::badbit | ios::failbit);
    out.open(argv[3], ios::binary);
    for (int i = 0; i < n; i++) {
        Matrix<double, 3, 3, RowMajor> a = c.world[i];
        out.write((char *)a.data(), 72);
        out.write((char *)(c.pose[i].data() + 3), 24);
    }
    out.write((char *)point.data(), 24 * m);
    out.close();
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
