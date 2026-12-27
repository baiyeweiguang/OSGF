#include "model.hpp"
struct Cache : ceres::EvaluationCallback {
    const State &s;
    vector<Rot> R;
    explicit Cache(const State &state) : s(state), R(rotations(s)) {}
    void PrepareForEvaluation(bool, bool fresh) override {
        if (fresh)
            for (size_t i = 0; i < R.size(); i++)
                R[i] = Rot(s.c[i].data());
    }
};
struct Cost : ceres::SizedCostFunction<2, 9, 3> {
    const Obs *o;
    const Rot *r;
    bool Evaluate(double const *const *p, double *res, double **j) const override {
        Jc jc;
        Jp jp;
        Map<Vector2d> out(res);
        out = eval(*o, *r, p[0], Map<const V>(p[1]), j ? &jc : nullptr, j ? &jp : nullptr);
        if (j && j[0]) {
            Map<Jc> m(j[0]);
            m = jc;
        }
        if (j && j[1]) {
            Map<Jp> m(j[1]);
            m = jp;
        }
        return out.allFinite();
    }
};
struct Log : ceres::IterationCallback {
    double cost = 0;
    ceres::CallbackReturnType operator()(const ceres::IterationSummary &i) override {
        if (i.step_is_successful)
            cost = 2 * i.cost;
        report(i.iteration, cost, i.linear_solver_iterations, i.step_is_successful);
        return ceres::SOLVER_CONTINUE;
    }
};
void reference(const Graph &g, State &s, int limit, int root) {
    Cache cache(s);
    vector<Cost> costs(g.obs.size());
    ceres::Problem::Options po;
    po.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    po.evaluation_callback = &cache;
    ceres::Problem problem(po);
    auto order = make_shared<ceres::ParameterBlockOrdering>();
    for (auto &p : s.p)
        order->AddElementToGroup(p.data(), 0);
    for (auto &c : s.c)
        order->AddElementToGroup(c.data(), 1);
    for (size_t i = 0; i < g.obs.size(); i++) {
        auto &o = g.obs[i];
        costs[i].o = &o;
        costs[i].r = &cache.R[o.c];
        problem.AddResidualBlock(&costs[i], nullptr, s.c[o.c].data(), s.p[o.p].data());
    }
    // Match OSGF's spanning-tree gauge while leaving the intrinsics free.
    if (root >= 0) {
        problem.SetManifold(s.c.at(root).data(), new ceres::SubsetManifold(9, {0, 1, 2, 3, 4, 5}));
        cerr << "fixed_pose " << root << endl;
    }
    Log log;
    ceres::Solver::Options o;
    o.num_threads = 2;
    o.linear_solver_type = ceres::ITERATIVE_SCHUR;
    o.preconditioner_type = ceres::SCHUR_JACOBI;
    o.linear_solver_ordering = order;
    o.jacobi_scaling = false;
    o.max_num_iterations = limit;
    o.max_linear_solver_iterations = 50;
    o.eta = .1;
    o.function_tolerance = 0;
    o.gradient_tolerance = 0;
    o.parameter_tolerance = 0;
    o.callbacks.push_back(&log);
    cerr << "problem_setup " << seconds() << endl;
    ceres::Solver::Summary summary;
    ceres::Solve(o, &problem, &summary);
    cerr << "through_solve " << seconds() << endl << summary.FullReport() << endl;
    if (!summary.IsSolutionUsable())
        throw runtime_error("Ceres failed");
}
int main(int argc, char **argv) try {
    if (argc != 5 && argc != 6)
        throw runtime_error("bal graph ceres attempts output.bin [fixed_pose_for_ceres]");
    int root = argc == 6 ? stoi(argv[5]) : -1;
    if (argc == 6 && (root < 0 || string(argv[2]) != "ceres"))
        throw runtime_error("invalid fixed pose");
    omp_set_dynamic(0);
    omp_set_num_threads(2);
    int limit = stoi(argv[3]);
    if (limit < 1 || limit > 100)
        throw runtime_error("invalid iteration count");
    Graph g;
    State s;
    g.load(argv[1], s);
    check(g, s);
    cout << setprecision(17) << "iteration,sse,wall_s,cg,accepted" << endl;
    start = Clock::now();
    if (string(argv[2]) == "ceres")
        reference(g, s, limit, root);
    else
        throw runtime_error("method");
    cerr << "through_cleanup " << seconds() << endl;
    rusage stats{};
    getrusage(RUSAGE_SELF, &stats);
    cerr << "maxrss_native " << stats.ru_maxrss << endl;
    ofstream f;
    f.exceptions(ios::badbit | ios::failbit);
    f.open(argv[4], ios::binary);
    for (auto &c : s.c)
        f.write((const char *)c.data(), 72);
    for (auto &p : s.p)
        f.write((const char *)p.data(), 24);
    f.close();
} catch (const exception &e) {
    cerr << e.what() << endl;
    return 1;
}
