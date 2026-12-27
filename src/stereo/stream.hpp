#pragma once
// For calibrated stereo only: point backsolve, relative chart transport,
// reconstruction and true reprojection in a single track traversal.
template <bool refine = false>
double streamTrial(const Model &z, const State &s, EigenSchur &H, double alpha, State &v) {
    auto rot = [&](int i) { return at(H.g.data() + 6 * i); };
    auto tr = [&](int i) { return at(H.g.data() + 6 * i + 3); };
    vector<Vec> vel(z.n);
    for (int i = 0; i < z.n; ++i)
        vel[i] = applyR(s.c[i].R, tr(i));
    v.c[0] = s.c[0];
    for (int i = 0; i < z.n - 1; ++i) {
        auto &b = s.e[i];
        auto &a = v.e[i];
        a.A = rotate(b.A, alpha * (rot(i + 1) - applyR(b.A, rot(i))));
        a.d = b.d + alpha * (cross(rot(i), b.d) + applyR(s.c[i].R, tr(i + 1) - tr(i)));
        a.s = 1;
        v.L[i] = 1;
        const auto &c = v.c[i];
        v.c[i + 1] = {ortho(multiply(a.A, c.R)), c.C + applyT(c.R, a.d)};
    }
    const int shards = 32;
    double terms[shards]{};
#pragma omp parallel for schedule(static) if (z.marks >= 30000)
    for (int w = 0; w < shards; ++w) {
        double e = 0;
        for (size_t j = s.P.size() * w / shards; j < s.P.size() * (w + 1) / shards; ++j) {
            const auto &track = z.t[j];
            Vec sum{};
            for (const auto &ob : track.m) {
                int i = ob.frame;
                const auto &c = s.c[i];
                Vec r = applyR(c.R, s.P[j] - c.C);
                sum = sum + applyT(c.R, EigenSchur::metric(r, z.B, cross(rot(i), r) - vel[i]));
            }
            if (H.phase.shift != 0.)
                H.rhsP[j] += H.phase.shift * H.flowPoint[j];
            Vec p = vec(-H.rhsP[j] - H.inverseD[j] * col(sum));
            int k = track.k;
            const auto &c = s.c[k];
            const auto &a = v.c[k];
            Vec q = applyR(c.R, s.P[j] - c.C), dq = cross(rot(k), q) + applyR(c.R, p - tr(k));
            double iz = 1 / q.z;
            Vec du{iz * (dq.x - q.x * iz * dq.z), iz * (dq.y - q.y * iz * dq.z),
                   -s.u[j].z * (iz * dq.z)};
            Vec u = s.u[j] + alpha * du;
            u.z = std::max(u.z, 1.e-6);
            v.u[j] = u;
            Vec P = a.C + (1. / u.z) * applyT(a.R, {u.x, u.y, 1});
            v.P[j] = P;
            Vec gradient{};
            auto evaluate = [&](Vec point, bool pull) {
                double cost = 0.;
                for (const auto &ob : track.m) {
                    const auto &camera = v.c[ob.frame];
                    Vec y = applyR(camera.R, point - camera.C);
                    if (!(y.z > 1e-10))
                        return stereo::inf;
                    double r = 1. / y.z, x = y.x * r, t = y.y * r, h = (y.x - z.B) * r;
                    double dx = x - ob.meas.x, dy = t - ob.meas.y, dr = h - ob.meas.z;
                    cost += dx * dx + dy * dy + dr * dr;
                    if (pull)
                        gradient = gradient +
                                   applyT(camera.R, r * Vec{dx + dr, dy, -(x * dx + t * dy + h * dr)});
                }
                return cost;
            };
            double cost = evaluate(P, refine);
            if constexpr (refine) {
                // A point-only chord correction at fixed trial cameras. Map the
                // updated gradient to the frozen chart and test the exact track.
                Six temp{}, base{};
                const E3 step =
                    H.inverseD[j] * col(Corrector::pullPoint(s, v, k, j, gradient, temp, base));
                Vec d = applyR(c.R, vec(step));
                Vec alt = u - iz * Vec{d.x - s.u[j].x * d.z, d.y - s.u[j].y * d.z, -s.u[j].z * d.z};
                if (alt.z > 1e-6) {
                    Vec point = a.C + (1. / alt.z) * applyT(a.R, {alt.x, alt.y, 1});
                    double err = evaluate(point, false);
                    if (err < cost) {
                        cost = err;
                        v.P[j] = point;
                        v.u[j] = alt;
                        H.rhsP[j] += step;
                    }
                }
            }
            e += cost;
        }
        terms[w] = e;
    }
    return std::accumulate(terms, terms + shards, 0.);
}
