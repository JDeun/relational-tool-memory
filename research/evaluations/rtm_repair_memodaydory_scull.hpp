#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace scull {

constexpr int D = 64, F = 32;

struct KeyValue {
    double k[D], v[F];
};

struct Input {
    double u[D], q[D], w[F];
    KeyValue steps[192];
};

struct State {
    double x[F][D];
};

struct Sketch {
    double axis[D], center[D], e, z, radius;
};

namespace detail {

constexpr double beta = 0.8, decay = 0.95, tol = 1e-10;

inline double dot(const double* a, const double* b) {
    double sum = 0.0;
    for (int i = 0; i < D; ++i) sum += a[i] * b[i];
    return sum;
}

inline double gain(double norm) {
    return 1.0 / std::sqrt(1.0 + norm * norm);
}

// Maximum distance after contracting one unit-key component by h and
// adding a displacement of magnitude b along that same key.
inline double radius(double e, double h, double b) {
    const double t = h == 1.0 ? e : std::min(e, h * b / (1.0 - h * h));
    return std::hypot(std::sqrt((e - t) * (e + t)), h * t + b);
}

inline void transport(Sketch& sk, const double* w, const double* k,
                      const double* r, double tail2, double base_gain) {
    // A first-column write only changes residual component zero. All
    // discarded components are the same multiple of the original tail.
    double tail_w = 0.0;
    for (int j = 1; j < F; ++j) tail_w += r[j] * w[j];
    const double x0 = r[0] - dot(k, sk.axis);
    const double s = std::sqrt(x0 * x0 + tail2);
    const double g = gain(s);
    const double xw = x0 * w[0] + tail_w;
    const double kept = beta * (g * x0 - base_gain * r[0]);
    const double scale = beta * (g - base_gain);
    const double bw = scale * tail_w;
    const double kc = dot(k, sk.center);

    // OAR uses the unrestricted state-error ball, not FIN's slab.
    const double low = gain(s + sk.e);
    const double high = gain(std::max(0.0, s - sk.e));
    const double mid = 0.5 * (low + high);
    const auto shift = [=](double c) { return bw + beta * (c - g) * xw; };
    const double move = shift(mid) - beta * mid * kc;
    for (int i = 0; i < D; ++i) {
        sk.axis[i] += kept * k[i];
        sk.center[i] += move * k[i];
    }

    const auto ball = [&](double c) {
        return radius(sk.radius, 1.0 - beta * c,
                      beta * std::abs((c - mid) * (xw - kc)));
    };
    const auto direction = [&](double c) {
        return radius(sk.z, 1.0 - beta * c, std::abs(shift(c)));
    };
    sk.radius = std::max(ball(low), ball(high));
    sk.e = radius(sk.e, 1.0 - beta * (low * low * low),
                  std::abs(scale) * std::sqrt(tail2));
    sk.z = std::min(sk.e, std::max(direction(low), direction(high)));
}

// The base and written paths use the same layout, soft response, arithmetic
// order and in-place state update. The only vector scratch is the residual.
template <bool Track>
inline double run(const Input& input, int tokens, State& state, bool written,
                  Sketch* sk) {
    if (tokens < 0 || tokens > 64) std::abort();
    for (auto& row : state.x) std::fill_n(row, D, 0.0);
    if (written) std::copy_n(input.u, D, state.x[0]);
    if constexpr (Track) {
        std::copy_n(input.u, D, sk->axis);
        std::fill_n(sk->center, D, 0.0);
        sk->e = sk->z = sk->radius = 0.0;
    }

    for (int t = 0; t < tokens; ++t) {
        for (auto& row : state.x)
            for (double& value : row) value *= decay;
        if constexpr (Track) {
            for (int i = 0; i < D; ++i) {
                sk->axis[i] *= decay;
                sk->center[i] *= decay;
            }
            sk->e *= decay;
            sk->z *= decay;
            sk->radius *= decay;
        }
        for (int j = 0; j < 3; ++j) {
            const KeyValue& kv = input.steps[3 * t + j];
            double r[F];
            for (int f = 0; f < F; ++f)
                r[f] = kv.v[f] - dot(kv.k, state.x[f]);
            double tail2 = 0.0;
            for (int f = 1; f < F; ++f) tail2 += r[f] * r[f];
            const double g = gain(std::sqrt(r[0] * r[0] + tail2));
            if constexpr (Track) transport(*sk, input.w, kv.k, r, tail2, g);
            for (int f = 0; f < F; ++f) {
                const double coefficient = beta * (g * r[f]);
                for (int i = 0; i < D; ++i)
                    state.x[f][i] += kv.k[i] * coefficient;
            }
        }
    }
    double score = 0.0;
    for (int f = 0; f < F; ++f)
        score += dot(input.q, state.x[f]) * input.w[f];
    if (!std::isfinite(score)) std::abort();
    return score;
}

inline int sign(double x) {
    if (!std::isfinite(x)) std::abort();
    return (x > 0.0) - (x < 0.0);
}

}  // namespace detail

// Caller supplies finite data with unit u, q, w and keys, as in KEEL.
inline double full(const Input& input, int tokens, State& state, bool written) {
    return detail::run<false>(input, tokens, state, written, nullptr);
}

inline std::pair<int, bool> certified(const Input& input, int tokens, State& state,
                                      Sketch& sk, bool effect) {
    const double base = detail::run<true>(input, tokens, state, false, &sk);
    const double mu = detail::dot(input.q, sk.center);
    const double low = std::max(-sk.z, mu - sk.radius);
    const double high = std::min(sk.z, mu + sk.radius);
    const double axis = detail::dot(input.q, sk.axis) * input.w[0];
    if (!std::isfinite(mu) || !std::isfinite(sk.radius) || !std::isfinite(sk.z)
        || !std::isfinite(sk.e) || !std::isfinite(axis) || low > high + detail::tol)
        std::abort();
    const double estimate = axis + (low + high) * 0.5 + (effect ? 0.0 : base);
    const double bound = std::max(0.0, (high - low) * 0.5);
    if (std::abs(estimate) > bound + detail::tol)
        return {detail::sign(estimate), false};
    // The terminal read is saved. The caller's one state buffer now holds
    // the written path instead of the original base, with no restoration.
    const double changed = full(input, tokens, state, true);
    return {detail::sign(effect ? changed - base : changed), true};
}

}  // namespace scull
