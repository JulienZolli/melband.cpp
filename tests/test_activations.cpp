// Vectorized tanh / GELU (activations.cpp) against the scalar libm versions, and the scalar fallback itself.
#include "activations.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int failures = 0;

static void Compare(const char* name, void (*fast)(int, float*, const float*), void (*ref)(int, float*, const float*),
                    const std::vector<float>& x, double atol, double xtol) {
    const int n = static_cast<int>(x.size());
    std::vector<float> a(x.size()), b(x.size());
    fast(n, a.data(), x.data());
    ref(n, b.data(), x.data());
    double worst = 0.0;
    int worst_i = 0;
    for (int i = 0; i < n; ++i) {
        const double err = std::fabs(static_cast<double>(a[i]) - b[i]);
        const double tol = atol + xtol * std::fabs(static_cast<double>(x[i]));
        if (!std::isfinite(a[i]) || err > tol) {
            if (failures < 10) std::fprintf(stderr, "%s(%g) = %.9g, expected %.9g\n", name, x[i], a[i], b[i]);
            ++failures;
        }
        if (err > worst) { worst = err; worst_i = i; }
    }
    std::printf("%s: max abs error %.3g at x = %g over %d values\n", name, worst, x[worst_i], n);
}

int main() {
    std::printf("vector path: %s\n", bsr::HasVectorActivations() ? "AVX2+FMA" : "none (scalar)");

    // dense sweep, odd length so the scalar tail runs too, plus edge values
    std::vector<float> x;
    for (int i = -200000; i <= 200000; ++i) x.push_back(i * 1e-4f);  // [-20, 20]
    for (float v : {0.0f, -0.0f, 1e-30f, -1e-30f, 1e-7f, 8.9f, 9.0f, 9.1f, 5.9f, 6.0f, 6.1f, 50.0f, -50.0f, 1e30f, -1e30f})
        x.push_back(v);
    if (x.size() % 8 == 0) x.push_back(0.5f);

    // tanh: 1 - 2 / (e^2|x| + 1) loses relative accuracy near 0 but stays within 2e-7 absolute (measured: 1.8e-7)
    Compare("tanh", bsr::TanhF32, bsr::TanhF32Scalar, x, 2e-7, 0.0);
    // GELU = 0.5 x (1 + erf(x / sqrt 2)): the erf error (A&S 7.1.26: 1.5e-7, a bit more in float) scales with |x|
    // (measured: 4.8e-7 at x = 2.05)
    std::vector<float> xg(x.begin(), x.end());
    for (float& v : xg) if (std::fabs(v) > 1e6f) v = std::copysign(1e6f, v);
    Compare("gelu_erf", bsr::GeluErfF32, bsr::GeluErfF32Scalar, xg, 1e-7, 2.5e-7);

    // in place (y == x), as the custom ops run
    std::vector<float> y = x, ref(x.size());
    bsr::TanhF32(static_cast<int>(y.size()), y.data(), y.data());
    bsr::TanhF32(static_cast<int>(x.size()), ref.data(), x.data());
    for (size_t i = 0; i < y.size(); ++i) {
        if (y[i] != ref[i]) { ++failures; break; }
    }

    // NaN propagates like libm (a full vector of 8, so the AVX2 path runs when available)
    std::vector<float> nan_in(8, NAN), nan_out(8);
    bsr::TanhF32(8, nan_out.data(), nan_in.data());
    for (float v : nan_out) if (!std::isnan(v)) ++failures;
    bsr::GeluErfF32(8, nan_out.data(), nan_in.data());
    for (float v : nan_out) if (!std::isnan(v)) ++failures;

    // scalar fallback is exactly libm
    for (float v : {-3.0f, -0.5f, 0.0f, 0.25f, 2.0f}) {
        float t, g;
        bsr::TanhF32Scalar(1, &t, &v);
        bsr::GeluErfF32Scalar(1, &g, &v);
        if (t != tanhf(v) || g != 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f))) ++failures;
    }

    if (failures) {
        std::fprintf(stderr, "test_activations: %d failures\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("test_activations: ok\n");
    return EXIT_SUCCESS;
}
