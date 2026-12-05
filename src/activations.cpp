#include "activations.h"

#include <cmath>
#include <cstdint>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define BSR_X86_DISPATCH 1
#include <immintrin.h>
#define BSR_AVX2_FMA __attribute__((target("avx2,fma")))
#endif

namespace bsr {

namespace {
constexpr float kSqrt1_2 = 0.70710678118654752440f;
}

void TanhF32Scalar(int n, float* y, const float* x) {
    for (int i = 0; i < n; ++i) y[i] = tanhf(x[i]);
}

void GeluErfF32Scalar(int n, float* y, const float* x) {
    // same expression as ggml_vec_gelu_erf_f32
    for (int i = 0; i < n; ++i) {
        const float xi = x[i];
        y[i] = 0.5f * xi * (1.0f + erff(xi * kSqrt1_2));
    }
}

#ifdef BSR_X86_DISPATCH
namespace {

// exp(x), copy of ggml_v_expf (ggml-cpu/vec.h): max error 1.45 ulp + 0.5
BSR_AVX2_FMA inline __m256 v_expf(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f),
                                      _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                        _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) return _mm256_fmadd_ps(j, k, k);
    const __m256i g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
                                       _mm256_set1_epi32(static_cast<int>(0x82000000u)));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(_mm256_castsi256_ps(d),
                         _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                                      _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}

// tanh(x) = sign(x) * (1 - 2 / (exp(2|x|) + 1)), |x| clamped to 9 (tanh(9) = 1 - 3e-8).
// min_ps returns its second operand when either is NaN: |x| goes second so that NaN propagates, as with tanhf.
BSR_AVX2_FMA inline __m256 v_tanh(__m256 x) {
    const __m256 sgn = _mm256_set1_ps(-0.f);
    const __m256 s = _mm256_and_ps(x, sgn);
    const __m256 a = _mm256_min_ps(_mm256_set1_ps(9.f), _mm256_andnot_ps(sgn, x));
    const __m256 e = v_expf(_mm256_add_ps(a, a));
    const __m256 t = _mm256_sub_ps(_mm256_set1_ps(1.f),
                                   _mm256_div_ps(_mm256_set1_ps(2.f), _mm256_add_ps(e, _mm256_set1_ps(1.f))));
    return _mm256_or_ps(t, s);
}

// erf(x): Abramowitz & Stegun 7.1.26 (absolute error <= 1.5e-7), |x| clamped to 6
BSR_AVX2_FMA inline __m256 v_erf(__m256 x) {
    const __m256 sgn = _mm256_set1_ps(-0.f);
    const __m256 s = _mm256_and_ps(x, sgn);
    const __m256 a = _mm256_min_ps(_mm256_set1_ps(6.f), _mm256_andnot_ps(sgn, x));  // NaN propagates, as in v_tanh
    const __m256 one = _mm256_set1_ps(1.f);
    const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), a, one));
    __m256 p = _mm256_set1_ps(1.061405429f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453152027f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
    p = _mm256_mul_ps(p, t);
    const __m256 ex = v_expf(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(a, a)));
    const __m256 y = _mm256_fnmadd_ps(p, ex, one);
    return _mm256_or_ps(y, s);
}

BSR_AVX2_FMA inline __m256 v_gelu_erf(__m256 x) {
    const __m256 e = v_erf(_mm256_mul_ps(x, _mm256_set1_ps(kSqrt1_2)));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), _mm256_add_ps(_mm256_set1_ps(1.f), e));
}

BSR_AVX2_FMA void TanhF32Avx2(int n, float* y, const float* x) {
    int i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, v_tanh(_mm256_loadu_ps(x + i)));
    TanhF32Scalar(n - i, y + i, x + i);
}

BSR_AVX2_FMA void GeluErfF32Avx2(int n, float* y, const float* x) {
    int i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, v_gelu_erf(_mm256_loadu_ps(x + i)));
    GeluErfF32Scalar(n - i, y + i, x + i);
}

bool CpuHasAvx2Fma() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

}  // namespace
#endif  // BSR_X86_DISPATCH

bool HasVectorActivations() {
#ifdef BSR_X86_DISPATCH
    return CpuHasAvx2Fma();
#else
    return false;
#endif
}

void TanhF32(int n, float* y, const float* x) {
#ifdef BSR_X86_DISPATCH
    if (CpuHasAvx2Fma()) return TanhF32Avx2(n, y, x);
#endif
    TanhF32Scalar(n, y, x);
}

void GeluErfF32(int n, float* y, const float* x) {
#ifdef BSR_X86_DISPATCH
    if (CpuHasAvx2Fma()) return GeluErfF32Avx2(n, y, x);
#endif
    GeluErfF32Scalar(n, y, x);
}

namespace {

using RowKernel = void (*)(int, float*, const float*);

// ggml_custom1_op_t: rows split evenly across the nth threads, like ggml's unary ops
template <RowKernel K>
void RowsOp(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* /*userdata*/) {
    const int64_t nc = a->ne[0];
    const int64_t nr = ggml_nrows(a);
    const int64_t dr = (nr + nth - 1) / nth;
    const int64_t r0 = dr * ith;
    const int64_t r1 = r0 + dr < nr ? r0 + dr : nr;
    for (int64_t r = r0; r < r1; ++r) {
        const int64_t i3 = r / (a->ne[2] * a->ne[1]);
        const int64_t i2 = (r - i3 * a->ne[2] * a->ne[1]) / a->ne[1];
        const int64_t i1 = r - i3 * a->ne[2] * a->ne[1] - i2 * a->ne[1];
        const char* src = static_cast<const char*>(a->data) + i3 * a->nb[3] + i2 * a->nb[2] + i1 * a->nb[1];
        char* out = static_cast<char*>(dst->data) + i3 * dst->nb[3] + i2 * dst->nb[2] + i1 * dst->nb[1];
        K(static_cast<int>(nc), reinterpret_cast<float*>(out), reinterpret_cast<const float*>(src));
    }
}

bool Eligible(const ggml_tensor* a) {
    return a->type == GGML_TYPE_F32 && a->nb[0] == sizeof(float);
}

}  // namespace

ggml_tensor* TanhInplace(ggml_context* ctx, ggml_tensor* a) {
    if (!Eligible(a)) return nullptr;
    return ggml_map_custom1_inplace(ctx, a, RowsOp<TanhF32>, GGML_N_TASKS_MAX, nullptr);
}

ggml_tensor* GeluErfInplace(ggml_context* ctx, ggml_tensor* a) {
    if (!Eligible(a)) return nullptr;
    return ggml_map_custom1_inplace(ctx, a, RowsOp<GeluErfF32>, GGML_N_TASKS_MAX, nullptr);
}

}  // namespace bsr
