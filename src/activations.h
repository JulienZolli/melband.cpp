#pragma once
// tanh and erf-based GELU for the CPU backend.
//
// The pinned ggml computes both with scalar tanhf/erff, about 15% of the CPU time of a Mel-Band RoFormer pass.
// These kernels process 8 floats at a time with AVX2+FMA when the running CPU supports it (checked once at runtime,
// so a generic x86-64 build still benefits) and fall back to the same scalar libm calls everywhere else, including
// non-x86 targets. They run as in-place ggml custom ops, so ggml itself stays unmodified.

#include <ggml.h>

namespace bsr {

// In-place tanh / GELU (erf form) of an F32 tensor with contiguous rows, as a CPU custom op.
// Returns nullptr when the tensor is not eligible; the caller then uses the regular ggml op.
ggml_tensor* TanhInplace(ggml_context* ctx, ggml_tensor* a);
ggml_tensor* GeluErfInplace(ggml_context* ctx, ggml_tensor* a);

// Kernels, exposed for tests. y may alias x.
void TanhF32(int n, float* y, const float* x);         // best available
void GeluErfF32(int n, float* y, const float* x);      // best available
void TanhF32Scalar(int n, float* y, const float* x);
void GeluErfF32Scalar(int n, float* y, const float* x);
bool HasVectorActivations();  // true when TanhF32/GeluErfF32 use the AVX2+FMA path

}  // namespace bsr
