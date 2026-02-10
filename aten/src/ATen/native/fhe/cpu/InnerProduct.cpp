#include <ATen/Dispatch_v2.h>
#include <ATen/TensorOperators.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/TensorBody.h>
#include <ATen/core/interned_strings.h>
#include <ATen/ops/copy.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/stack.h>
#include <ATen/ops/zeros.h>
#include <omp.h>
#include "ATen/native/fhe/cpu/Utils.h"

#pragma clang diagnostic ignored "-Wmissing-prototypes"

namespace at::native {

static void innerproduct_template(
    Tensor& out,
    const Tensor& in,
    const Tensor& bx,
    const Tensor& ax,
    int64_t curr_limbs,
    int64_t alpha,
    int64_t special_mod_start,
    int64_t L,
    int64_t N,
    const Tensor& primes,
    const Tensor& barret_ratio,
    const Tensor& barret_k,
    const Tensor& workspace) {
  (void)workspace;
  const int64_t beta = (curr_limbs + alpha - 1) / alpha;
  const int64_t sizeQP = primes.numel();
  const int64_t sizeP = sizeQP - L;
  const int64_t length = curr_limbs + sizeP;
  const int64_t mult_length = L + sizeP;
  const int64_t gap = special_mod_start - curr_limbs;

  const auto* in_ptr = in.data_ptr<uint64_t>();
  const auto* ax_ptr = ax.data_ptr<uint64_t>();
  const auto* bx_ptr = bx.data_ptr<uint64_t>();
  auto* out_bx_ptr = out[0].data_ptr<uint64_t>();
  auto* out_ax_ptr = out[1].data_ptr<uint64_t>();
  const auto* primes_ptr = primes.data_ptr<uint64_t>();
  const auto* barret_ratio_ptr = barret_ratio.data_ptr<uint64_t>();
  const auto* barret_k_ptr = barret_k.data_ptr<uint64_t>();

  const auto batch = out.sizes()[1];
  const int64_t batch_stride = beta * length * N;
  const int64_t out_stride = length * N;

  const int max_threads = omp_get_max_threads();
#pragma omp parallel for collapse(3) schedule(static) num_threads(max_threads)
  for (int64_t batch_id = 0; batch_id < batch; ++batch_id) {
    for (int64_t idx = 0; idx < length; ++idx) {
      for (int64_t n = 0; n < N; ++n) {
        const int64_t prime_idx = (idx < curr_limbs) ? 0 : gap;
        const int64_t reduce_prime_idx = idx + prime_idx;

        __uint128_t accum_ax{0};
        __uint128_t accum_bx{0};
        for (int64_t beta_idx = 0; beta_idx < beta; ++beta_idx) {
          const int64_t in_off =
              batch_id * batch_stride + (beta_idx * length + idx) * N + n;
          const int64_t swk_off =
              (beta_idx * mult_length + reduce_prime_idx) * N + n;

          const uint64_t op1 = in_ptr[in_off];
          const uint64_t op2_ax = ax_ptr[swk_off];
          const uint64_t op2_bx = bx_ptr[swk_off];
          accum_ax += static_cast<__uint128_t>(op1) * op2_ax;
          accum_bx += static_cast<__uint128_t>(op1) * op2_bx;
        }

        const auto prime = primes_ptr[reduce_prime_idx];
        const auto ratio = barret_ratio_ptr[reduce_prime_idx];
        const auto k = barret_k_ptr[reduce_prime_idx];

        out_ax_ptr[batch_id * out_stride + idx * N + n] = fhe::barret_reduction_128_64(
            accum_ax, prime, ratio, static_cast<unsigned>(k));
        out_bx_ptr[batch_id * out_stride + idx * N + n] = fhe::barret_reduction_128_64(
            accum_bx, prime, ratio, static_cast<unsigned>(k));
      }
    }
  }
}

Tensor innerproduct_cpu(
    const Tensor& in,
    const Tensor& bx,
    const Tensor& ax,
    int64_t curr_limbs,
    int64_t alpha,
    int64_t special_mod_start,
    int64_t L,
    int64_t N,
    const Tensor& primes,
    const Tensor& barret_ratio,
    const Tensor& barret_k,
    const Tensor& workspace) {
  TORCH_INTERNAL_ASSERT(in.dim() == 4);
  const auto num_cv = in.sizes()[0];
  TORCH_INTERNAL_ASSERT(num_cv == 1, "innerproduct_cpu expects num_cv == 1");
  const auto batch = in.sizes()[1];

  const int64_t sizeQP = primes.numel();
  const int64_t sizeP = sizeQP - L;
  auto out = at::empty({2, batch, curr_limbs + sizeP, N}, in.options());

  innerproduct_template(
      out,
      in,
      bx,
      ax,
      curr_limbs,
      alpha,
      special_mod_start,
      L,
      N,
      primes,
      barret_ratio,
      barret_k,
      workspace);

  return out;
}

static void innerproduct_broadcast_cipher_template(
    Tensor& out,
    const Tensor& in,
    const TensorList& swks,
    int64_t curr_limbs,
    int64_t alpha,
    int64_t L,
    int64_t N,
    const Tensor& special_mod_start,
    const Tensor& primes,
    const Tensor& barret_ratio,
    const Tensor& barret_k,
    const Tensor& workspace) {
  (void)workspace;
  (void)special_mod_start;
  const int64_t beta = (curr_limbs + alpha - 1) / alpha;
  const int64_t sizeQP = primes.numel();
  const int64_t sizeP = sizeQP - L;
  const int64_t length = curr_limbs + sizeP;
  const int64_t mult_length = L + sizeP;
  const int64_t gap = L - curr_limbs;

  const auto* in_ptr = in.data_ptr<uint64_t>();
  auto* out_ptr = out.data_ptr<uint64_t>();
  const auto* primes_ptr = primes.data_ptr<uint64_t>();
  const auto* barret_ratio_ptr = barret_ratio.data_ptr<uint64_t>();
  const auto* barret_k_ptr = barret_k.data_ptr<uint64_t>();

  TORCH_INTERNAL_ASSERT(swks.size() > 0, "swks must not be empty");
  const int64_t swk_off =
      swks[0].sizes()[1] * swks[0].sizes()[2] * swks[0].sizes()[3];

  const int max_threads = omp_get_max_threads();
#pragma omp parallel for collapse(3) schedule(static) num_threads(max_threads)
  for (int64_t swk_idx = 0; swk_idx < static_cast<int64_t>(swks.size()); ++swk_idx) {
    for (int64_t idx = 0; idx < length; ++idx) {
      for (int64_t n = 0; n < N; ++n) {
        const int64_t prime_idx = (idx < curr_limbs) ? 0 : gap;
        const int64_t reduce_prime_idx = idx + prime_idx;

        __uint128_t accum_ax{0};
        __uint128_t accum_bx{0};

        const auto* swk_ptr = swks[swk_idx].data_ptr<uint64_t>();
        for (int64_t beta_idx = 0; beta_idx < beta; ++beta_idx) {
          const int64_t in_off = (beta_idx * length + idx) * N + n;
          const int64_t swk_off_base = (beta_idx * mult_length + reduce_prime_idx) * N + n;

          const uint64_t op1 = in_ptr[in_off];
          const uint64_t op2_bx = swk_ptr[swk_off_base];
          const uint64_t op2_ax = swk_ptr[swk_off_base + swk_off];

          accum_ax += static_cast<__uint128_t>(op1) * op2_ax;
          accum_bx += static_cast<__uint128_t>(op1) * op2_bx;
        }

        const auto prime = primes_ptr[reduce_prime_idx];
        const auto ratio = barret_ratio_ptr[reduce_prime_idx];
        const auto k = barret_k_ptr[reduce_prime_idx];

        const uint64_t res_ax = fhe::barret_reduction_128_64(
            accum_ax, prime, ratio, static_cast<unsigned>(k));
        const uint64_t res_bx = fhe::barret_reduction_128_64(
            accum_bx, prime, ratio, static_cast<unsigned>(k));

        const int64_t out_base = swk_idx * 2 * length * N;
        out_ptr[out_base + 0 * length * N + idx * N + n] = res_bx;
        out_ptr[out_base + 1 * length * N + idx * N + n] = res_ax;
      }
    }
  }
}

Tensor innerproduct_broadcast_cipher_cpu(
    const Tensor& in,
    TensorList swks,
    int64_t curr_limbs,
    int64_t alpha,
    int64_t L,
    int64_t N,
    const Tensor& special_mod_start,
    const Tensor& primes,
    const Tensor& barret_ratio,
    const Tensor& barret_k,
    const Tensor& workspace) {
  TORCH_INTERNAL_ASSERT(in.dim() == 4);
  TORCH_INTERNAL_ASSERT(in.sizes()[0] == 1, "innerproduct_broadcast_cipher expects num_cv == 1");
  TORCH_INTERNAL_ASSERT(in.sizes()[1] == 1, "innerproduct_broadcast_cipher expects batch == 1");

  const int64_t sizeQP = primes.numel();
  const int64_t sizeP = sizeQP - L;
  auto out = at::empty({static_cast<int64_t>(swks.size()), 2, curr_limbs + sizeP, N}, in.options());

  innerproduct_broadcast_cipher_template(
      out,
      in,
      swks,
      curr_limbs,
      alpha,
      L,
      N,
      special_mod_start,
      primes,
      barret_ratio,
      barret_k,
      workspace);

  return out;
}

} // namespace at::native
