#include <ATen/TensorOperators.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/TensorBody.h>
#include <ATen/core/interned_strings.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/copy.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAGuard.h>

#include "ATen/native/fhe/cuda/CommonOperation.h"
#include "ATen/native/fhe/cuda/Utils.cuh"

#pragma clang diagnostic ignored "-Wmissing-prototypes"

namespace fhe {

__inline__ __device__ uint64_t mul_mod_barrett_u64(
    uint64_t a,
    uint64_t b,
    uint64_t prime,
    uint64_t ratio,
    uint64_t k) {
  uint128_t p = mult_64_64_128(a, b);
  return barret_reduction_128_64(p, prime, ratio, k);
}

// 对应：
// for j in [0, composite_degree)
//   for k in [0, composite_degree)
//     for n in [0, N)
//       ctxtDCRT_modq[(k*L0+j)*N+n] = op[j*N+n] * qhat_inv_modqj[k] mod
//       moduliQ[j]
__global__ void fill_ctxtDCRT_modq_kernel(
    const uint64_t* __restrict__ op,
    uint64_t* __restrict__ ctxtDCRT_modq,
    const uint64_t* __restrict__ qhat_inv_modqj,
    const uint64_t* __restrict__ moduliQ,
    const uint64_t* __restrict__ barret_ratio,
    const uint64_t* __restrict__ barret_k,
    int64_t N,
    int64_t L0,
    int64_t composite_degree) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = composite_degree * composite_degree * N;
  if (idx >= total)
    return;

  int64_t n = idx % N;
  int64_t t = idx / N;
  int64_t k = t % composite_degree;
  int64_t j = t / composite_degree;

  uint64_t in_val = op[j * N + n];
  uint64_t mul_c = qhat_inv_modqj[k];
  uint64_t out_val = mul_mod_barrett_u64(
      in_val, mul_c, moduliQ[j], barret_ratio[j], barret_k[j]);

  ctxtDCRT_modq[((k * L0 + j) * N) + n] = out_val;
}

// 对应：
// for o in [0, L0) for n in [0, N)
//   temp[o*N+n] = temp[o*N+n] * qjProduct mod moduliQ[o]
__global__ void mul_temp0_by_scalar_kernel(
    uint64_t* __restrict__ temp0,
    uint64_t scalar,
    const uint64_t* __restrict__ moduliQ,
    const uint64_t* __restrict__ barret_ratio,
    const uint64_t* __restrict__ barret_k,
    int64_t N,
    int64_t L0) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = L0 * N;
  if (idx >= total)
    return;

  int64_t n = idx % N;
  int64_t o = idx / N;

  uint64_t v = temp0[o * N + n];
  temp0[o * N + n] =
      mul_mod_barrett_u64(v, scalar, moduliQ[o], barret_ratio[o], barret_k[o]);
}

// 对应 d-loop 内：
// 统一计算 temp[d][j] (j=0..L0-1)
//   if (j < composite_degree && j != d):
//      temp[d][j] = temp0[j] * qj[j] mod moduliQ[j]
//   else:
//      temp[d][j] = scratch[j] * qjProductD[d*L0+j] mod moduliQ[j]
__global__ void compute_temp_d_kernel(
    const uint64_t* temp0,
    const uint64_t* __restrict__ scratch,
    uint64_t* temp,
    const uint64_t* __restrict__ qj,
    const uint64_t* __restrict__ qjProductD,
    const uint64_t* __restrict__ moduliQ,
    const uint64_t* __restrict__ barret_ratio,
    const uint64_t* __restrict__ barret_k,
    int64_t N,
    int64_t L0,
    int64_t composite_degree,
    int64_t d) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = L0 * N;
  if (idx >= total)
    return;

  int64_t n = idx % N;
  int64_t j = idx / N;

  uint64_t in_val, mul_c;

  if (j < composite_degree && j != d) {
    in_val = temp0[j * N + n];
    mul_c = qj[j];
  } else {
    in_val = scratch[j * N + n];
    mul_c = qjProductD[d * L0 + j];
  }

  uint64_t out_val = mul_mod_barrett_u64(
      in_val, mul_c, moduliQ[j], barret_ratio[j], barret_k[j]);
  temp[((d * L0 + j) * N) + n] = out_val;
}

// 对应 d-loop 内的 “temp[0] += temp[d]”
// for l in [0,L0) for n in [0,N)
//   out[l*N+n] = (temp[d][l*N+n] + temp0[l*N+n]) mod moduliQ[l]
__global__ void add_tempd_temp0_to_out_kernel(
    const uint64_t* temp,
    const uint64_t* temp0,
    uint64_t* __restrict__ out,
    const uint64_t* __restrict__ moduliQ,
    int64_t N,
    int64_t L0,
    int64_t d) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = L0 * N;
  if (idx >= total)
    return;

  int64_t n = idx % N;
  int64_t l = idx / N;

  uint64_t mod = moduliQ[l];
  uint64_t a = temp[((d * L0 + l) * N) + n];
  uint64_t b = temp0[l * N + n];

  out[l * N + n] = add_mod(a, b, mod);
}

__global__ void switch_modulus_legacy_kernel(
    uint64_t* __restrict__ out,
    const uint64_t* __restrict__ in,
    const uint64_t* __restrict__ primes,
    int64_t old_prime_index,
    int64_t N,
    int64_t batch) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t total = batch * N;
  if (idx >= total) {
    return;
  }

  int64_t n = idx % N;
  int64_t new_modulus_idx = idx / N;

  uint64_t old_modulus = primes[old_prime_index];
  uint64_t old_modulus_by_two = old_modulus >> 1;
  uint64_t new_modulus = primes[new_modulus_idx];

  uint64_t modulus_diff = (old_modulus > new_modulus)
      ? (new_modulus - (old_modulus % new_modulus))
      : (new_modulus - old_modulus);

  uint64_t res = in[n] + (in[n] > old_modulus_by_two ? modulus_diff : 0);
  if (new_modulus <= old_modulus) {
    res %= new_modulus;
  }

  out[idx] = res;
}

} // namespace fhe

namespace at::native {

static void switch_modulus(
    uint64_t* out_ptr,
    uint64_t* in_ptr,
    int64_t old_prime_index,
    int64_t batch,
    int64_t N,
    const Tensor& primes,
    const Tensor& barret_ratio,
    const Tensor& barret_k) {
  (void)barret_ratio;
  (void)barret_k;

  auto* primes_ptr =
      reinterpret_cast<const uint64_t*>(primes.data_ptr<uint64_t>());

  constexpr int threads = 256;
  int64_t total = batch * N;
  int blocks = (total + threads - 1) / threads;
  auto stream = at::cuda::getCurrentCUDAStream();
  fhe::switch_modulus_legacy_kernel<<<blocks, threads, 0, stream>>>(
      out_ptr, in_ptr, primes_ptr, old_prime_index, N, batch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void extend_ciphertext_cuda_template(
    Tensor& res,
    const Tensor& in,
    Tensor& temp,
    Tensor& ctxtDCRT_modq,
    int64_t N,
    int64_t L0,
    int64_t level,
    int64_t composite_degree,
    uint64_t qjProduct,
    const uint64_t* qj,
    const uint64_t* qhat_inv_modqj,
    const uint64_t* qjProductD,
    const uint64_t* qjProduct_mod,
    const uint64_t* qjProduct_psinv,
    const Tensor& moduliQ,
    const Tensor& inverse_power_of_roots_div_two,
    const Tensor& inverse_scaled_power_of_roots_div_two,
    const Tensor& param_power_of_roots_shoup,
    const Tensor& param_power_of_roots,
    const Tensor& barret_ratio,
    const Tensor& barret_k) {
  auto* op_ptr = reinterpret_cast<uint64_t*>(in.data_ptr<uint64_t>());
  auto* res_ptr = reinterpret_cast<uint64_t*>(res.data_ptr<uint64_t>());
  auto* ctxt_ptr =
      reinterpret_cast<uint64_t*>(ctxtDCRT_modq.data_ptr<uint64_t>());
  auto* temp_ptr = reinterpret_cast<uint64_t*>(temp.data_ptr<uint64_t>());

  auto* moduliQ_ptr =
      reinterpret_cast<const uint64_t*>(moduliQ.data_ptr<uint64_t>());
  auto* barret_ratio_ptr =
      reinterpret_cast<const uint64_t*>(barret_ratio.data_ptr<uint64_t>());
  auto* barret_k_ptr =
      reinterpret_cast<const uint64_t*>(barret_k.data_ptr<uint64_t>());
  auto* inverse_power_of_roots_div_two_ptr = reinterpret_cast<const uint64_t*>(
      inverse_power_of_roots_div_two.data_ptr<uint64_t>());
  auto* inverse_scaled_power_of_roots_div_two_ptr =
      reinterpret_cast<const uint64_t*>(
          inverse_scaled_power_of_roots_div_two.data_ptr<uint64_t>());
  auto* param_power_of_roots_shoup_ptr = reinterpret_cast<const uint64_t*>(
      param_power_of_roots_shoup.data_ptr<uint64_t>());
  auto* param_power_of_roots_ptr =
      reinterpret_cast<const uint64_t*>(param_power_of_roots.data_ptr<uint64_t>());

  // iNTT on op
  iNTT_impl(
      op_ptr,
      op_ptr,
      composite_degree,
      N,
      composite_degree,
      composite_degree,
      1, // num_cv
      1, // num_cipher
      moduliQ_ptr,
      inverse_power_of_roots_div_two_ptr,
      inverse_scaled_power_of_roots_div_two_ptr);

  // build ctxtDCRT_modq
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  constexpr int threads = 256;

  // fill ctxtDCRT_modq
  {
    int64_t total = composite_degree * composite_degree * N;
    int blocks = (total + threads - 1) / threads;
    fhe::fill_ctxtDCRT_modq_kernel<<<blocks, threads, 0, stream>>>(
        op_ptr,
        ctxt_ptr,
        qhat_inv_modqj,
        moduliQ_ptr,
        barret_ratio_ptr,
        barret_k_ptr,
        N,
        L0,
        composite_degree);
  }

  // temp0 = switch_modulus(ctxt[0])
  switch_modulus(temp_ptr, ctxt_ptr, 0, L0, N, moduliQ, barret_ratio, barret_k);

  // temp0 *= qjProduct
  const_mult_batch(
      temp_ptr,
      temp_ptr,
      qjProduct_mod,
      qjProduct_psinv,
      L0,
      N,
      L0,
      L0,
      1, // num_cv
      1, // num_cipher
      moduliQ_ptr);

  uint32_t init_element_index = (uint32_t)composite_degree;
  uint64_t* scratch_ptr = temp_ptr + (int64_t)init_element_index * L0 * N;

  for (int64_t d = 1; d < composite_degree; d++) {
    switch_modulus(
        scratch_ptr,
        ctxt_ptr + (d * L0 + d) * N,
        d,
        L0,
        N,
        moduliQ,
        barret_ratio,
        barret_k);

    // compute temp[d][0..L0)
    {
      int64_t total = L0 * N;
      int blocks = (total + threads - 1) / threads;
      fhe::compute_temp_d_kernel<<<blocks, threads, 0, stream>>>(
          temp_ptr,
          scratch_ptr,
          temp_ptr,
          qj,
          qjProductD,
          moduliQ_ptr,
          barret_ratio_ptr,
          barret_k_ptr,
          N,
          L0,
          composite_degree,
          d);
    }
    {
      int64_t total = L0 * N;
      int blocks = (total + threads - 1) / threads;
      fhe::add_tempd_temp0_to_out_kernel<<<blocks, threads, 0, stream>>>(
          temp_ptr, temp_ptr, res_ptr, moduliQ_ptr, N, L0, d);
    }
  }

  NTT_impl(
      res_ptr,
      L0,
      N,
      L0,
      1, // num_cv
      1, // num_cipher
      moduliQ_ptr,
      param_power_of_roots_shoup_ptr,
      param_power_of_roots_ptr);
}

Tensor extend_ciphertext_cuda(
    const Tensor& res,
    const Tensor& in,
    int64_t N,
    int64_t L0,
    int64_t level,
    int64_t composite_degree,
    int64_t qjProduct,
    const Tensor& qj,
    const Tensor& qhat_inv_modqj,
    const Tensor& qjProductD,
    const Tensor& qjProduct_mod,
    const Tensor& qjProduct_psinv,
    const Tensor& qj_psinv,
    const Tensor& qhat_inv_modqj_mod,
    const Tensor& qhat_inv_modqj_psinv,
    const Tensor& qjProductD_psinv,
    const Tensor& moduliQ,
    const Tensor& inverse_power_of_roots_div_two,
    const Tensor& inverse_scaled_power_of_roots_div_two,
    const Tensor& param_power_of_roots_shoup,
    const Tensor& param_power_of_roots,
    const Tensor& barret_ratio,
    const Tensor& barret_k) {
  TORCH_INTERNAL_ASSERT(in.dim() == 4);
  TORCH_INTERNAL_ASSERT(in.sizes()[3] == N);
  TORCH_INTERNAL_ASSERT(in.sizes()[2] >= composite_degree);

  const auto num_cv = in.sizes()[0];
  const auto num_cipher = in.sizes()[1];
  Tensor out = at::empty({num_cv, num_cipher, L0, N}, in.options());

  auto* qj_ptr = reinterpret_cast<const uint64_t*>(qj.data_ptr<uint64_t>());
  auto* qhat_inv_ptr =
      reinterpret_cast<const uint64_t*>(qhat_inv_modqj.data_ptr<uint64_t>());
  auto* qjProdD_ptr =
      reinterpret_cast<const uint64_t*>(qjProductD.data_ptr<uint64_t>());
  auto* qjProd_mod_ptr =
      reinterpret_cast<const uint64_t*>(qjProduct_mod.data_ptr<uint64_t>());
  auto* qjProd_psinv_ptr =
      reinterpret_cast<const uint64_t*>(qjProduct_psinv.data_ptr<uint64_t>());

  for (int64_t cv_id = 0; cv_id < num_cv; ++cv_id) {
    for (int64_t cipher_id = 0; cipher_id < num_cipher; ++cipher_id) {
      Tensor in_slice = in.select(0, cv_id)
                            .select(0, cipher_id)
                            .narrow(0, 0, composite_degree)
                            .contiguous()
                            .reshape({composite_degree * N});
      Tensor out_slice =
          out.select(0, cv_id).select(0, cipher_id).reshape({L0 * N});
      Tensor temp = at::zeros(
          {(composite_degree + 1) * L0 * N}, in.options().dtype(kUInt64));
      Tensor ctxtDCRT_modq =
          at::zeros({composite_degree * L0 * N}, in.options().dtype(kUInt64));

      extend_ciphertext_cuda_template(
          out_slice,
          in_slice,
          temp,
          ctxtDCRT_modq,
          N,
          L0,
          level,
          composite_degree,
          static_cast<uint64_t>(qjProduct),
          qj_ptr,
          qhat_inv_ptr,
          qjProdD_ptr,
          qjProd_mod_ptr,
          qjProd_psinv_ptr,
          moduliQ,
          inverse_power_of_roots_div_two,
          inverse_scaled_power_of_roots_div_two,
          param_power_of_roots_shoup,
          param_power_of_roots,
          barret_ratio,
          barret_k);
    }
  }

  return out;
}

} // namespace at::native
