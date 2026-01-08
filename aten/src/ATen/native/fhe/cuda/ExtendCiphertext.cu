#include <ATen/TensorOperators.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/TensorBody.h>
#include <ATen/core/interned_strings.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/ops/copy.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>

#include "ATen/native/fhe/cuda/CommonOperation.h"
#include "ATen/native/fhe/cuda/Utils.cuh"

#pragma clang diagnostic ignored "-Wmissing-prototypes"

namespace fhe {

__device__ __forceinline__ uint64_t mul_mod_barrett_u64(
    uint64_t a,
    uint64_t b,
    uint64_t prime,
    uint64_t barrett_ratio,
    uint64_t barrett_k) {
  uint128_t p = mult_64_64_128(a, b);
  return barret_reduction_128_64(p, prime, barrett_ratio, barrett_k);
}

__device__ __forceinline__ uint64_t add_mod_u64(uint64_t a, uint64_t b, uint64_t prime) {
  __uint128_t s = static_cast<__uint128_t>(a) + static_cast<__uint128_t>(b);
  s %= static_cast<__uint128_t>(prime);
  return static_cast<uint64_t>(s);
}

__global__ void build_ctxtDCRT_modq_kernel(
    uint64_t* __restrict__ ctxtDCRT_modq,
    const uint64_t* __restrict__ op,
    int64_t N,
    int64_t L0,
    int64_t comp,
    const uint64_t* __restrict__ primes,
    const uint64_t* __restrict__ barrett_ratios,
    const uint64_t* __restrict__ barrett_ks,
    const uint64_t* __restrict__ qhat_inv_modqj) {

  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = blockIdx.y;
  const int k = blockIdx.z;
  if (n >= N || j >= comp || k >= comp) return;

  const uint64_t prime = primes[j];
  const uint64_t ratio = barrett_ratios[j];
  const uint64_t bk    = barrett_ks[j];

  uint64_t a = op[j * N + n];
  uint64_t b = qhat_inv_modqj[k];

  if (a >= prime) a %= prime;
  if (b >= prime) b %= prime;

  ctxtDCRT_modq[(k * L0 + j) * N + n] = mul_mod_barrett_u64(a, b, prime, ratio, bk);
}

__global__ void mul_qjProduct_kernel(
    uint64_t* __restrict__ temp,
    int64_t N,
    int64_t L0,
    uint64_t qjProduct,
    const uint64_t* __restrict__ primes,
    const uint64_t* __restrict__ barrett_ratios,
    const uint64_t* __restrict__ barrett_ks) {

  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int o = blockIdx.y;
  if (n >= N || o >= L0) return;

  const uint64_t prime = primes[o];
  const uint64_t ratio = barrett_ratios[o];
  const uint64_t bk    = barrett_ks[o];

  uint64_t x = temp[(0 * L0 + o) * N + n];
  uint64_t y = qjProduct;

  if (x >= prime) x %= prime;
  if (y >= prime) y %= prime;

  temp[(0 * L0 + o) * N + n] = mul_mod_barrett_u64(x, y, prime, ratio, bk);
}

__global__ void fused_accumulate_d_kernel(
    uint64_t* __restrict__ temp,
    const uint64_t* __restrict__ src_init,
    int64_t N,
    int64_t L0,
    int64_t comp,
    int64_t d,
    const uint64_t* __restrict__ qj,
    const uint64_t* __restrict__ qjProductD,
    const uint64_t* __restrict__ primes,
    const uint64_t* __restrict__ barrett_ratios,
    const uint64_t* __restrict__ barrett_ks) {

  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int l = blockIdx.y;
  if (n >= N || l >= L0) return;

  const uint64_t prime = primes[l];
  const uint64_t ratio = barrett_ratios[l];
  const uint64_t bk    = barrett_ks[l];

  // temp0 pointer
  uint64_t* t0p = temp + (0 * L0 + l) * N + n;
  uint64_t t0 = *t0p;
  if (t0 >= prime) t0 %= prime;

  uint64_t x = 0;
  uint64_t y = 0;

  if (l < comp) {
    if (l == d) {
      x = src_init[l * N + n];
      y = qjProductD[d * L0 + l];
    } else {
      x = t0;
      y = qj[l];
    }
  } else {
    x = src_init[l * N + n];
    y = qjProductD[d * L0 + l];
  }

  if (x >= prime) x %= prime;
  if (y >= prime) y %= prime;

  uint64_t contrib = mul_mod_barrett_u64(x, y, prime, ratio, bk);
  *t0p = add_mod_u64(t0, contrib, prime);
}

} // namespace fhe

namespace at::native {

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
    const Tensor& moduliQ,
    const Tensor& inverse_power_of_roots_div_two,
    const Tensor& inverse_scaled_power_of_roots_div_two,
    const Tensor& param_power_of_roots_shoup,
    const Tensor& param_power_of_roots,
    const Tensor& barrett_ratio,
    const Tensor& barrett_k) {

  auto op = in.clone();

  auto* op_ptr = reinterpret_cast<uint64_t*>(op.data_ptr<uint64_t>());
  auto* res_ptr = reinterpret_cast<uint64_t*>(res.data_ptr<uint64_t>());
  auto* ctxt_ptr = reinterpret_cast<uint64_t*>(ctxtDCRT_modq.data_ptr<uint64_t>());
  auto* temp_ptr = reinterpret_cast<uint64_t*>(temp.data_ptr<uint64_t>());

  auto* primes_ptr = reinterpret_cast<const uint64_t*>(moduliQ.data_ptr<uint64_t>());
  auto* br_ptr = reinterpret_cast<const uint64_t*>(barrett_ratio.data_ptr<uint64_t>());
  auto* bk_ptr = reinterpret_cast<const uint64_t*>(barrett_k.data_ptr<uint64_t>());

  auto stream = at::cuda::getCurrentCUDAStream();
  const dim3 block(256);

  // 1) iNTT on op
  iNTT_impl(
      op_ptr,
      op_ptr,
      0,
      composite_degree,
      composite_degree,
      level,
      N,
      moduliQ,
      inverse_power_of_roots_div_two,
      inverse_scaled_power_of_roots_div_two);

  // 2) build ctxtDCRT_modq
  dim3 grid1((N + block.x - 1) / block.x, composite_degree, composite_degree);
  fhe::build_ctxtDCRT_modq_kernel<<<grid1, block, 0, stream>>>(
      ctxt_ptr,
      op_ptr,
      N,
      L0,
      composite_degree,
      primes_ptr,
      br_ptr,
      bk_ptr,
      qhat_inv_modqj);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // 3) temp0 = switch_modulus(ctxt[0])
  switch_modulus(ctxt_ptr, temp_ptr, 0, L0, N, moduliQ, barrett_ratio, barrett_k);

  // 4) temp0 *= qjProduct
  dim3 grid2((N + block.x - 1) / block.x, L0);
  fhe::mul_qjProduct_kernel<<<grid2, block, 0, stream>>>(
      temp_ptr, N, L0, qjProduct, primes_ptr, br_ptr, bk_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // 5) loop d: switch_modulus into temp[init], then fused accumulate into temp0
  const int64_t init = composite_degree;
  uint64_t* init_ptr = temp_ptr + (init * L0) * N;

  for (int64_t d = 1; d < composite_degree; ++d) {
    // switch_modulus(ctxt[d,d] -> temp[init])
    switch_modulus(
        ctxt_ptr + (d * L0 + d) * N,
        init_ptr,
        d,
        L0,
        N,
        moduliQ,
        barrett_ratio,
        barrett_k);

    // fused: update temp0 in-place for all limbs l
    fhe::fused_accumulate_d_kernel<<<grid2, block, 0, stream>>>(
        temp_ptr,
        init_ptr,
        N,
        L0,
        composite_degree,
        d,
        qj,
        qjProductD,
        primes_ptr,
        br_ptr,
        bk_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  // 6) copy temp0 -> res
  cudaMemcpyAsync(
      res_ptr,
      temp_ptr, // temp0 base
      sizeof(uint64_t) * L0 * N,
      cudaMemcpyDeviceToDevice,
      stream);

  // 7) NTT(res)
  NTT_impl(
      res_ptr,
      res_ptr,
      L0,
      N,
      primes_ptr,
      reinterpret_cast<uint64_t*>(param_power_of_roots_shoup.data_ptr<uint64_t>()),
      reinterpret_cast<uint64_t*>(param_power_of_roots.data_ptr<uint64_t>()));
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
    const Tensor& moduliQ,
    const Tensor& inverse_power_of_roots_div_two,
    const Tensor& inverse_scaled_power_of_roots_div_two,
    const Tensor& param_power_of_roots_shoup,
    const Tensor& param_power_of_roots,
    const Tensor& barret_ratio,
    const Tensor& barret_k) {

  Tensor out = at::empty({L0 * N}, in.options());
  Tensor temp = at::zeros({(composite_degree + 1) * L0 * N}, in.options().dtype(kUInt64));
  Tensor ctxtDCRT_modq = at::zeros({composite_degree * L0 * N}, in.options().dtype(kUInt64));

  auto* qj_ptr = reinterpret_cast<const uint64_t*>(qj.data_ptr<uint64_t>());
  auto* qhat_inv_ptr = reinterpret_cast<const uint64_t*>(qhat_inv_modqj.data_ptr<uint64_t>());
  auto* qjProdD_ptr = reinterpret_cast<const uint64_t*>(qjProductD.data_ptr<uint64_t>());

  extend_ciphertext_cuda_template(
      out,
      in,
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
      moduliQ,
      inverse_power_of_roots_div_two,
      inverse_scaled_power_of_roots_div_two,
      param_power_of_roots_shoup,
      param_power_of_roots,
      barret_ratio,
      barret_k);

  return out;
}

} // namespace at::native
