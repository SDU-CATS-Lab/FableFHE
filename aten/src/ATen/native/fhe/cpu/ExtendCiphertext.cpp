#include <ATen/Dispatch_v2.h>
#include <ATen/TensorOperators.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/TensorBody.h>
#include <ATen/core/interned_strings.h>
#include <ATen/ops/copy.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>

#include "ATen/native/fhe/cpu/CommonOperation.h"

#pragma clang diagnostic ignored "-Wmissing-prototypes"

namespace at::native {

static void extend_ciphertext_template(
    Tensor& res,
    const Tensor& in,
    Tensor & temp,
    Tensor & ctxtDCRT_modq,
    int64_t N,
    int64_t L0,
    int64_t logN,
    int64_t level,
    int64_t composite_degree,
    uint64_t qjProduct,
    uint64_t* qj,
    uint64_t* qhat_modqj,
    uint64_t* qhat_inv_modqj,
    uint64_t* qjProductD,
    const Tensor& moduliQ,
    const Tensor& inverse_power_of_roots_div_two,
    const Tensor& inverse_scaled_power_of_roots_div_two,
    const Tensor& param_power_of_roots_shoup,
    const Tensor& param_power_of_roots) {
  auto op = in.clone();
  auto op_ptr = reinterpret_cast<uint64_t*>(op.data_ptr<uint64_t>());
  auto res_ptr = reinterpret_cast<uint64_t*>(res.data_ptr<uint64_t>());
  auto ctxtDCRT_modq_ptr = reinterpret_cast<uint64_t*>(ctxtDCRT_modq.data_ptr<uint64_t>());
  auto temp_ptr = reinterpret_cast<uint64_t*>(temp.data_ptr<uint64_t>());
  auto moduliQ_ptr = reinterpret_cast<uint64_t*>(moduliQ.data_ptr<uint64_t>());

  // TODO: YSP We should be able to use one of the DCRTPoly methods for this; If not, we can define a new method there and use it here

  // CompositeDegree = 2: [a]_q0q1     =     [a*q1^-1]_q0 *     q1 + [a*q0^-1]_q1 *q0
  // CompositeDegree = 3: [a]_q0q1q2   =   [a*q1q2^-1]_q0 *   q1q2 + [a*q0q2^-1]_q1 *q0q2 + [a*q0q1^-1]_q2 *q0q1
  // CompositeDegree = 4: [a]_q0q1q2q3 = [a*q1q2q3^-1]_q0 * q1q2q3 + [a*q0q2q3^-1]_q1 * q0q2q3 + [a*q0q1q3^-1]_q2 * q0q1q3 + [a*q0q1q2^-1]_q3 * q0q1q2

  uint32_t init_element_index = composite_degree;
//  for (size_t i = 0; i < len(cv); i++) # this loop is done in frontend (openfhe: for (size_t i = 0; i < ctxtDCRT.size(); i++) {

  iNTT_impl(
      op_ptr,
      op_ptr,
      0,
      composite_degree, // todo： what is batch
      composite_degree,
      level,
      N,
      inverse_power_of_roots_div_two,
      moduliQ,
      inverse_scaled_power_of_roots_div_two);

  for (size_t j = 0; j < composite_degree; j++){ // Only level 0(with #poly of composite_degree) ciphertext used here. Other towers ignored to make CKKS bootstrapping faster.
    for (size_t k = 0; k < composite_degree; k++){
      for (size_t n=0; n < N; n++){
          uint64_t* in = op_ptr+j*N+n;
          uint64_t* res = ctxtDCRT_modq_ptr+(k*L0+j)*N+n;
          *res = (*in * qhat_inv_modqj[k]) % moduliQ_ptr[j]; // todo: do not use * and %
      }
    }
  }

  //=========================================================================================================
  //    temp[0] = ctxtDCRT_modq[0].GetElementAtIndex(0);
  //    for (auto& el : temp[0].GetAllElements()) {
  //        el *= qjProduct;
  //    }
  switch_modulus(ctxtDCRT_modq_ptr, temp_ptr, moduliQ, 0, L0, N);
  for (size_t o=0; o<L0;o++){
      for(size_t n=0; n<N;n++){
          uint64_t* input = temp_ptr + o*N + n;
          uint64_t* res = temp_ptr + o*N + n;
          *res = (*input * qjProduct) % moduliQ_ptr[o]; // todo: do not use * and %
      }
  }

  //=========================================================================================================
  for (size_t d =1; d < composite_degree; d++){
    switch_modulus(ctxtDCRT_modq_ptr+(d*L0+d)*N, temp_ptr+init_element_index*L0*N, moduliQ, d, L0, N);
    for (size_t k = 0; k < composite_degree; k++){
      if (k != d) {
        for (size_t n=0; n < N; n++){
            uint64_t* input = temp_ptr + k*N + n;
            uint64_t* res = temp_ptr + (d*L0+k)*N + + n;
            *res = (*input * qj[k]) % moduliQ_ptr[k]; // todo: do not use * and % (not so sure about moduliQ_ptr[k]
        }
      }
    }

  //=========================================================================================================


    for (size_t j = composite_degree; j < L0; j++) {
      for (size_t n=0; n < N; n++){
          uint64_t* input = temp_ptr + (init_element_index*L0+j)*N + n;
          uint64_t* res = temp_ptr + (d*L0+j)*N + n;
          __uint128_t tmp_product= static_cast<__uint128_t>(*input) * static_cast<__uint128_t>(qjProductD[d*L0+j]);
          __uint128_t tmp_product_mod= tmp_product % static_cast<__uint128_t>(moduliQ_ptr[j]);
          *res =static_cast<uint64_t>(tmp_product_mod); // todo: do not use *
      }
    }

    //=========================================================================================================
    for (size_t n=0; n < N; n++){
      uint64_t* input = temp_ptr + (init_element_index*L0+d)*N + n;
      uint64_t* res = temp_ptr + (d*L0+d)*N + n;
      *res = (*input * qjProductD[d*L0+d]) % moduliQ_ptr[d]; // todo: do not use *
    }

    //=========================================================================================================
    //    temp[0] += temp[d];
    for (size_t l = 0; l < L0; l++){
        for (size_t n=0; n < N; n++){
          uint64_t* input0 = temp_ptr + (d*L0+l)*N + n;
          uint64_t* input1 = temp_ptr + l*N + n;
          uint64_t* res = res_ptr + l*N + n;
          *res = (*input0 + *input1) % moduliQ_ptr[l]; // todo: do not use +
        }
    }

 }

  NTT_impl(
      res_ptr,
      0,
      L0,
      N,
      param_power_of_roots_shoup,
      moduliQ,
      param_power_of_roots);
}

Tensor extend_ciphertext_cpu(
    const Tensor& res,
    const Tensor& in,
    int64_t N,
    int64_t L0,
    int64_t logN,
    int64_t level,
    int64_t composite_degree,
    int64_t qjProduct,
    const Tensor& qj,
    const Tensor& qhat_modqj,
    const Tensor& qhat_inv_modqj,
    const Tensor& qjProductD,
    const Tensor& moduliQ,
    const Tensor& inverse_power_of_roots_div_two,
    const Tensor& inverse_scaled_power_of_roots_div_two,
    const Tensor& param_power_of_roots_shoup,
    const Tensor& param_power_of_roots,
    const Tensor& barret_ratio,
    const Tensor& barret_k) {
  Tensor out = at::empty_like(res).resize_({L0 * N});
  Tensor temp = at::zeros((composite_degree + 1)*L0*N, in.options().dtype(kUInt64));
  Tensor ctxtDCRT_modq = at::zeros(composite_degree*L0*N, in.options().dtype(kUInt64));

  auto qj_ptr = reinterpret_cast<uint64_t*>(qj.data_ptr<uint64_t>());
  auto qhat_modqj_ptr = reinterpret_cast<uint64_t*>(qhat_modqj.data_ptr<uint64_t>());
  auto qhat_inv_modqj_ptr = reinterpret_cast<uint64_t*>(qhat_inv_modqj.data_ptr<uint64_t>());
  auto qjProductD_ptr = reinterpret_cast<uint64_t*>(qjProductD.data_ptr<uint64_t>());
  //   out.resize_({2, (curr_limbs + alpha) * param_degree});
  extend_ciphertext_template(
      out,
      in,
      temp,
      ctxtDCRT_modq,
      N,
      L0,
      logN,
      level,
      composite_degree,
      qjProduct,
      qj_ptr,
      qhat_modqj_ptr,
      qhat_inv_modqj_ptr,
      qjProductD_ptr,
      moduliQ,
      inverse_power_of_roots_div_two,
      inverse_scaled_power_of_roots_div_two,
      param_power_of_roots_shoup,
      param_power_of_roots);
  return out;
}

} // namespace at::native
