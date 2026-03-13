import torch
from . import functional as F
from .dev_tools.decorator_factory import decorator_factory

# CUDA innerproduct_broadcast_cipher kernels are templated for up to 32 swks.
_MAX_BROADCAST_SWK_BATCH = 32


@decorator_factory
def key_switch_P_ext(cipher, cryptoContext):
    assert cipher.is_ext == False
    cv = torch.concat(
        [
            F.cv_mul_scalar(
                cipher.cv,
                cryptoContext.PModq.unsqueeze(0).unsqueeze(0),
                cryptoContext.moduliQ,
                cryptoContext.q_mu,
                cipher.cur_limbs,
            ),
            torch.zeros(
                (
                    cipher.cv.shape[0],
                    cipher.cv.shape[1],
                    cryptoContext.K,
                    cryptoContext.N,
                ),
                dtype=torch.uint64,
                device=cryptoContext.device,
            )
        ],
        dim=2
    )
    return cipher.cipher_like(cv, is_ext=True)

@decorator_factory
def modup_to_ext(cipher, cryptoContext):
    assert cipher.is_ext == False
    assert cipher.cv.shape[0] == 1
    cv = F.cv_modup(cipher.cv, cipher.cur_limbs, cryptoContext)
    return cipher.cipher_like(cv, is_ext=True)


@decorator_factory
def modup_to_ext_and_mult_rotkey_DL(cipher, indexes, cryptoContext):
    assert cipher.is_ext == False and cipher.cv.shape[0] == 1
    digits = cipher.cipher_like(F.cv_modup(cipher.cv, cipher.cur_limbs, cryptoContext), is_ext=True)

    swk = []
    special_mod_start_list = []
    for index in indexes:
        norm_index = cryptoContext.norm_rot_index(index)
        special_mod_start = cryptoContext.config.MAX_RNS_LIMBS_BY_ROT_EVK.get(norm_index, cryptoContext.L)
        swk.append(cryptoContext.get_rotation_key(norm_index))
        special_mod_start_list.append(special_mod_start)

    if not swk:
        empty = torch.empty(
            (0, 2, digits.cv0().shape[2], digits.cv0().shape[3]),
            dtype=digits.cv.dtype,
            device=digits.cv.device,
        )
        return digits.cipher_like(empty, is_ext=True)

    special_mod_start_tensor = torch.tensor(
        special_mod_start_list,
        dtype=torch.long,
        device=cryptoContext.device,
    )

    if len(swk) <= _MAX_BROADCAST_SWK_BATCH:
        sum_mult = F.cv_innerproduct_broadcast_cipher(
            digits.cv0(),
            digits.cur_limbs,
            special_mod_start_tensor,
            swk,
            cryptoContext,
        )
    else:
        chunk_outputs = []
        for start in range(0, len(swk), _MAX_BROADCAST_SWK_BATCH):
            end = start + _MAX_BROADCAST_SWK_BATCH
            chunk_outputs.append(
                F.cv_innerproduct_broadcast_cipher(
                    digits.cv0(),
                    digits.cur_limbs,
                    special_mod_start_tensor[start:end],
                    swk[start:end],
                    cryptoContext,
                )
            )
        sum_mult = torch.cat(chunk_outputs, dim=0)

    res1 = digits.cipher_like(sum_mult, is_ext=True)


    # res = []
    # for index in indexes:
    #     norm_index = cryptoContext.norm_rot_index(index)
    #     swk = cryptoContext.get_rotation_key(norm_index)
    #     sum_mult = F.cv_innerproduct(digits.cv0(), curr_limbs=digits.cur_limbs, context=cryptoContext,
    #                                 swk_bx=swk[0], swk_ax=swk[1])
    #     cipher = digits.cipher_like(sum_mult, is_ext=True)
    #     res.append(cipher)
    # cv = torch.concat([ct.cv for ct in res], dim=1)
    # cv = cv.transpose(0, 1).contiguous()
    # res = res[0].cipher_like(cv)



    # print("cv shape after transpose", cv.shape)
    # print("res1 shape", res1.cv.shape)

    # print("==========================")
    # print(res)
    # print(res1)
    # print("==========================")


    return res1


def _mult_rot_key_and_sum_ext(digits, index, cryptoContext):
    assert digits.is_ext == True
    norm_index = cryptoContext.norm_rot_index(index)
    swk = cryptoContext.get_rotation_key(norm_index)
    special_mod_start = cryptoContext.config.MAX_RNS_LIMBS_BY_ROT_EVK.get(norm_index, cryptoContext.L)
    sum_mult = F.cv_innerproduct(digits.cv0(), curr_limbs=digits.cur_limbs, special_mod_start=special_mod_start, context=cryptoContext,
                                 swk_bx=swk[0], swk_ax=swk[1])
    return digits.cipher_like(sum_mult, is_ext=True)

#todo: do we need to support mult key, considering that hoisting is only for rotation
@decorator_factory
def mult_rot_key_and_sum_ext(digits, index, cryptoContext):
    return _mult_rot_key_and_sum_ext(digits, index, cryptoContext)


@decorator_factory
def moddown_from_ext(cipher, cryptoContext):
    assert cipher.is_ext == True
    cv = F.cv_moddown(cipher.cv, cipher.cur_limbs, cryptoContext)
    return cipher.cipher_like(cv, is_ext=False)
