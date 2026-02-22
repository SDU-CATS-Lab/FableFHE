import math
import torch
import warnings,traceback,sys
from .ciphertext import *
from . import functional as F
from . import hybrid_keyswitch
from .dev_tools.decorator_factory import decorator_factory



# drop last elem is a inplace operation now
def _drop_last_elements(ct, num_levels, cryptoContext):
    assert num_levels <= ct.cur_limbs and num_levels >= 0, \
        f"Assertion failed: num_levels = {num_levels}, ct.cur_limbs = {ct.cur_limbs}. " \
        "num_levels should be between 0 and ct.cur_limbs (inclusive)."
    return ct.cipher_like(ct.cv[:, :, :ct.cur_limbs-num_levels].clone(), cur_limbs=ct.cur_limbs - num_levels)

@decorator_factory
def drop_last_elements(ct, num_levels, cryptoContext):
    return _drop_last_elements(ct, num_levels, cryptoContext)

# note: AdjustLevelsInPlace in rns-leveledshe.cpp
# mainly for "FIXEDMANUAL" case
def _adjust_levels(ct1, ct2, cryptoContext):
    ct1, ct2 = ct1.shallow_copy(), ct2.shallow_copy()
    if ct1.cur_limbs > ct2.cur_limbs:
        ct1 = _drop_last_elements(ct1, ct1.cur_limbs - ct2.cur_limbs, cryptoContext)
    elif ct1.cur_limbs < ct2.cur_limbs:
        ct2 = _drop_last_elements(ct2, ct2.cur_limbs - ct1.cur_limbs, cryptoContext)
    return ct1, ct2


def _auto_adjust_to(cipher, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext):
    assert cipher.cur_limbs >= target_limbs, \
        f"Assertion failed: cipher.cur_limbs = {cipher.cur_limbs}, target_limbs = {target_limbs}. "

    composite_degree = cryptoContext.composite_degree
    rescaleTech = cryptoContext.rescaleTech
    if cipher.cur_limbs == target_limbs:
        if cipher.noise_deg < target_noise_deg:
            return _eval_mult_core(cipher, 1.0, cryptoContext)
        else:
            return cipher.shallow_copy()
    else:  # cur_limbs > target_limbs, cur_level < target_level(openfhe)
        if cipher.noise_deg == 2 and target_noise_deg == 2:
            if rescaleTech == "FLEXIBLEAUTO" or rescaleTech == "COMPOSITESCALINGAUTO":
                # if both degree 2, mul the higher to a factor, then rescale, then drop
                # interesting, ct1 actually has a noise_deg == 2, but can still do a rescale
                scf1 = cipher.scaling_factor
                scf2 = target_scaling_factor
                scf = cryptoContext.GetScalingFactorReal(cipher.cur_limbs)
                q1 = cryptoContext.GetModReduceFactor(cipher.cur_limbs - 1)
                for j in range(1, composite_degree):
                    q1 *= cryptoContext.GetModReduceFactor(cipher.cur_limbs - j - 1)
                cnst = scf2 / scf1 * q1 / scf
            elif  rescaleTech == "FIXEDAUTO":
                cnst = 1.0
            else:
                raise NotImplementedError
            cipher = _eval_mult_core(cipher, cnst, cryptoContext)
            cipher = _homo_rescale_internal(cipher, composite_degree, cryptoContext)
            if cipher.cur_limbs > target_limbs: # cipher.cur_limbs is dynamically updated, therefore no need to minus composite_degree in the condition check as openFHE dose in `void LeveledSHECKKSRNS::AdjustLevelsAndDepthInPlace`.
                cipher = _drop_last_elements(
                    cipher,
                    cipher.cur_limbs - target_limbs,
                    cryptoContext,
                )
            cipher.scaling_factor = target_scaling_factor
            # so the output has noise_deg2, and the same cur_limb
        elif cipher.noise_deg == 1 and target_noise_deg == 1:
            if rescaleTech == "FLEXIBLEAUTO" or rescaleTech == "COMPOSITESCALINGAUTO":
                # if both degree 1, mul the higher to a factor, then drop, then rescale
                # interesting, here we can do drop first...
                scf1 = cipher.scaling_factor
                scf2 = cryptoContext.GetScalingFactorRealBig(target_limbs + composite_degree)
                scf = cryptoContext.GetScalingFactorReal(cipher.cur_limbs)
                cnst = scf2 / scf1 / scf
            elif rescaleTech == "FIXEDAUTO":
                cnst = 1.0
            else:
                raise NotImplementedError
            cipher = _eval_mult_core(cipher, cnst, cryptoContext)
            if cipher.cur_limbs > target_limbs + composite_degree:
                cipher = _drop_last_elements(
                    cipher,
                    cipher.cur_limbs - target_limbs - composite_degree,
                    cryptoContext,
                )
            cipher = _homo_rescale_internal(cipher, composite_degree, cryptoContext)
            cipher.scaling_factor = target_scaling_factor
            # so the output has noise_deg 1, and the same cur_limb
        elif cipher.noise_deg == 2 and target_noise_deg == 1:
            # if ct1 has degree 2, and it is just 1 more limb, do a rescale (seems this is the case the same as fix?)
            if cipher.cur_limbs == target_limbs + composite_degree:
                cipher = _homo_rescale_internal(cipher, composite_degree, cryptoContext)
            else:
                if rescaleTech == "FLEXIBLEAUTO" or rescaleTech == "COMPOSITESCALINGAUTO":
                    # otherwise, mul the higher with scale factor, rescale, drop, rescale.
                    # the last rescale is to make sure both has degree 1
                    scf1 = cipher.scaling_factor
                    scf2 = cryptoContext.GetScalingFactorRealBig(cryptoContext.L - (cryptoContext.L - target_limbs - composite_degree))
                    scf = cryptoContext.GetScalingFactorReal(cipher.cur_limbs)
                    q1 = cryptoContext.GetModReduceFactor(cipher.cur_limbs - 1)
                    for j in range(1, composite_degree):
                        q1 *= cryptoContext.GetModReduceFactor(cipher.cur_limbs - j - 1)
                    cnst = scf2 / scf1 * q1 / scf
                elif rescaleTech == "FIXEDAUTO":
                    cnst = 1.0
                else:
                    raise NotImplementedError
                cipher = _eval_mult_core(cipher, cnst, cryptoContext)
                cipher = _homo_rescale_internal(cipher, composite_degree, cryptoContext)
                if cipher.cur_limbs > target_limbs + composite_degree:
                    cipher = _drop_last_elements(
                        cipher,
                        cipher.cur_limbs - target_limbs - composite_degree,
                        cryptoContext,
                    )
                cipher = _homo_rescale_internal(cipher, composite_degree, cryptoContext)
                cipher.scaling_factor = target_scaling_factor
        elif cipher.noise_deg == 1 and target_noise_deg == 2:
            if rescaleTech == "FLEXIBLEAUTO" or rescaleTech == "COMPOSITESCALINGAUTO":
                # if the higher has a lower degree, mul it with the factor, and then drop
                # so the output has noise_deg 2, and same cur_limb
                scf1 = cipher.scaling_factor
                scf2 = target_scaling_factor
                scf = cryptoContext.GetScalingFactorReal(cipher.cur_limbs)
                cnst = scf2 / scf1 / scf
            elif rescaleTech == "FIXEDAUTO":
                cnst = 1.0
            else:
                raise NotImplementedError
            cipher = _eval_mult_core(cipher, cnst, cryptoContext)
            cipher = _drop_last_elements(cipher, cipher.cur_limbs - target_limbs, cryptoContext)
            cipher.scaling_factor = target_scaling_factor
        else:
            print("noise_deg", cipher.noise_deg, target_noise_deg)
            raise ValueError

    return cipher


def _fixmanual_adjust_to(cipher, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext):
    assert cipher.noise_deg == 1 and target_noise_deg == 1, \
        f"Assertion failed: cipher.noise_deg = {cipher.noise_deg}, target_noise_deg = {target_noise_deg}. " \
        "Both cipher.noise_deg and target_noise_deg should be equal to 1."
    return _drop_last_elements(cipher, cipher.cur_limbs - target_limbs, cryptoContext)

def _adjust_levels_and_depth(ct1, ct2, cryptoContext):
    if ct1.cur_limbs > ct2.cur_limbs:
        target_limbs = ct2.cur_limbs
        target_noise_deg = ct2.noise_deg
        target_scaling_factor = ct2.scaling_factor
        # print("case1", target_limbs, target_noise_deg, target_scaling_factor)
    elif ct1.cur_limbs < ct2.cur_limbs:
        target_limbs = ct1.cur_limbs
        target_noise_deg = ct1.noise_deg
        target_scaling_factor = ct1.scaling_factor
        # print("case2", target_limbs, target_noise_deg, target_scaling_factor)
    else:
        target_limbs = ct1.cur_limbs
        target_noise_deg = max(ct1.noise_deg, ct2.noise_deg)
        target_scaling_factor = None
        # print("case3", target_limbs, target_noise_deg, target_scaling_factor)
    return _adjust_to(ct1, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext), _adjust_to(
        ct2, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext
    )

# AdjustForAddOrSubInPlace in rns-leveledshe.cpp
def _adjust_for_add_or_sub(in0, in1, cryptoContext):
    if cryptoContext.rescaleTech == "FIXEDMANUAL":
        assert in0.noise_deg == in1.noise_deg, \
            f"Assertion failed: in0.noise_deg = {in0.noise_deg}, in1.noise_deg = {in1.noise_deg}. " \
            "Both in0.noise_deg and in1.noise_deg should be equal."
        return _adjust_levels(in0, in1, cryptoContext)
    else:
        return _adjust_levels_and_depth(in0, in1, cryptoContext)


def _adjust_for_mult(ct1: Cipher, ct2: Cipher, cryptoContext):
    if cryptoContext.rescaleTech == "FIXEDMANUAL":
        rct1, rct2 = _adjust_levels(ct1, ct2, cryptoContext)
    else:
        # inline `AdjustLevelsAndDepthToOneInPlace` in ckksrns-leveledshe.cpp as following
        rct1, rct2 = _adjust_levels_and_depth(ct1, ct2, cryptoContext)
        if rct1.noise_deg == 2:
            rct1 = _homo_rescale_internal(rct1, cryptoContext.composite_degree, cryptoContext)
        if rct2.noise_deg == 2:  # if rct1's noise_deg is 1, so is rct2
            rct2 = _homo_rescale_internal(rct2, cryptoContext.composite_degree, cryptoContext)
    return rct1, rct2


from enum import Enum


class LargeScalingFactorConstants(Enum):
    MAX_BITS_IN_WORD = 61
    MAX_LOG_STEP = 60


# CRTMult in ckkspackedencoding.cpp
def _crt_mult(xs, ys, mods):
    return [(int(x) * int(y)) % int(mod) for x, y, mod in zip(xs, ys, mods)]


def _get_element_for_eval_add_or_sub(constant, cur_limbs, noise_deg, cryptoContext):

    if cryptoContext.rescaleTech == "FLEXIBLEAUTOEXT" and cur_limbs == cryptoContext.L:
        sc_factor = cryptoContext.GetScalingFactorRealBig(cur_limbs)
    else:
        sc_factor = cryptoContext.GetScalingFactorReal(cur_limbs)

    # Compute approxFactor to avoid overflow issues
    log_approx = 0
    res = math.fabs(constant * sc_factor)
    if cryptoContext.rescaleTech == "COMPOSITESCALINGAUTO" or cryptoContext.rescaleTech == "COMPOSITESCALINGMANUAL":
        res = max(res, math.fabs(sc_factor))

    if res > 0:
        log_sf = int(math.ceil(math.log2(res)))
        log_valid = min(log_sf, LargeScalingFactorConstants.MAX_BITS_IN_WORD.value)
        log_approx = log_sf - log_valid

    log_approx_cp = log_approx
    approx_factor = float(pow(2, log_approx))
    sc_constant = int(constant * sc_factor / approx_factor + 0.5)

    crt_constant = cur_limbs * [sc_constant]

    # Scale back up by approxFactor within the CRT multiplications.
    if log_approx > 0:
        log_step = min(log_approx, LargeScalingFactorConstants.MAX_LOG_STEP.value)
        int_step = 2**log_step
        crt_approx = cur_limbs * [int_step]
        log_approx -= log_step

        while log_approx > 0:
            log_step = min(log_approx, LargeScalingFactorConstants.MAX_LOG_STEP.value)
            int_step = 2**log_step
            crt_sf = cur_limbs * [int_step]
            crt_approx = _crt_mult(crt_approx, crt_sf, cryptoContext.moduliQ_scalar)
            log_approx -= log_step

        crt_constant = _crt_mult(crt_constant, crt_approx, cryptoContext.moduliQ_scalar)

    # Handle FLEXIBLEAUTOEXT mode at level 0, we don't use the depth to calculate the scaling factor,
    # so we return the value before taking the depth into account.
    if cryptoContext.rescaleTech == "FLEXIBLEAUTOEXT" and cur_limbs == cryptoContext.L:
        return crt_constant

    if (cryptoContext.rescaleTech =="COMPOSITESCALINGAUTO" or cryptoContext.rescaleTech=="COMPOSITESCALINGMANUAL"):
        logSF_cp = math.ceil(math.log2(res))
        if logSF_cp < 64:
            int_sc_factor = int(sc_factor + 0.5)
            crt_sc_factor = cur_limbs * [int_sc_factor]
            for i in range(1, noise_deg):
                crt_constant = _crt_mult(crt_constant,crt_sc_factor,cryptoContext.moduliQ_scalar)
        else:
            # Multiply scFactor in two steps: scFactor / approxFactor and then approxFactor
            int_sc_factor = int(sc_factor / approx_factor + 0.5)
            crt_sc_factor = cur_limbs * [int_sc_factor]
            for i in range(1, noise_deg):
                crt_constant = _crt_mult(crt_constant, crt_sc_factor, cryptoContext.moduliQ_scalar)
            if log_approx_cp >0:
                log_step = log_approx_cp \
                    if log_approx_cp <= LargeScalingFactorConstants.MAX_LOG_STEP.value \
                    else LargeScalingFactorConstants.MAX_LOG_STEP.value
                int_step = 2**log_step
                crt_approx = cur_limbs * [int_step]
                log_approx_cp-=log_step
                while log_approx_cp>0:
                    log_step = log_approx_cp \
                        if log_approx_cp <= LargeScalingFactorConstants.MAX_LOG_STEP.value \
                        else LargeScalingFactorConstants.MAX_LOG_STEP.value
                    int_step = 2**log_step
                    crt_sf = cur_limbs * [int_step]
                    crt_approx = _crt_mult(crt_approx, crt_sf, cryptoContext.moduliQ_scalar)
                    log_approx_cp-=log_step
                for i in range(1, noise_deg):
                    crt_constant = _crt_mult(crt_constant, crt_approx, cryptoContext.moduliQ_scalar)
    else:
        # Final scaling factor adjustments
        int_sc_factor = int(sc_factor + 0.5)
        crt_sc_factor = cur_limbs * [int_sc_factor]

        for i in range(1, noise_deg):
            crt_constant = _crt_mult(crt_constant, crt_sc_factor, cryptoContext.moduliQ_scalar)

    return crt_constant


# note: GetElementForEvalMult in ckksrns-leveledshe.cpp
def _get_element_for_eval_mult(constant, cur_limbs, cryptoContext):
    sc_factor = cryptoContext.GetScalingFactorReal(cur_limbs)

    # note: Assuming DoubleInteger is equivalent to Python's int (arbitrary precision)
    MAX_BITS_IN_WORD_LOCAL = 125

    # Compute approxFactor, a value to scale down by, in case the value exceeds a 64-bit integer.
    log_approx = 0
    res = math.fabs(constant * sc_factor)
    if res > 0:
        log_sf = int(math.ceil(math.log2(res)))
        log_valid = log_sf if log_sf <= MAX_BITS_IN_WORD_LOCAL else MAX_BITS_IN_WORD_LOCAL
        log_approx = log_sf - log_valid

    approx_factor = float(pow(2, log_approx))

    large = int((constant / approx_factor * sc_factor) + 0.5)
    large_abs = abs(large)
    bound = 1 << 63

    factors = [0] * cur_limbs
    if large_abs >= bound:
        for i in range(cur_limbs):
            reduced = large % cryptoContext.moduliQ_scalar[i]
            factors[i] = reduced + cryptoContext.moduliQ_scalar[i] if reduced < 0 else reduced
    else:
        sc_constant = int(large)
        for i in range(cur_limbs):
            reduced = sc_constant % int(cryptoContext.moduliQ_scalar[i])
            factors[i] = reduced + cryptoContext.moduliQ_scalar[i] if reduced < 0 else reduced

    # Scale back up by approxFactor within the CRT multiplications.
    if log_approx > 0:
        log_step = log_approx if log_approx <= LargeScalingFactorConstants.MAX_LOG_STEP.value else LargeScalingFactorConstants.MAX_LOG_STEP.value
        int_step = 1 << log_step
        crt_approx = cur_limbs * [int_step]
        log_approx -= log_step

        while log_approx > 0:
            log_step = log_approx if log_approx <= LargeScalingFactorConstants.MAX_LOG_STEP.value else LargeScalingFactorConstants.MAX_LOG_STEP.value
            int_step = 1 << log_step
            crt_sf = cur_limbs * [int_step]
            crt_approx = _crt_mult(crt_approx, crt_sf, cryptoContext.moduliQ_scalar)
            log_approx -= log_step
        factors = _crt_mult(factors, crt_approx, cryptoContext.moduliQ_scalar)

    return factors


# note: EvalMultCoreInPlace in ckksrns-leveledshe.cpp
def _eval_mult_core(in0, cnst, cryptoContext):
    factors = _get_element_for_eval_mult(cnst, in0.cur_limbs, cryptoContext)
    return _cipher_mul_scalar_double(in0, factors, cryptoContext)


def _cipher_add(in0, in1, cryptoContext):
    cv = F.cv_add(in0.cv, in1.cv, cryptoContext.moduliQ, in0.cur_limbs)
    return in0.cipher_like(cv)


def _cipher_add_ext(in0, in1, cryptoContext):
    cv = F.cv_add(
            in0.cv,
            in1.cv,
            cryptoContext.QplusP_map[in0.cur_limbs],
            in0.cur_limbs + cryptoContext.K,
        )
    return in0.cipher_like(cv)


def _cipher_sub(in0, in1, cryptoContext):
    cv = F.cv_sub(in0.cv, in1.cv, cryptoContext.moduliQ, in0.cur_limbs)
    return in0.cipher_like(cv)


def _cipher_mul(in0, in1, cryptoContext):
    bx = F.cv_mul(
        in0.cv0(),
        in1.cv0(),
        cryptoContext.moduliQ,
        cryptoContext.q_mu,
        in0.cur_limbs,
    )
    ax = F.cv_add(
        F.cv_mul(
            in0.cv0(),
            in1.cv1(),
            cryptoContext.moduliQ,
            cryptoContext.q_mu,
            in0.cur_limbs,
        ),
        F.cv_mul(
            in0.cv1(),
            in1.cv0(),
            cryptoContext.moduliQ,
            cryptoContext.q_mu,
            in0.cur_limbs,
        ),
        cryptoContext.moduliQ,
        in0.cur_limbs,
    )
    axax = F.cv_mul(
        in0.cv1(),
        in1.cv1(),
        cryptoContext.moduliQ,
        cryptoContext.q_mu,
        in0.cur_limbs,
    )
    return in0.cipher_like(
        torch.concat([bx, ax], dim=0),
        scaling_factor=in0.scaling_factor * in1.scaling_factor,
        noise_deg=in0.noise_deg + in1.noise_deg,
    ), axax


def _cipher_square(in0, cryptoContext):
    bx = F.cv_mul(
        in0.cv0(),
        in0.cv0(),
        cryptoContext.moduliQ,
        cryptoContext.q_mu,
        in0.cur_limbs,
    )
    ax = F.cv_mul(
        in0.cv0(),
        in0.cv1(),
        cryptoContext.moduliQ,
        cryptoContext.q_mu,
        in0.cur_limbs,
    )
    ax = F.cv_add(ax, ax, cryptoContext.moduliQ, in0.cur_limbs)
    axax = F.cv_mul(
        in0.cv1(),
        in0.cv1(),
        cryptoContext.moduliQ,
        cryptoContext.q_mu,
        in0.cur_limbs,
    )
    return in0.cipher_like(
        torch.concat([bx, ax], dim=0),
        scaling_factor=in0.scaling_factor * in0.scaling_factor,
        noise_deg=in0.noise_deg + in0.noise_deg,
    ), axax


def _cipher_add_scalar(in0, scalar, cryptoContext):
    scalar_mod = F.gen_scalar_tensor(scalar, cryptoContext.moduliQ_scalar, in0.cur_limbs)
    scalar_mod = scalar_mod.to(in0.cv.device)
    cv = torch.concat([
        F.cv_add_scalar(in0.cv0(), scalar_mod, cryptoContext.moduliQ, in0.cur_limbs),
        in0.cv1(),
    ], dim=0)
    return in0.cipher_like(cv)


def _cipher_sub_scalar(in0, scalar, cryptoContext):
    scalar_mod = F.gen_scalar_tensor(scalar, cryptoContext.moduliQ_scalar, in0.cur_limbs)
    scalar_mod = scalar_mod.to(in0.cv.device)
    cv = torch.concat([
        F.cv_sub_scalar(in0.cv0(), scalar_mod, cryptoContext.moduliQ, in0.cur_limbs),
        in0.cv1(),
    ], dim=0)
    return in0.cipher_like(cv)


def _cipher_mul_scalar_double(in0, scalar, cryptoContext):
    scalar_mod = F.gen_scalar_tensor(scalar, cryptoContext.moduliQ_scalar, in0.cur_limbs)
    scalar_mod = scalar_mod.to(in0.cv.device)
    cv = F.cv_mul_scalar(
        in0.cv,
            scalar_mod,
            cryptoContext.moduliQ,
            cryptoContext.q_mu,
            in0.cur_limbs,
        )
    scFactor = cryptoContext.GetScalingFactorReal(in0.cur_limbs)
    return in0.cipher_like(cv, scaling_factor=in0.scaling_factor * scFactor, noise_deg=in0.noise_deg + 1)


def _cipher_mul_scalar_int(in0, scalar, cryptoContext):
    scalar_mod = F.gen_scalar_tensor(scalar, cryptoContext.moduliQ_scalar, in0.cur_limbs)
    scalar_mod = scalar_mod.to(in0.cv.device)
    cv = F.cv_mul_scalar(
            in0.cv,
            scalar_mod,
            cryptoContext.moduliQ,
            cryptoContext.q_mu,
            in0.cur_limbs,
        )
    return in0.cipher_like(cv, scaling_factor=in0.scaling_factor, noise_deg=in0.noise_deg)


def _cipher_neg(in0, cryptoContext):
    cv = F.cv_neg(in0.cv, cryptoContext.moduliQ, in0.cur_limbs)
    return in0.cipher_like(cv, scaling_factor=in0.scaling_factor, noise_deg=in0.noise_deg)

def _adjust_to(cipher, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext):
    assert (cipher.cur_limbs - cipher.noise_deg) >= (target_limbs - target_noise_deg), \
        f"Assertion failed: (cipher.cur_limbs - cipher.noise_deg) = {cipher.cur_limbs - cipher.noise_deg}, " \
        f"(target_limbs - target_noise_deg) = {target_limbs - target_noise_deg}. " \
        "cipher.cur_limbs - cipher.noise_deg should be greater than or equal to target_limbs - target_noise_deg."
    if (cryptoContext.rescaleTech == "FLEXIBLEAUTO" or cryptoContext.rescaleTech == "FIXEDAUTO"
        or cryptoContext.rescaleTech == "COMPOSITESCALINGAUTO"):
        return _auto_adjust_to(cipher, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext)
    elif cryptoContext.rescaleTech == "FIXEDMANUAL":
        return _fixmanual_adjust_to(cipher, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext)
    else:
        raise ValueError 


@decorator_factory
def adjust_to(cipher, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext):
    return _adjust_to(cipher, target_limbs, target_noise_deg, target_scaling_factor, cryptoContext)


def _cipher_automorphism(in0, index, cryptoContext):
    norm_index = cryptoContext.norm_rot_index(index)
    limbs = in0.cur_limbs if in0.is_ext == False else in0.cur_limbs + cryptoContext.K
    cv = F.cv_automorphism_transform(in0.cv, limbs, norm_index, cryptoContext)
    return in0.cipher_like(cv)

# todo: input len of in0.cv could be 1
@decorator_factory
def cipher_automorphism(in0, index, cryptoContext):
    return _cipher_automorphism(in0, index, cryptoContext)


@decorator_factory
def homo_add(in0, in1, cryptoContext):
    in0, in1 = _adjust_for_add_or_sub(in0, in1, cryptoContext)
    if in0.is_ext:
        return _cipher_add_ext(in0, in1, cryptoContext)
    else:
        return _cipher_add(in0, in1, cryptoContext)


@decorator_factory
def homo_sub(in0, in1, cryptoContext):
    in0, in1 = _adjust_for_add_or_sub(in0, in1, cryptoContext)
    return _cipher_sub(in0, in1, cryptoContext)


@decorator_factory
def homo_rescale(ct, levels, cryptoContext):
    if cryptoContext.rescaleTech == "FIXEDMANUAL":
        if ct.noise_deg - levels//cryptoContext.composite_degree == 1:
            return _homo_rescale_internal(ct, levels, cryptoContext)
        else:
            warnings.warn(f"Rescaling should not put here. Current ct.noise_deg: {ct.noise_deg}.", Warning)
            # print call stack and end the program
            traceback.print_stack()
            # sys.exit(1)
            return ct
    else:
        return ct


def _homo_rescale_internal(ct, levels, cryptoContext):
    # assert levels in (0, 1), f"input level = {levels}, only support 0 or 1" # deprecated for composite rescale
    assert ct.cur_limbs-levels > 0, "there aren't enough limbs to be rescaled"
    assert ct.noise_deg-levels//cryptoContext.composite_degree >= 1, f"ct.noise_deg = {ct.noise_deg}, rescaled levels = {levels//cryptoContext.composite_degree}, there aren't enough noise_deg to be rescaled"
    if levels == 0:
        return ct.deep_copy()

    def _rescale_n_times(cv, levels):
        for l in range(levels):
            cv = F.cv_drop_last_element_and_scale(cv, ct.cur_limbs - l, l, cryptoContext)
        return cv

    res_cv = _rescale_n_times(ct.cv, levels)

    scFactor = ct.scaling_factor
    for l in range(levels):
        modReduceFactor = cryptoContext.GetModReduceFactor(
            ct.cur_limbs - 1 - l
        )  # corresponding to openfhe: (sizeQl -1 -i), we need to use the value of input ct
        scFactor = scFactor / modReduceFactor

    return ct.cipher_like(
        res_cv,
        cur_limbs=ct.cur_limbs - levels,
        scaling_factor=scFactor,
        noise_deg=ct.noise_deg - levels//cryptoContext.composite_degree,
    )

@decorator_factory
def force_rescale(ct, levels, cryptoContext):
    return _homo_rescale_internal(ct, levels, cryptoContext)

@decorator_factory
def homo_mul(in0, in1, cryptoContext):
    # note: AdjustForMultInPlace in rns-leveledshe.cpp
    in0, in1 = _adjust_for_mult(in0, in1, cryptoContext)
    res, axax = _cipher_mul(in0, in1, cryptoContext)
    tmp = res.cipher_like(
        F.cv_keyswitch(
            axax,
            res.cur_limbs,
            cryptoContext.L,
            cryptoContext.mult_swk_bx,
            cryptoContext.mult_swk_ax,
            cryptoContext,
        )
    )
    return _cipher_add(res, tmp, cryptoContext)


@decorator_factory
def homo_square(in0, cryptoContext):
    if cryptoContext.rescaleTech != "FIXEDMANUAL" and in0.noise_deg != 1:
        in0 = _homo_rescale_internal(in0, cryptoContext.composite_degree, cryptoContext)
    res, axax = _cipher_square(in0, cryptoContext)
    tmp = res.cipher_like(
        F.cv_keyswitch(
            axax,
            res.cur_limbs,
            cryptoContext.L,
            cryptoContext.mult_swk_bx,
            cryptoContext.mult_swk_ax,
            cryptoContext,
        )
    )
    return _cipher_add(res, tmp, cryptoContext)


@decorator_factory
def homo_add_scalar_double(in0, cnst, cryptoContext, precomp=None):
    tmpr = _get_element_for_eval_add_or_sub(math.fabs(cnst), in0.cur_limbs, in0.noise_deg, cryptoContext)
    if cnst < 0:
        return _cipher_sub_scalar(in0, tmpr, cryptoContext)
    else:
        return _cipher_add_scalar(in0, tmpr, cryptoContext)


def homo_add_scalar_int(in0, scalar, cryptoContext):
    return _cipher_add_scalar(in0, scalar, cryptoContext)


# note: corresponds to MultByIntegerInPlace in openfhe, the datatype of scalar in openfhe is `uint64_t`
@decorator_factory
def homo_mul_scalar_int(in0, scalar, cryptoContext):
    res = _cipher_mul_scalar_int(in0, abs(scalar), cryptoContext)
    if scalar < 0:
        res = _cipher_neg(res, cryptoContext)
    return res


# note: EvalMultInPlace in ckksrns-leveledshe.cpp
@decorator_factory
def homo_mul_scalar_double(in0, cnst, cryptoContext):
    if cryptoContext.rescaleTech != "FIXEDMANUAL" and in0.noise_deg == 2:
        in0 = _homo_rescale_internal(in0, cryptoContext.composite_degree, cryptoContext)
    return _eval_mult_core(in0, cnst, cryptoContext)


@decorator_factory
def homo_rotate(in0, index, cryptoContext):
    if index ==0:
        return in0.deep_copy()
    norm_index = cryptoContext.norm_rot_index(index)
    swk = cryptoContext.get_rotation_key(norm_index)
    special_mod_start = cryptoContext.config.MAX_RNS_LIMBS_BY_ROT_EVK.get(norm_index, cryptoContext.L)
    res = in0.cipher_like(F.cv_keyswitch(in0.cv1(), in0.cur_limbs, special_mod_start, swk[0], swk[1], cryptoContext))
    res.cv[0:1] = F.cv_add(in0.cv0(), res.cv0(), cryptoContext.moduliQ, in0.cur_limbs)
    res = _cipher_automorphism(res, index, cryptoContext)

    return res


@decorator_factory
def eval_fast_rotate(digits, index, cryptoContext):
    assert not index == 0
    result = hybrid_keyswitch._mult_rot_key_and_sum_ext(digits, index, cryptoContext)
    result = _cipher_automorphism(result, index, cryptoContext)
    return result


@decorator_factory
def eval_fast_rotate_and_add_new(digits, cipher, index, need_moddown, cryptoContext):
    assert not index == 0
    assert cipher.is_ext == False

    result = digits
    if need_moddown:
        result = hybrid_keyswitch.moddown_from_ext(result, cryptoContext)
        cipher_cv0 = cipher.cv0()
    else:
        cipher_cv0 = F.cv_mul_scalar(
            cipher.cv0(),
            cryptoContext.PModq.unsqueeze(0).unsqueeze(0),
            cryptoContext.moduliQ,
            cryptoContext.q_mu,
            cipher.cur_limbs,
        )  # PModUp

    result.cv[0:1] = F.cv_add(
        result.cv0(),
        cipher_cv0,
        cryptoContext.moduliQ,
        cipher.cur_limbs,
        inplace=True,
    )

    result = _cipher_automorphism(result, index, cryptoContext)

    return result


@decorator_factory
def eval_fast_rotate_and_add_batch(cipher, indexes, need_moddown, cryptoContext):
    assert cipher.is_ext == False

    batched_rotated_cipher = hybrid_keyswitch.modup_to_ext_and_mult_rotkey_DL(
        extract_cv(cipher, 1, cryptoContext), indexes, cryptoContext
    )

    results = {}
    for i in range(len(indexes)):
        index = indexes[i]
        result = batched_rotated_cipher.cipher_like(batched_rotated_cipher.cv[i].unsqueeze(1))
        if need_moddown:
            result = hybrid_keyswitch.moddown_from_ext(result, cryptoContext)
            cipher_cv0 = cipher.cv0()
        else:
            cipher_cv0 = F.cv_mul_scalar(
            cipher.cv0(),
            cryptoContext.PModq.unsqueeze(0).unsqueeze(0),
            cryptoContext.moduliQ,
            cryptoContext.q_mu,
            cipher.cur_limbs,
        )  # PModUp

        result.cv[0:1] = F.cv_add(
            result.cv0(),
            cipher_cv0,
            cryptoContext.moduliQ,
            cipher.cur_limbs,
            inplace=True,
        )

        result = _cipher_automorphism(result, index, cryptoContext)
        results[index] = result
    return results

@decorator_factory
def eval_fast_rotate_and_add(digits, cipher, index, need_moddown, cryptoContext):
    assert not index == 0
    assert cipher.is_ext == False

    result = hybrid_keyswitch._mult_rot_key_and_sum_ext(digits, index, cryptoContext)

    if need_moddown:
        result = hybrid_keyswitch.moddown_from_ext(result, cryptoContext)
        cipher_cv0 = cipher.cv0()
    else:
        cipher_cv0 = F.cv_mul_scalar(
            cipher.cv0(),
            cryptoContext.PModq.unsqueeze(0).unsqueeze(0),
                    cryptoContext.moduliQ,
                    cryptoContext.q_mu,
                    cipher.cur_limbs,
                )  # PModUp

            # post add after ks
    # if need_moddown = False, operate sumMult.cv0()[:curr_limbs], and sumMult.cv0()[curr_limbs+1:] remain unchanged,
            # so the `inplace` can't be removed trivially
    result.cv[0:1] = F.cv_add(
        result.cv0(),
                cipher_cv0,
                cryptoContext.moduliQ,
                cipher.cur_limbs,
                inplace=True,
            )

    result = _cipher_automorphism(result, index, cryptoContext)

    return result


def homo_conjugate(in0, cryptoContext):
    return homo_rotate(in0, 2 * cryptoContext.N - 1, cryptoContext)


@decorator_factory
def homo_add_pt(cipher: Cipher, plaintext: Plaintext, cryptoContext):
    # res0 = cipher.deep_copy()
    ctmorphed = plaintext.cipher_like(plaintext.cv)  # MorphPlaintext in openfhe
    res0, res1 = _adjust_for_add_or_sub(cipher, ctmorphed, cryptoContext)
    res0.cv = torch.concat([
        F.cv_add(res0.cv0(), res1.cv0(), cryptoContext.moduliQ, res0.cur_limbs),
        res0.cv1(),
    ], dim=0)
    # res0.cv[0] = F.cv_add(
    #     res0.cv[0], res1.cv[0], cryptoContext.moduliQ, res0.cur_limbs
    # )
    return res0


@decorator_factory
def homo_mul_pt(cipher: Cipher, plaintext: Plaintext, cryptoContext):
    # if (isinstance(cipher, Cipher) and isinstance(plaintext, Plaintext)) :
    #     in_ct, in_pt = cipher, plaintext
    # elif (isinstance(cipher, Plaintext) and isinstance(plaintext, Cipher)):
    #     in_ct, in_pt = plaintext, cipher
    # else:
    #     raise TypeError("Invalid parameters: one must be ciphertext and the other must be plaintext.")
    assert False, "deprecated function"
    assert cipher.cv.shape[0] == 2

    if cipher.slots != plaintext.slots:
        warnings.warn(
            f"slots unequal! cipher.slots = {cipher.slots}, plaintext.slots = {plaintext.slots}",
            Warning,
        )
    if cipher.cur_limbs != plaintext.cur_limbs:
        warnings.warn(
            f"limbs unequal! cipher.cur_limbs = {cipher.cur_limbs}, plaintext.l = {plaintext.cur_limbs}, call adjust limbs function",
            Warning,
        )

    if cipher.is_ext:
        if (
            # cipher.cur_limbs != plaintext.cur_limbs # to support requirement for bootstrapping with different remaining limbs
            # or
            cipher.noise_deg != plaintext.noise_deg
            or cipher.scaling_factor != plaintext.scaling_factor
            or cipher.is_ext != plaintext.is_ext
        ):
            raise ValueError(
                f"Unequal values! Cipher and plaintext have mismatched properties:\n"
                f"  cipher.cur_limbs = {cipher.cur_limbs}, plaintext.cur_limbs = {plaintext.cur_limbs}\n"
                f"  cipher.noise_deg = {cipher.noise_deg}, plaintext.noise_deg = {plaintext.noise_deg}\n"
                f"  cipher.scaling_factor = {cipher.scaling_factor}, plaintext.scaling_factor = {plaintext.scaling_factor}\n"
                f"  cipher.is_ext = {cipher.is_ext}, plaintext.is_ext = {plaintext.is_ext}"
            )
        moduli = cryptoContext.QplusP_map[cipher.cur_limbs]
        mu = cryptoContext.QmuplusPmu_map[cipher.cur_limbs]
        plaintext_cv = torch.concat([plaintext.cv, plaintext.cv], dim=0) #TODO remove this
        cv = F.cv_mul(cipher.cv, plaintext_cv, moduli, mu, cipher.cur_limbs + cryptoContext.K)
        return cipher.cipher_like(
            cv,
            scaling_factor=cipher.scaling_factor * plaintext.scaling_factor,
            noise_deg=cipher.noise_deg + plaintext.noise_deg,
        )
    else:
        ctmorphed = plaintext.cipher_like(plaintext.cv)  # MorphPlaintext in openfhe
        res0, res1 = _adjust_for_mult(cipher, ctmorphed, cryptoContext)
        res0 = res0.deep_copy()
        res1 = res1.deep_copy()

        if res0.cv.shape[0] == 1:
            res0.cv = torch.concat([res0.cv, res0.cv], dim=0)
        elif res1.cv.shape[0] == 1:
            res1.cv = torch.concat([res1.cv, res1.cv], dim=0)

        moduli = cryptoContext.moduliQ
        mu = cryptoContext.q_mu
        cv = F.cv_mul(res0.cv, res1.cv, moduli, mu, res0.cur_limbs)

        return res0.cipher_like(
            cv,
            scaling_factor=res0.scaling_factor * res1.scaling_factor,
            noise_deg=res0.noise_deg + res1.noise_deg,
        )


@decorator_factory
def homo_mul_pt_broadcast(cipher: Cipher, plaintext: Plaintext, cryptoContext):
    assert cipher.cv.shape[0] == 2

    if cipher.slots != plaintext.slots:
        warnings.warn(
            f"slots unequal! cipher.slots = {cipher.slots}, plaintext.slots = {plaintext.slots}",
            Warning,
        )
    if cipher.cur_limbs != plaintext.cur_limbs:
        warnings.warn(
            f"limbs unequal! cipher.cur_limbs = {cipher.cur_limbs}, plaintext.l = {plaintext.cur_limbs}, call adjust limbs function",
            Warning,
        )

    if cipher.is_ext:
        if (
            # cipher.cur_limbs != plaintext.cur_limbs # to support requirement for bootstrapping with different remaining limbs
            # or
            cipher.noise_deg != plaintext.noise_deg
            # or cipher.scaling_factor != plaintext.scaling_factor
            or (abs(1-cipher.scaling_factor/plaintext.scaling_factor)>1e-8)  # to avoid precision issue from composite rescaling
            or cipher.is_ext != plaintext.is_ext
        ):
            raise ValueError(
                f"Unequal values! Cipher and plaintext have mismatched properties:\n"
                f"  cipher.cur_limbs = {cipher.cur_limbs}, plaintext.cur_limbs = {plaintext.cur_limbs}\n"
                f"  cipher.noise_deg = {cipher.noise_deg}, plaintext.noise_deg = {plaintext.noise_deg}\n"
                f"  cipher.scaling_factor = {cipher.scaling_factor}, plaintext.scaling_factor = {plaintext.scaling_factor}\n"
                f"  cipher.is_ext = {cipher.is_ext}, plaintext.is_ext = {plaintext.is_ext}"
            )
        moduli = cryptoContext.QplusP_map[cipher.cur_limbs]
        mu = cryptoContext.QmuplusPmu_map[cipher.cur_limbs]
        cv = F.cv_mul_pt_broadcast(cipher.cv, plaintext.cv, moduli, mu, cipher.cur_limbs + cryptoContext.K)
        return cipher.cipher_like(
            cv,
            scaling_factor=cipher.scaling_factor * plaintext.scaling_factor,
            noise_deg=cipher.noise_deg + plaintext.noise_deg,
        )
    else:
        ctmorphed = plaintext.cipher_like(plaintext.cv)  # MorphPlaintext in openfhe
        res0, res1 = _adjust_for_mult(cipher, ctmorphed, cryptoContext)
        moduli = cryptoContext.moduliQ
        mu = cryptoContext.q_mu
        cv = F.cv_mul_pt_broadcast(res0.cv, res1.cv, moduli, mu, res0.cur_limbs)
        return res0.cipher_like(
            cv,
            scaling_factor=res0.scaling_factor * res1.scaling_factor,
            noise_deg=res0.noise_deg + res1.noise_deg,
        )

@decorator_factory
def homo_mul_pt_pairwise(cipher: Cipher, plaintext: Plaintext, cryptoContext):
    assert cipher.cv.shape[0] == 2

    if cipher.slots != plaintext.slots:
        warnings.warn(
            f"slots unequal! cipher.slots = {cipher.slots}, plaintext.slots = {plaintext.slots}",
            Warning,
        )
    if cipher.cur_limbs != plaintext.cur_limbs:
        warnings.warn(
            f"limbs unequal! cipher.cur_limbs = {cipher.cur_limbs}, plaintext.l = {plaintext.cur_limbs}, call adjust limbs function",
            Warning,
        )

    if cipher.is_ext:
        if (
            # cipher.cur_limbs != plaintext.cur_limbs
            # or # to support requirement for bootstrapping with different remaining limbs orignally
            cipher.noise_deg != plaintext.noise_deg
            or cipher.scaling_factor != plaintext.scaling_factor
            or cipher.is_ext != plaintext.is_ext
        ):
            raise ValueError(
                f"Unequal values! Cipher and plaintext have mismatched properties:\n"
                f"  cipher.cur_limbs = {cipher.cur_limbs}, plaintext.cur_limbs = {plaintext.cur_limbs}\n"
                f"  cipher.noise_deg = {cipher.noise_deg}, plaintext.noise_deg = {plaintext.noise_deg}\n"
                f"  cipher.scaling_factor = {cipher.scaling_factor}, plaintext.scaling_factor = {plaintext.scaling_factor}\n"
                f"  cipher.is_ext = {cipher.is_ext}, plaintext.is_ext = {plaintext.is_ext}"
            )
        if cipher.cur_limbs != plaintext.cur_limbs:
            cv_ = torch.cat([
                            plaintext.cv0()[:cipher.cur_limbs * cryptoContext.N],
                            plaintext.cv0()[plaintext.cur_limbs * cryptoContext.N:]])
            tmp_pt = plaintext.cipher_like(cv_)
        else:
            tmp_pt = plaintext
        moduli = cryptoContext.QplusP_map[cipher.cur_limbs]
        mu = cryptoContext.QmuplusPmu_map[cipher.cur_limbs]
        cv = F.cv_mul_pt_pairwise(cipher.cv, tmp_pt.cv, moduli, mu, cipher.cur_limbs + cryptoContext.K)
        return cipher.cipher_like(
            cv,
            scaling_factor=cipher.scaling_factor * tmp_pt.scaling_factor,
            noise_deg=cipher.noise_deg + tmp_pt.noise_deg,
        )
    else:
        ctmorphed = plaintext.cipher_like(plaintext.cv)  # MorphPlaintext in openfhe
        res0, res1 = _adjust_for_mult(cipher, ctmorphed, cryptoContext)

        moduli = cryptoContext.moduliQ
        mu = cryptoContext.q_mu
        cv = F.cv_mul_pt_pairwise(res0.cv, res1.cv, moduli, mu, res0.cur_limbs)
        return res0.cipher_like(
            cv,
            scaling_factor=res0.scaling_factor * res1.scaling_factor,
            noise_deg=res0.noise_deg + res1.noise_deg,
        )


@decorator_factory
def extract_cv(cipher: Cipher, index, cryptoContext, append_zeros=False):
    assert index == 0 or index == 1, "index must be 0 or 1"
    if append_zeros:
        if index == 0:
            return cipher.cipher_like(torch.concat([cipher.cv0(), torch.zeros_like(cipher.cv0())], dim=0))
        else:
            return cipher.cipher_like(torch.concat([torch.zeros_like(cipher.cv1()), cipher.cv1()], dim=0))
    else:
        return cipher.cipher_like(cipher.cv[index:index+1])


import numpy as np

MAX_BITS_IN_WORD = 61
MAX_64BIT_VALUE = (1 << 63) - (1 << 9) - 1  # openfhetodo: the var must be renamed


def _fft_special_inv(vals, M, rotGroup, ksiPows):

    def _bit_reverse(vals):
        size = len(vals)
        vals = np.array(vals, dtype=np.complex128)  # 转为 numpy 复数数组
        j = 0
        for i in range(1, size):
            bit = size >> 1
            while j >= bit:
                j -= bit
                bit >>= 1
            j += bit
            if i < j:
                vals[i], vals[j] = vals[j], vals[i]  # 交换复数
        return vals

    vals_size = len(vals)

    # FFT特定的操作
    len_size = vals_size
    while len_size >= 1:
        len_h = len_size >> 1
        len_q = len_size << 2
        gap = M // len_q

        for i in range(0, vals_size, len_size):
            for j in range(len_h):
                idx = (len_q - (rotGroup[j] % len_q)) * gap
                u = vals[i + j] + vals[i + j + len_h]
                v = vals[i + j] - vals[i + j + len_h]
                v *= ksiPows[idx]
                vals[i + j] = u
                vals[i + j + len_h] = v
        len_size >>= 1

    vals = _bit_reverse(vals)

    for i in range(vals_size):
        vals[i] /= vals_size
    return vals


def dump_encode_middle(
    inverse,
    slots,
    scaling_factor,
    cryptocontext,
):
    inverse_complex = np.array([complex(v.real, 0.0) for v in inverse])

    # Resize the inverse to fit the slot size.
    # note that default: slots value should be greater than size of input data list x
    inverse_complex = np.pad(
        inverse_complex,
        pad_width=(0, slots - len(inverse)),
        mode="constant",
        constant_values=complex(0.0, 0.0),
    )
    arr = cryptocontext.encode_params_ksiPows.cpu().numpy()
    complex_arr = arr[0::2] + arr[1::2] * 1j
    inverse_complex = _fft_special_inv(
        inverse_complex,
        cryptocontext.M,
        cryptocontext.encode_params_rotGroup.cpu().numpy(),
        complex_arr,
    )
    logc = 0
    for i in range(slots):
        inverse[i] *= scaling_factor
        if inverse[i].real != 0:
            logci = int(math.ceil(math.log2(abs(inverse[i].real))))
            logc = max(logc, logci)
        if inverse[i].imag != 0:
            logci = int(math.ceil(math.log2(abs(inverse[i].imag))))
            logc = max(logc, logci)

    if logc < 0:
        raise ValueError("Too small scaling factor")

    log_valid = min(logc, MAX_BITS_IN_WORD)
    log_approx = logc - log_valid
    inverse_array = np.array(inverse_complex, dtype=np.complex128).view(np.float64).tolist()
    return inverse_array, log_approx

from .dev_tools.encode_tool import pre_encode

@decorator_factory
def encode(
    x,
    name,
    cur_limbs,
    slots,
    is_ext,
    cryptoContext
):
    if isinstance(x, list) or isinstance(x, np.ndarray):
        unsupported_ = (
            cryptoContext.rescaleTech in {
                "COMPOSITESCALINGMANUAL",
                "COMPOSITESCALINGAUTO",
            }
            and math.ceil(math.log2(math.fabs(cryptoContext.GetScalingFactorReal(cur_limbs))))> 64
        )
        assert not unsupported_, (
            "`Support the case powP > 2^64` in `MakeAuxPlaintext` is not "
            "supported yet."
        )
        if isinstance(x, np.ndarray):
            x = x.tolist()
        middle_value = pre_encode(x, slots, cryptoContext)
    elif isinstance(x, PreEncodeValues):
        assert slots == x.slots
        middle_value = x
    elif isinstance(x, Plaintext):
        return x
    else:
        print(f"Invalid input type: {type(x)}")
        raise ValueError("Invalid input type")


    if cryptoContext.rescaleTech == "FLEXIBLEAUTOEXT":
        scaling_factor = cryptoContext.GetScalingFactorRealBig(cur_limbs)
    else:
        scaling_factor = cryptoContext.GetScalingFactorReal(cur_limbs)

    assert middle_value.max_encoded_value < 1e-20 or math.log2(
        int(middle_value.max_encoded_value * scaling_factor)) < 61, \
            f"Assertion failed: middle_value.max_encoded_value = {middle_value.max_encoded_value}, " \
            f"scaling_factor = {scaling_factor}. " \
            "Either max_encoded_value should be less than 1e-20, or the log2 of the scaled value should be less than 61."

    ev = middle_value.encoded_values
    if isinstance(ev, torch.Tensor):
        # 不改变 dtype/device 时不会复制；需要改变时最小化复制
        ev = ev.to(dtype=torch.float32, device=cryptoContext.device, non_blocking=True)
    else:
        # 不是 Tensor 再构造，避免重复从 Tensor 构造的警告/拷贝
        ev = torch.as_tensor(ev, dtype=torch.float32)  # 先在 CPU
        ev = ev.to(device=cryptoContext.device, non_blocking=True)
    middle_value.encoded_values = ev

    # print("slots: ", slots, "shape", middle_value.encoded_values.shape)
    middle_value.encoded_values = middle_value.encoded_values.reshape(-1, 2 * slots) #TODO workaround, to remove this in the future
    pt_encode = torch.encode(
        input=middle_value.encoded_values,
        N=cryptoContext.N,
        cur_limbs=cur_limbs,
        slots=slots,
        scaling_factor=scaling_factor,
        is_ext=is_ext,
        sizeP=cryptoContext.primes.shape[0] - cryptoContext.L,
        primes=cryptoContext.QplusP_map[cur_limbs],
        max_int_diffs=cryptoContext.QmaxdiffplusPmaxdiff_map[cur_limbs],
        barret_ratio=cryptoContext.QbarretRatioplusPbarretRatio_map[cur_limbs],
        barret_k=cryptoContext.QbarretKplusPbarretK_map[cur_limbs],
        power_of_roots_shoup=cryptoContext.power_of_roots_shoup,
        power_of_roots=cryptoContext.power_of_roots
    )
    # Normalize backend-specific encode outputs to [num_cv, batch, limbs, N].
    if pt_encode.dim() == 2:
        pt_encode = pt_encode.unsqueeze(0).unsqueeze(0)
    elif pt_encode.dim() == 3:
        pt_encode = pt_encode.unsqueeze(1)
    elif pt_encode.dim() != 4:
        raise RuntimeError(f"Unsupported torch.encode output shape: {tuple(pt_encode.shape)}")

    gpufhe_cipher = Plaintext(pt_encode, cur_limbs, scaling_factor, 1, slots, is_ext)
    if cryptoContext.config.PTX_TWIN:
        if isinstance(x, list):
            gpufhe_cipher.ptx_twin = np.array(x + [0] * (slots - len(x)))
        else:
            gpufhe_cipher.ptx_twin = np.array(x.values.tolist() + [0] * (slots - len(x.values.tolist())))
    return gpufhe_cipher


@decorator_factory
def slot_resize(x, slots, cryptoContext):
    assert x.is_ext == False, "slot_resize only support non-ext"

    if x.slots <= slots:
        res = x.deep_copy()
    else:
        mask_name = "slot_conversion_mask_{}to{}".format(x.slots, slots)
        mask = encode(
            cryptoContext.encode_values[mask_name],
            mask_name,
            x.cur_limbs,
            x.slots,
            x.is_ext,
            cryptoContext,
        )
        res = homo_mul_pt_pairwise(x, mask, cryptoContext)
        for i in range(int(math.log2(slots)), int(math.log2(x.slots))):
            res = homo_add(res, homo_rotate(res, 1 << i, cryptoContext), cryptoContext)
    res.slots = slots
    return res


################## FUSED OPS ##################
@decorator_factory################## FUSED OPS ##################
def pairwise_mac(cipher, plaintext, number_ciphers, cryptoContext):
    # assert cipher.cv.shape[1] == plaintext.cv.shape[1]
    # print("cipher size", cipher.cv.shape, "plaintext size", plaintext.cv.shape)
    if cipher.is_ext and (cipher.cur_limbs != plaintext.cur_limbs):
        cv_ = torch.cat([plaintext.cv0()[:, :, :cipher.cur_limbs, :], plaintext.cv0()[:, :, plaintext.cur_limbs:, :]], dim=2)
        tmp_pt = plaintext.cipher_like(cv_)
        plaintext = tmp_pt
    res = torch.batched_pairwise_mac(
        cipher.cv,
        plaintext.cv,
        cryptoContext.QplusP_map[cipher.cur_limbs],
        cryptoContext.QbarretRatioplusPbarretRatio_map[cipher.cur_limbs],
        cryptoContext.QbarretKplusPbarretK_map[cipher.cur_limbs],
        1,
        number_ciphers,
        cipher.cur_limbs + (cryptoContext.K if cipher.is_ext else 0),
        cryptoContext.N
    )
    return cipher.cipher_like(
        res,
        scaling_factor=cipher.scaling_factor * plaintext.scaling_factor,
        noise_deg=cipher.noise_deg + plaintext.noise_deg,
    )

@decorator_factory
def batched_pairwise_mac(cipher, plaintext, number_batches, number_ciphers, cryptoContext):
    # assert cipher.cv.shape[1] == plaintext.cv.shape[1]
    # print("cipher size", cipher.cv.shape, "plaintext size", plaintext.cv.shape)
    if cipher.is_ext and (cipher.cur_limbs != plaintext.cur_limbs):
        cv_ = torch.cat([plaintext.cv0()[:, :, :cipher.cur_limbs, :], plaintext.cv0()[:, :, plaintext.cur_limbs:, :]], dim=2)
        tmp_pt = plaintext.cipher_like(cv_)
        plaintext = tmp_pt
    res = torch.batched_pairwise_mac(
        cipher.cv,
        plaintext.cv,
        cryptoContext.QplusP_map[cipher.cur_limbs],
        cryptoContext.QbarretRatioplusPbarretRatio_map[cipher.cur_limbs],
        cryptoContext.QbarretKplusPbarretK_map[cipher.cur_limbs],
        number_batches,
        number_ciphers,
        cipher.cur_limbs + (cryptoContext.K if cipher.is_ext else 0),
        cryptoContext.N,
    )
    return cipher.cipher_like(
        res,
        scaling_factor=cipher.scaling_factor * plaintext.scaling_factor,
        noise_deg=cipher.noise_deg + plaintext.noise_deg,
    )
@decorator_factory
def homo_cpmul_broadcast_pt(cipher, plaintext, number_ciphers, cryptoContext):
    assert cipher.noise_deg == plaintext.noise_deg, f"noise_deg is not equal, {cipher.noise_deg} != {plaintext.noise_deg}"
    assert cipher.is_ext == plaintext.is_ext, f"is_ext is not equal, {cipher.is_ext} != {plaintext.is_ext}"
    res = torch.cpmul_broadcast_pt(
        cipher.cv,
        plaintext.cv,
        cryptoContext.QplusP_map[cipher.cur_limbs],
        cryptoContext.QmuplusPmu_map[cipher.cur_limbs],
        number_ciphers,
        cipher.cur_limbs + (cryptoContext.K if cipher.is_ext else 0),
        cryptoContext.N
    )
    return cipher.cipher_like(
        res,
        scaling_factor=cipher.scaling_factor * plaintext.scaling_factor,
        noise_deg=cipher.noise_deg + plaintext.noise_deg,
    )
@decorator_factory
def homo_cpmul_broadcast_cipher(cipher, plaintext, number_ciphers, cryptoContext):
    res = torch.cpmul_broadcast_cipher(
        cipher.cv,
        plaintext.cv,
        cryptoContext.QplusP_map[cipher.cur_limbs],
        cryptoContext.QmuplusPmu_map[cipher.cur_limbs],
        number_ciphers,
        cipher.cur_limbs + (cryptoContext.K if cipher.is_ext else 0),
        cryptoContext.N
    )
    return cipher.cipher_like(
        res,
        scaling_factor=cipher.scaling_factor * plaintext.scaling_factor,
        noise_deg=cipher.noise_deg + plaintext.noise_deg,
    )

def merge_ciphers(ciphers):
    cur_limbs = ciphers[0].cur_limbs
    slots = ciphers[0].slots
    scaling_factor = ciphers[0].scaling_factor
    noise_deg = ciphers[0].noise_deg
    is_ext = ciphers[0].is_ext

    cv = []

    for cipher in ciphers:
        assert cipher.cur_limbs == cur_limbs, f"Cipher limbs mismatch: {cipher.cur_limbs} != {cur_limbs}"
        assert cipher.slots == slots, f"Cipher slots mismatch: {cipher.slots} != {slots}"
        assert cipher.scaling_factor == scaling_factor, f"Cipher scaling factor mismatch: {cipher.scaling_factor} != {scaling_factor}"
        assert cipher.noise_deg == noise_deg, f"Cipher noise degree mismatch: {cipher.noise_deg} != {noise_deg}"
        assert cipher.is_ext == is_ext, f"Cipher is_ext mismatch: {cipher.is_ext} != {is_ext}"
        cv.append(cipher.cv)
    cv = torch.concat(cv, dim=1)
    return ciphers[0].cipher_like(
        cv,
        cur_limbs=cur_limbs,
        scaling_factor=scaling_factor,
        noise_deg=noise_deg,
        slots=slots,
        is_ext=is_ext
    )
