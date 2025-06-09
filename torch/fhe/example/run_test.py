import sys, os, time
import numpy as np

sys.path.append("/".join(os.getcwd().split("/")[:-3]))
sys.path.append("/".join(os.getcwd().split("/")[:-2]))
import torch
import torch.fhe.bootstrapping as BS
import torch.fhe.utils as utils

DATA_DIR = os.environ["DATA_DIR"]

maxLevelsRemaining = 11
logBsSlots_list = [14]
logN = 16
dnum = 3
dcrtBits = 56
firstMod = 60
levelBudget_list = [[4, 4]]
rescaleTech = "FIXEDMANUAL"  # "FLEXIBLEAUTO" # "FIXEDMANUAL" # "FIXEDAUTO"
path = DATA_DIR
secretKeyDist = "SPARSE_TERNARY"  # "SPARSE_TERNARY"  "UNIFORM_TERNARY"
device = "cuda"  # "cuda" # "cpu"
compare = True

if compare == True:
    config = torch.fhe.config.Config(AUTO_LOAD_KEYS=True, COMPARE_WITH_OPENFHE=compare, AUTO_SYNC=False, CHECK_CIPHER=False)

    cryptoContext, openfhe_context, openfhe_boot_contexts = utils.try_load_context(
        int(maxLevelsRemaining),
        [2],
        logBsSlots_list,
        int(logN),
        int(dnum),
        int(dcrtBits),
        int(firstMod),
        levelBudget_list,
        secretKeyDist,
        rescaleTech,
        device=device,
        save_dir=path,
        config=config,
    )

    logBsSlots = logBsSlots_list[0]

    print(cryptoContext.BsContext_map[str(logBsSlots)].items())

    # for key,_ in cryptoContext.encode_values.items():
    #     print("Encode value for {}".format(key))

    # Test the correctness of the bootstrapping
    values = [
        0.111111,
        0.222222,
        0.333333,
        0.444444,
        0.555555,
        0.666666,
        0.777777,
        0.888888,
    ]
    # x = np.array([values[i % len(values)] for i in range((1 << logBsSlots))])
    x = [values[i % len(values)] for i in range((1 << logBsSlots))]
    cipher, cipher_openfhe = openfhe_context.encrypt(
        x, device, 1, openfhe_context.depth - 1, (1 << logBsSlots)
    )  # specify the slots value explicitly

    # cipher.cv = torch.concat([cipher.cv, cipher.cv], dim=1)

    # result = BS.eval_bootstrap(
    #     cipher, cryptoContext.L, logBsSlots, levelBudget_list[0], cryptoContext
    # )
    print("=========================")
    start_time = time.time()
    for _ in range(100):
        result = BS.eval_bootstrap(
            cipher, cryptoContext.L, logBsSlots, levelBudget_list[0], cryptoContext
        )
    print("Time taken for bootstrapping:", time.time() - start_time)
    openfhe_boot_context = openfhe_boot_contexts[str(logBsSlots)]
    openfhe_result = openfhe_boot_context.cc.EvalBootstrap(cipher_openfhe)
    data = np.array(openfhe_result.GetVectorOfData(), dtype=np.uint64)

    # clear_result = openfhe_context.decrypt(result)  # decrypt by cc with different slots value should be fine
    # clear_result = clear_result.cpu().numpy().reshape(-1)
    # print("HE decryption result: ", clear_result[:10])

    result1 = result.deep_copy()
    result2 = result.deep_copy()
    result1.cv = result1.cv[:, 0:1, :, :]
    result2.cv = result2.cv[:, 1:2, :, :]
    is_equal1 = utils.compare_gpufhe_ct_with_openfhe(result1, openfhe_result)
    # is_equal2 = utils.compare_gpufhe_ct_with_openfhe(result2, openfhe_result)
    if is_equal1:
        print("Test1 passed!")
    else:
        print("Test1 failed!")
        print("result", result1.cv[0, 0].cpu().numpy()[0][:10])
        print("data", data.reshape(-1)[:10])

    # if is_equal2:
    #     print("Test2 passed!")
    # else:
    #     print("Test2 failed!")
    #     print("result", result2.cv[0, 0].cpu().numpy()[0][:10])
    #     print("data", data.reshape(-1)[:10])
else:

    config = torch.fhe.config.Config(AUTO_LOAD_KEYS=True, COMPARE_WITH_OPENFHE=compare)

    cryptoContext, openfhe_context = utils.try_load_context(
        int(maxLevelsRemaining),
        [],
        logBsSlots_list,
        int(logN),
        int(dnum),
        int(dcrtBits),
        int(firstMod),
        levelBudget_list,
        secretKeyDist,
        rescaleTech,
        save_dir=path,
        config=config,
    )

    logBsSlots = logBsSlots_list[0]

    # Test the correctness of the bootstrapping
    values = [
        0.111111,
        0.222222,
        0.333333,
        0.444444,
        0.555555,
        0.666666,
        0.777777,
        0.888888,
    ]
    x = np.array([values[i % len(values)] for i in range((1 << logBsSlots))])
    x = torch.tensor(x, device="cuda")
    cipher = openfhe_context.encrypt(
        x, 1, openfhe_context.depth - 1, (1 << logBsSlots)
    )  # specify the slots value explicitly


    start_time = time.time()
    result = BS.eval_bootstrap(
        cipher, cryptoContext.L, logBsSlots, levelBudget_list[0], cryptoContext
    )
    print("Time taken for bootstrapping:", time.time() - start_time)

    clear_result = openfhe_context.decrypt(result)  # decrypt by cc with different slots value should be fine
    clear_result = clear_result.cpu().numpy().reshape(-1)
    print("HE decryption result: ", clear_result[:10])
