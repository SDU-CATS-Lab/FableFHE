import functools
from ..compiler.compiler import frontend
from .debug_tool import *
from .encode_tool import save_middle_encode, save_end_encode
from ..utils import call_counter, profile_python_function, key_counter_detailed, encode_counter_detailed

def decorator_factory(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        cryptoContext = args[-1]
        if func.__name__ == "homo_bootstrap":
            cryptoContext.inBS = True
        if cryptoContext.inBS:
            config = cryptoContext.config
            func1 = func
            decorators = []
            if func.__name__ == "homo_rotate" or func.__name__ == "eval_fast_rotate" or func.__name__ == "eval_fast_rotate_and_add_batch":
                if config.COUNT_KEYS_DETAILED:
                    decorators.append(key_counter_detailed)
            for dec in decorators:
                func1 = dec(func1)
            result = func1(*args, **kwargs)

        else: # not in BS
            config = cryptoContext.config
            func1 = func
            decorators = []
            if config.COUNT_OPS:
                decorators.append(call_counter)
            if config.TIME_OPS:
                decorators.append(profile_python_function)
            if config.AUTO_SYNC:
                decorators.append(auto_sync)
            if config.PTX_TWIN:
                decorators.append(plaintext_twin)
            if config.COMPILER:
                decorators.append(frontend)
            if config.CHECK_CIPHER:
                decorators.append(check_meta_equal)
            if config.SAVE_MIDDLE:
                decorators.append(save_middle_encode)
            if config.SAVE_END:
                decorators.append(save_end_encode)
            if func.__name__ == "homo_rotate" or func.__name__ == "eval_fast_rotate" or func.__name__ == "eval_fast_rotate_and_add_batch":
                if config.COUNT_KEYS_DETAILED:
                    decorators.append(key_counter_detailed)
            if func.__name__ == "encode":
                if config.COUNT_ENCODE_DETAILED:
                    decorators.append(encode_counter_detailed)
            for dec in decorators:
                func1 = dec(func1)
            result = func1(*args, **kwargs)
        if func.__name__ == "homo_bootstrap":
            cryptoContext.inBS = False
        return result

    return wrapper
