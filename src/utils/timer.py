from time import time
from src.utils.logger import get_logger

logger = get_logger()


def time_it(func):
    def wrapper(*args, **kwargs):
        start = time()
        result = func(*args, **kwargs)
        end = time()
        logger.info(f"{func.__name__} took {round(end - start, 2)} sec")
        return result

    return wrapper
