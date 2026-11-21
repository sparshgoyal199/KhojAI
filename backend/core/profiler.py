import functools
import inspect
import time

def measure_cpu(threshold_ms: float = 30.0):
    """Sirf aapke function ka naam aur time print karega agar woh loop block kare"""
    def decorator(func):
        if inspect.iscoroutinefunction(func):
            @functools.wraps(func)
            async def wrapper(*args, **kwargs):
                t0 = time.perf_counter()
                res = await func(*args, **kwargs)
                duration = (time.perf_counter() - t0) * 1000
                if duration > threshold_ms:
                    print(f"⚠️  [CPU-BLOCKING] {func.__qualname__}() took {duration:.1f} ms ({duration/1000:.2f}s)")
                return res
            return wrapper
        else:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                t0 = time.perf_counter()
                res = func(*args, **kwargs)
                duration = (time.perf_counter() - t0) * 1000
                if duration > threshold_ms:
                    print(f"⚠️  [CPU-BLOCKING] {func.__qualname__}() took {duration:.1f} ms ({duration/1000:.2f}s)")
                return res
            return wrapper
    return decorator