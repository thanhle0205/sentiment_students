import time
def trace_log(fc, *args,**kargs):
    start = time.perf_counter()
    print(f"\n========Bắt Đầu chạy {fc.__name__}:===============")
    print(f"Mô Tả: {fc.__doc__}")
    result = fc(*args, **kargs)
    end = time.perf_counter()
    print(f"\nHoàn thành {fc.__name__} trong {end - start:.4f} giây")
    return result
