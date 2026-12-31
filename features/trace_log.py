import inspect
import logging
import sys
import time

logger = logging.getLogger("trace")
logger.setLevel(logging.INFO)
logger.propagate = False  # tránh in trùng với root logger

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s │ %(message)s", "%H:%M:%S"))
    logger.addHandler(handler)


def _color(text, code):
    """Chỉ tô màu khi in ra terminal, không làm bẩn file log."""
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text


def _format_time(seconds):
    if seconds < 1:
        return f"{seconds * 1000:.1f} ms"
    if seconds < 60:
        return f"{seconds:.2f} s"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def trace_log(fc, /, *args, **kwargs):
    """Chạy hàm fc, ghi log trạng thái và thời gian thực thi."""
    name = fc.__name__
    doc = inspect.getdoc(fc)
    desc = f" · {doc.splitlines()[0]}" if doc else ""

    logger.info(f"{_color('▶ START', '36')}  {name}{desc}")
    start = time.perf_counter()

    try:
        result = fc(*args, **kwargs)
    except BaseException as e:  # bắt cả Ctrl+C
        elapsed = _format_time(time.perf_counter() - start)
        logger.info(f"{_color('✘ FAIL ', '31')}  {name} · {elapsed} · {type(e).__name__}")
        raise

    elapsed = _format_time(time.perf_counter() - start)
    logger.info(f"{_color('✔ DONE ', '32')}  {name} · {elapsed}")
    return result