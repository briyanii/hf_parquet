import logging
import sys
import time
import signal
from huggingface_hub import HfFileSystem
from pyarrow.parquet import ParquetFile
import queue
import threading
from contextlib import contextmanager

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

class Task:
    def __init__(self, fn, *args, **kwargs):
        self.work_tuple = (fn, args, kwargs)
        self.task_name = fn.__name__
        self.complete = False
    
    def __call__(self):
        if not self.complete:
            t0 = time.time()
            fn, args, kwargs = self.work_tuple
            result = fn(*args, **kwargs) 
            t1 = time.time()
            tt = t1 - t0
            logger.debug(f'{self.task_name} - {tt:.2f}s')
            self.result = result
            self.complete = True

        return self.result

def flag_aware_put(q, item, flag, timeout):
    while not flag.is_set():
        try:
            q.put(item, timeout=timeout)
            break
        except queue.Full:
            continue

def flag_aware_get(q, flag, timeout):
    while not flag.is_set():
        try:
            item = q.get(timeout=timeout)
            return item
        except queue.Empty:
            continue
    return None

def prefetch(iterable, stop_event, n=2):
    timeout = 0.5
    q = queue.Queue(n)
    
    def worker():
        logger.debug('prefetch worker started')
        for item in iterable:
            if stop_event.is_set():
                break
            if isinstance(item, Task):
                item = item()
            flag_aware_put(q, item, stop_event, timeout)
        flag_aware_put(q, None, stop_event, timeout)
        logger.debug('prefetch worker stopped')

    worker_thread = threading.Thread(target=worker, daemon=False)
    worker_thread.start()

    try:
        while not stop_event.is_set():
            item = flag_aware_get(q, stop_event, timeout)
            if item is None:
                break
            yield item
    finally:
        worker_thread.join()

def files_to_parquets(files):
    fs = HfFileSystem()
    for path in files:
        pf = Task(
                ParquetFile, 
                path, pre_buffer=True, memory_map=False, filesystem=fs)
        yield pf

def parquets_to_tables(parquets):
    for pf in parquets:
        n = pf.num_row_groups
        for i in range(n):
            groups = [i]
            table = Task(pf.read_row_groups, groups)
            yield table


def tables_to_items(tables):
    for table in tables:
        pylist = Task(table.to_pylist)()
        for item in pylist:
            yield item

def preprocess_items(items, preprocess_fn):
    for item in items:
        if preprocess_fn:
            item = Task(preprocess_fn, item)()

        yield item 

def filter_files(files, filter_fn):
    for path in files:
        if filter_fn:
            keep = Task(filter_fn, path)()
        else:
            keep = True
        
        if keep:
            yield path

@contextmanager
def load_as_iterable(repo_id, filter_fn=None, sort_fn=None, preprocess_fn=None):
    t0 = time.time()
    glob_pattern = f'datasets/{repo_id}/**/*.parquet'
    fs = HfFileSystem()
    stop_event = threading.Event()    

    def handle_sigint(signum, frame):
        stop_event.set()
        sys.exit(1)
    signal.signal(signal.SIGINT, handle_sigint)

    logger.debug(f'Enumerating parquet files: {glob_pattern}')

    files = fs.glob(glob_pattern)

    files = filter_files(files, filter_fn)

    if sort_fn:
        files = sort_fn(files)

    files = list(files)
    t1 = time.time()

    parquets = files_to_parquets(files)
    parquets = prefetch(parquets, stop_event, n=3)
    tables = parquets_to_tables(parquets)
    tables = prefetch(tables, stop_event, n=3)
    items = tables_to_items(tables)
    items = prefetch(items, stop_event, n=2000)
    items = preprocess_items(items, preprocess_fn)
    
    try:
        yield items

    finally:
        stop_event.set()

