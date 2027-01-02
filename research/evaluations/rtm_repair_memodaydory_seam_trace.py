"""Live CPU tensor storage at eager PyTorch dispatcher boundaries.

This is a logical storage count, not a process peak. It does not see scratch
inside a kernel, libraries' private buffers, allocator caches, Python objects,
or operations on other threads. Tensor inputs, parameters and external
buffers should be prepared before entry. The dispatcher presents both
tensor literals and borrowed NumPy memory as aten.lift_fresh. Both count as
fresh storage here. Aliases are deduplicated by StorageImpl identity, not by
overlapping external addresses. Use for eager, strided CPU inference.
"""

import weakref

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode


def _storages(value):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.layout != torch.strided:
            raise ValueError("Expected strided CPU tensors")
        yield value.untyped_storage()
    elif isinstance(value, torch.UntypedStorage):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _storages(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _storages(item)


class LiveStorage(TorchDispatchMode):
    """Observe result storage without retaining any tensor or storage.

    Each entry starts a new trace. peak is the whole-trace high-water mark,
    span the high-water mark since mark(), and current() samples the live
    byte count. Results surviving exit still count until their final alias
    dies. Storage resizes are sampled on observed outputs, not raw storage
    operations outside the dispatcher. Simultaneous inputs and outputs count.
    """

    def __init__(self):
        super().__init__()
        self._active = False
        self._reset()

    def _reset(self):
        self.peak = self.span = self._bytes = 0
        self._live = {}
        self._pending = set()

    def __enter__(self):
        if self._active:
            raise RuntimeError("Cannot reenter an active storage trace")
        self._reset()
        super().__enter__()
        self._active = True
        return self

    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self._active = False
            self.current()

    def current(self):
        """Return live bytes, including storage held only by a view."""
        # A Python weakref callback can fire before the native storage
        # destructor is done. Verify expiration later, retaining only a
        # native weak pointer. No scan of previously released allocations.
        for key in tuple(self._pending):
            ref, _, size = self._live[key]
            if ref.expired():
                self._bytes -= size
                del self._live[key]
                self._pending.remove(key)
        return self._bytes

    def mark(self):
        """Start a new span at the current live count, without clearing peak."""
        self.span = self.current()

    def _observe(self, storage):
        key = storage._cdata
        size = storage.nbytes()
        entry = self._live.get(key)
        if entry is None:
            pending = self._pending

            def released(_):
                pending.add(key)

            # The callback closes over just the key and set. In particular,
            # it must not capture storage, which would prolong its lifetime.
            ref = StorageWeakRef(storage)
            signal = weakref.ref(storage, released)
            old_size = 0
        else:
            ref, signal, old_size = entry
            if old_size == size:
                return
        self._live[key] = ref, signal, size
        self._bytes += size - old_size

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        # An unseen input belongs to the caller. A result sharing that
        # storage is a view or mutation, not a new allocation. lift_fresh
        # uniquely presents an already assembled tensor as its input.
        incoming = set()
        if func is not torch.ops.aten.lift_fresh.default:
            incoming = {s._cdata for s in _storages((args, kwargs))}
        result = func(*args, **kwargs)
        for storage in _storages(result):
            if storage._cdata not in incoming or storage._cdata in self._live:
                self._observe(storage)
        current = self.current()
        self.peak = max(self.peak, current)
        self.span = max(self.span, current)
        return result
