from std.testing import assert_true, assert_equal
from std.collections import ImmSpan, List
from filelock_mojo import (
    FileLock,
    ReadWriteLock,
    LockErrorKind,
    region_lock,
    atomic_write_bytes,
    locked_read_bytes,
    MappedFile,
)


def main() raises:
    var owner = FileLock("installed-package.lock", timeout=0)
    var rival = FileLock("installed-package.lock", timeout=0)
    with owner.hold():
        assert_true(owner.is_locked())
        assert_true(not rival.try_acquire())
    assert_true(rival.try_acquire())
    rival.release()
    var reader = FileLock("read.lock", timeout=0, mode=.shared)
    with reader.hold():
        pass
    var rw = ReadWriteLock("readwrite.lock", timeout=0)
    with rw.read():
        pass
    with rw.write():
        pass
    var rejected = False
    try:
        rw.release()
    except e:
        rejected = e.kind == LockErrorKind.not_held
    assert_true(rejected)
    var attempted = owner.try_hold()
    assert_true(Bool(attempted))
    with attempted.take():
        assert_true(owner.lock_count() == 1)
    assert_true(not owner.is_locked())
    var first = region_lock("ranges.lock", 0, 16)
    var second = region_lock("ranges.lock", 16, 16)
    var overlap = region_lock("ranges.lock", 8, 16)
    assert_true(first.try_acquire() and second.try_acquire())
    assert_true(not overlap.try_acquire())
    first.release()
    second.release()
    var data: List[UInt8] = [0, 255, 128]
    atomic_write_bytes("data.bin", ImmSpan(data), durable=True)
    assert_equal(locked_read_bytes("data.bin", 3), data)
    var mapped = MappedFile("data.bin", 3)
    assert_equal(mapped.view()[1], UInt8(255))
    print("PASS: installed filelock_mojo")
