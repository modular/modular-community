"""Проверяет установленные символы транспорта, потоков, мьютексов и уведомлений."""
from std.testing import assert_true
from mojolt.websockets.transport import now_ms
from mojolt.websockets.treading.thread import available_cpus
from mojolt.websockets.treading.mutex import Mutex
from mojolt.websockets.treading.notification import Notification


def main() raises:
    assert_true(now_ms() > 0)
    assert_true(len(available_cpus()) > 0)
    var mutex = Mutex()
    mutex.acquire()
    mutex.release()
    var notification = Notification()
    notification.signal()
    notification.wait(1000)
    print("installed imports and native symbols ok")
