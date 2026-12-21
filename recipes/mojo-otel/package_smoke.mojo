"""Smoke test for the modular-community package: import the installed
`mojo_otel` mojoc and exercise a small piece of the public SDK surface."""

from mojo_otel.sdk.types import AnyValue, KeyValue


def main() raises:
    var kv = KeyValue("service.name", AnyValue("smoke"))
    if kv.key != "service.name":
        raise Error("KeyValue key mismatch")
    var n = KeyValue("answer", AnyValue(42))
    if n.value.kind != AnyValue.INT or n.value.i != 42:
        raise Error("AnyValue int mismatch")
    print("mojo_otel smoke ok:", kv.key, n.value.i)
