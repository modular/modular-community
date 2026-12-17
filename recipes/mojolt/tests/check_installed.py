import os
from pathlib import Path
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
PREFIX = Path(os.environ["PREFIX"])
MOJO = PREFIX / "bin/mojo"
BUILD = WORKSPACE / "build"


def test_environment() -> dict[str, str]:
    """Исключает исходные пути и настройки компиляторов из тестового окружения."""
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.startswith(("MOJO_", "MODULAR_MOJO_", "MOJOLT_")):
            environment.pop(name)
    for name in (
        "MOJO",
        "MOJOFLAGS",
        "PYTHONPATH",
        "PYTHONHOME",
        "CC",
        "AR",
        "CFLAGS",
        "CPPFLAGS",
        "LDFLAGS",
        "LIBRARY_PATH",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "LD_RUN_PATH",
        "CPATH",
        "C_INCLUDE_PATH",
        "CPLUS_INCLUDE_PATH",
    ):
        environment.pop(name, None)
    environment["CONDA_PREFIX"] = str(PREFIX)
    environment["MOJOLT_BUILD_DIR"] = str(BUILD)
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def run(command: list[str], environment: dict[str, str]) -> None:
    """Выполняет команду с ограничением времени и проверяет код завершения."""
    subprocess.run(command, cwd=WORKSPACE, env=environment, check=True, timeout=180)


def compile_consumer(
    source: Path, target: Path, native: Path, environment: dict[str, str]
) -> None:
    """Компилирует приложение с установленным пакетом и явной компоновкой."""
    run(
        [str(MOJO), "build", str(source), "-Xlinker", str(native), "-o", str(target)],
        environment,
    )


def test_native_inputs(environment: dict[str, str]) -> None:
    """Проверяет импорт и символы с объектным файлом и статическим архивом."""
    for name, native in (
        ("object", PREFIX / "lib/mojolt/transport.o"),
        ("static", PREFIX / "lib/libmojolt_native.a"),
    ):
        target = BUILD / f"native-{name}"
        compile_consumer(
            WORKSPACE / "tests/native_smoke.mojo", target, native, environment
        )
        run([str(target)], environment)


def build_fixtures(environment: dict[str, str]) -> None:
    """Собирает существующие тестовые приложения без исходников библиотеки."""
    sys.path.insert(0, str(WORKSPACE / "scripts"))
    from build import TARGETS, TEST_TARGETS

    for name in TEST_TARGETS:
        compile_consumer(
            WORKSPACE / TARGETS[name],
            BUILD / name,
            PREFIX / "lib/mojolt/transport.o",
            environment,
        )
        print(f"Built installed consumer {name}", flush=True)


def main() -> None:
    """Проверяет установленную библиотеку полным набором регрессионных тестов."""
    if (WORKSPACE / "src").exists() or (BUILD / "source").exists():
        raise RuntimeError("Installed tests must not contain library sources")
    environment = test_environment()
    version = subprocess.check_output(
        [str(MOJO), "--version"], env=environment, text=True
    )
    if not version.startswith("Mojo 1.2.0 "):
        raise RuntimeError(f"Expected Mojo 1.2.0, got {version}")
    BUILD.mkdir(exist_ok=True)
    test_native_inputs(environment)
    build_fixtures(environment)
    run([sys.executable, "scripts/test.py", "--no-build"], environment)


if __name__ == "__main__":
    main()
