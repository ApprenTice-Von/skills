from __future__ import annotations


def describe_import_error(module: str, exc: Exception) -> str:
    causes = []
    missing_names: list[str] = []
    current: BaseException | None = exc
    while current is not None:
        missing = current.name if isinstance(current, ModuleNotFoundError) else None
        if missing:
            missing_names.append(missing)
        causes.append(
            f"{type(current).__name__}: {current}"
            + (f"; missing_module={missing}" if missing else "")
        )
        current = current.__cause__
    if "k2" in missing_names:
        category = "optional-module/compatibility"
    elif missing_names:
        category = "required-dependency-missing"
    else:
        category = "import-compatibility"
    packages = {"huggingface_hub": "huggingface-hub"}
    package = packages.get(module.split(".")[0], module.split(".")[0])
    return (
        f"importing={module}; package={package}; category={category}; "
        + " <- ".join(causes)
    )


def probe_statement(modules: tuple[str, ...]) -> str:
    return f"""
import json
import traceback
from importlib import import_module
from scripts.import_compat import describe_import_error
for name in {modules!r}:
    try:
        import_module(name)
        if name == "audio_transcribe_contract":
            from scripts.dependency_policy import verify_contract
            verify_contract()
    except Exception as exc:
        print(json.dumps({{"error": describe_import_error(name, exc)}}))
        traceback.print_exc()
        raise SystemExit(1)
print(json.dumps({{"result": "importable"}}))
"""
