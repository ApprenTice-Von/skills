from typing import Any


def resolved_request(provider: str) -> dict[str, Any]:
    """公共合同只要求来源配置可参与摘要，具体执行策略由生产端验证。"""
    return {
        "provider": provider,
        "provider_identity": {"model": {"repo": "test/model", "revision": "a" * 40}},
        "execution_policy": {"batch_size": 4},
        "alignment_policy": {"ordering": "reconcile_monotonic"},
        "vad_parameters": {},
        "planning_parameters": {"mode": "native-energy"},
        "language_detection": {"engine": "lingua"},
        "text_normalization": {"unicode_normalization": "NFKC"},
    }
