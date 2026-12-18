"""本地音频按 16 kHz 单声道解码，与基线保持相同的 PCM 精度。"""

from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def decode_audio(path: Path) -> np.ndarray:
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    pcm = bytearray()
    with av.open(str(path), metadata_errors="ignore") as container:
        if not container.streams.audio:
            raise ValueError("Input contains no audio stream.")
        for frame in container.decode(audio=0):
            frame.pts = None
            for output in resampler.resample(frame):
                pcm.extend(output.to_ndarray().tobytes())
        for output in resampler.resample(None):
            pcm.extend(output.to_ndarray().tobytes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
