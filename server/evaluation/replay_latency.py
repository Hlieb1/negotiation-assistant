import argparse
import asyncio
import base64
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import websockets

SERVER_DIR = Path(__file__).resolve().parent.parent
RATE = 16000
FRAME = 480


def speech_end(audio: np.ndarray, drop_db: float = 25.0) -> int:
    frames = audio[:len(audio) // FRAME * FRAME].reshape(-1, FRAME)
    levels = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-10)
    return int((np.flatnonzero(levels > levels.max() - drop_db)[-1] + 1) * FRAME)


def build_track(files: list[Path], gap_s: float) -> tuple[np.ndarray, list[float]]:
    rng = np.random.default_rng(0)
    parts, ends, position = [], [], 0
    for path in files:
        audio, rate = sf.read(path, dtype="float32")
        if rate != RATE:
            raise ValueError(f"{path}: expected {RATE} Hz")
        end = speech_end(audio)
        silence = rng.normal(0, 1e-4, int(gap_s * RATE)).astype(np.float32)
        ends.append((position + end) / RATE)
        parts += [audio[:end], silence]
        position += end + len(silence)
    return np.concatenate(parts), ends


async def replay(url: str, track: np.ndarray, mode: str, chunk_s: float) -> tuple[float, list[dict]]:
    pcm = (np.clip(track, -1, 1) * 32767).astype("<i2")
    size = int(chunk_s * RATE)
    hints: list[dict] = []
    async with websockets.connect(url, max_size=None) as ws:
        await ws.send(json.dumps({"type": "session", "action": "start", "mode": mode,
                                  "context": "Обговорення умов договору і ціни."}))

        async def receive() -> None:
            async for raw in ws:
                message = json.loads(raw)
                if message["type"] == "hint":
                    hints.append({**message, "received": time.time()})

        receiver = asyncio.create_task(receive())
        started = time.time()
        for i in range(0, len(pcm), size):
            await asyncio.sleep(max(0.0, started + (i + size) / RATE - time.time()))
            await ws.send(json.dumps({
                "type": "audio_chunk", "ts": round((started + i / RATE) * 1000), "sample_rate": RATE,
                "pcm16_b64": base64.b64encode(pcm[i:i + size].tobytes()).decode(),
            }))
        await asyncio.sleep(5)
        await ws.send(json.dumps({"type": "session", "action": "stop"}))
        await asyncio.sleep(0.5)
        receiver.cancel()
    return started, hints


def match(started: float, ends: list[float], hints: list[dict], gap_s: float) -> pd.DataFrame:
    rows = []
    for index, end in enumerate(ends):
        row = {"phrase": index}
        for hint in hints:
            delay = hint["received"] - started - end
            stage = hint.get("stage", "final")
            if hint.get("trigger") == "speech" and 0 < delay < gap_s and f"{stage}_s" not in row:
                row[f"{stage}_s"] = round(delay, 2)
                row["heard"] = hint["heard"]
                if stage == "final":
                    row["reply"] = hint["reply"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Затримка від кінця фрази до підказки: записи програються серверу в реальному часі")
    parser.add_argument("recording", type=Path, help="папка з WAV 16 кГц")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    parser.add_argument("--modes", nargs="+", default=["hybrid"])
    parser.add_argument("--chunk-s", type=float, default=0.5)
    parser.add_argument("--phrases", type=int, default=8)
    parser.add_argument("--gap-s", type=float, default=5.0)
    args = parser.parse_args()

    files = sorted(args.recording.glob("*.wav"))[:args.phrases]
    track, ends = build_track(files, args.gap_s)
    out_dir = SERVER_DIR / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        started, hints = asyncio.run(replay(args.url, track, mode, args.chunk_s))
        result = match(started, ends, hints, args.gap_s)
        if "heard" not in result:
            result["heard"] = None
        stages = [c for c in ("draft_s", "final_s") if c in result]
        print(f"\n{mode}, фрагменти {args.chunk_s} с, фраз {len(files)}, підказок {len(hints)}")
        print(result.to_string(index=False, max_colwidth=60))
        for column in stages:
            values = result[column].dropna()
            print(f"{column}: медіана {values.median():.2f}, мін {values.min():.2f}, макс {values.max():.2f}, "
                  f"є для {len(values)} з {len(files)}")
        result.to_csv(out_dir / f"latency_{mode}_{args.chunk_s:g}s_{datetime.now():%Y%m%d_%H%M%S}.csv",
                      index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
