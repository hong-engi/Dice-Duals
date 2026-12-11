"""Gemini가 만든 큰 타일 원본을 게임용 80×80 픽셀 타일로 맞춘다.

- 원본(art-source/board-tiles/sources/<id>.png)은 건드리지 않는다. 결과는 images/board_px/tiles/<id>.png.
- 칸마다(원본 크기 / 80) 가운데 영역에서 가장 많이 나온 색을 고르고, 팔레트에서 가장 가까운 색으로 맞춘다.
- 팔레트와 많이 다른 색이 많으면 경고한다 (그럴 땐 다시 생성하는 편이 낫다).

사용법:
  python tools/pixelize.py                 # sources 안의 모든 타일
  python tools/pixelize.py tile-rest tile-trap
  python tools/pixelize.py --size 80 --preview   # 4배 확대 미리보기도 저장
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "art-source" / "board-tiles"
OUT = ROOT / "images" / "board_px" / "tiles"

# docs/board-pixel-redesign.md 3.2 팔레트 (20색)
PALETTE = [
    "#1A1420", "#3B2D3A", "#6B4E3D", "#9C7350", "#C9A26B", "#5A5F6E", "#8A8F9C", "#C3C7CF", "#4A2F3F", "#7A4A5C",
    "#3E7A4A", "#7FC06A", "#B8433F", "#E8795A", "#6A3F8F", "#B07AD6", "#3F6FB0", "#8FD0F0", "#E8C34A", "#F4ECD8",
]
RGB = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in PALETTE]
FAR = 60 ** 2  # 이보다 멀면 "팔레트 밖 색"으로 센다


def nearest(rgb: tuple[int, int, int]) -> tuple[tuple[int, int, int], int]:
    best = min(RGB, key=lambda p: sum((a - b) ** 2 for a, b in zip(rgb, p)))
    return best, sum((a - b) ** 2 for a, b in zip(rgb, best))


def pixelize(src: Path, size: int) -> tuple[Image.Image, float]:
    im = Image.open(src).convert("RGBA")
    w, h = im.size
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    far = total = 0
    cw, ch = w / size, h / size
    for y in range(size):
        for x in range(size):
            # 블록 가장자리의 번짐을 피하려고 가운데 절반만 본다.
            x0, y0 = int((x + 0.25) * cw), int((y + 0.25) * ch)
            x1, y1 = max(x0 + 1, int((x + 0.75) * cw)), max(y0 + 1, int((y + 0.75) * ch))
            cell = im.crop((x0, y0, x1, y1))
            counts = Counter(getattr(cell, "get_flattened_data", cell.getdata)())
            color, _ = counts.most_common(1)[0]
            if color[3] < 128:
                continue
            snapped, dist = nearest(color[:3])
            total += 1
            far += dist > FAR
            out.putpixel((x, y), (*snapped, 255))
    return out, (far / total if total else 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="처리할 타일 id (기본: sources 안의 전부)")
    ap.add_argument("--size", type=int, default=80)
    ap.add_argument("--preview", action="store_true", help="4배 확대 미리보기를 previews/에 저장")
    args = ap.parse_args()

    manifest = {m["id"]: m for m in json.loads((PLAN / "manifest.json").read_text(encoding="utf-8"))}
    ids = args.ids or sorted(p.stem for p in (PLAN / "sources").glob("*.png"))
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for tid in ids:
        src = PLAN / "sources" / f"{tid}.png"
        if not src.exists():
            print(f"[없음] {tid}: 원본이 아직 없습니다")
            bad += 1
            continue
        size = int(manifest.get(tid, {}).get("frame_size", [args.size])[0])
        tile, far_ratio = pixelize(src, size)
        tile.save(OUT / f"{tid}.png")
        if args.preview:
            (OUT.parent / "previews").mkdir(exist_ok=True)
            tile.resize((size * 4, size * 4), Image.NEAREST).save(OUT.parent / "previews" / f"{tid}.png")
        note = "  ← 팔레트 밖 색이 많음, 다시 생성 권장" if far_ratio > 0.15 else ""
        print(f"[완료] {tid}: {size}×{size}, 팔레트 밖 {far_ratio:.0%}{note}")
        bad += far_ratio > 0.15
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
