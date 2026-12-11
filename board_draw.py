"""보드 화면용 그리기 도우미 (이미지, 글꼴, 패널, 버튼)."""
import random
from pathlib import Path

import pygame as pg

# Theme
BG_TOP = (34, 24, 17)
BG_BOTTOM = (18, 12, 9)
PANEL = (28, 23, 19)
PANEL_EDGE = (134, 98, 58)
WHITE = (244, 236, 221)
MUTED = (205, 182, 146)
BAR_BG = (91, 77, 60)
BAR_FILL = (204, 152, 78)
BUTTON = (125, 90, 56)
BUTTON_HOVER = (147, 107, 66)
BUTTON_PRESS = (105, 75, 46)
BUTTON_EDGE = (216, 176, 124)
BLACK = (12, 16, 24)

AURA_TEXTURE_PATH = Path("images/text_effects/aura1.png")
AURA_DOWNSCALE = 0.28
_AURA_TEXTURE_CACHE: pg.Surface | None = None
_AURA_PATCH_CACHE: dict[tuple[int, int], pg.Surface] = {}
_AURA_RUN_VARIANT_SEED = random.randrange(1 << 30)


def load_scaled_image(path: Path, size: tuple[int, int], fallback_color: tuple[int, int, int]) -> pg.Surface:
    try:
        img = pg.image.load(str(path)).convert_alpha()
        return pg.transform.smoothscale(img, size)
    except Exception:
        surf = pg.Surface(size, pg.SRCALPHA)
        surf.fill((*fallback_color, 255))
        pg.draw.rect(surf, (230, 236, 244), surf.get_rect(), width=3, border_radius=12)
        return surf


def load_aura_texture() -> pg.Surface | None:
    global _AURA_TEXTURE_CACHE
    if _AURA_TEXTURE_CACHE is not None:
        return _AURA_TEXTURE_CACHE
    if not AURA_TEXTURE_PATH.exists():
        return None
    _AURA_TEXTURE_CACHE = pg.image.load(str(AURA_TEXTURE_PATH)).convert_alpha()
    return _AURA_TEXTURE_CACHE


def get_run_variant_aura_patch(w: int, h: int) -> pg.Surface | None:
    key = (w, h)
    cached = _AURA_PATCH_CACHE.get(key)
    if cached is not None:
        return cached.copy()

    texture = load_aura_texture()
    if texture is None:
        return None

    tw, th = texture.get_size()
    small_w = max(1, int(round(tw * AURA_DOWNSCALE)))
    small_h = max(1, int(round(th * AURA_DOWNSCALE)))
    small = pg.transform.smoothscale(texture, (small_w, small_h))

    tile_cols = max(2, (w // max(1, small_w)) + 3)
    tile_rows = max(2, (h // max(1, small_h)) + 3)
    tiled = pg.Surface((small_w * tile_cols, small_h * tile_rows), pg.SRCALPHA)
    for ty in range(tile_rows):
        for tx in range(tile_cols):
            tiled.blit(small, (tx * small_w, ty * small_h))

    seed = _AURA_RUN_VARIANT_SEED ^ (w * 92821) ^ (h * 68917) ^ 0xA47C
    rng = random.Random(seed)
    max_x = max(0, tiled.get_width() - w)
    max_y = max(0, tiled.get_height() - h)
    ox = rng.randint(0, max_x) if max_x > 0 else 0
    oy = rng.randint(0, max_y) if max_y > 0 else 0
    patch = tiled.subsurface(pg.Rect(ox, oy, w, h)).copy()
    _AURA_PATCH_CACHE[key] = patch
    return patch.copy()


def render_aura_counter_text(text: str, font: pg.font.Font) -> pg.Surface | None:
    mask = font.render(text, True, (255, 255, 255)).convert_alpha()
    bounds = mask.get_bounding_rect(min_alpha=1)
    if bounds.w <= 0 or bounds.h <= 0:
        return None
    mask = mask.subsurface(bounds).copy()
    w, h = mask.get_size()

    patch = get_run_variant_aura_patch(w, h)
    if patch is None:
        patch = pg.Surface((w, h), pg.SRCALPHA)
        patch.fill((255, 145, 96, 255))

    patch.blit(mask, (0, 0), special_flags=pg.BLEND_RGBA_MULT)
    return patch


def load_font(size: int, family: str) -> pg.font.Font:
    font_map = {
        "keriskedu_bold": Path("fonts/KERISKEDU_B.ttf"),
        "keriskedu_regular": Path("fonts/KERISKEDU_R.ttf"),
        "katuri": Path("fonts/Katuri.ttf"),
    }
    path = font_map.get(family)
    if path is not None and path.exists():
        return pg.font.Font(str(path), size)
    return pg.font.SysFont("arial", size)


def draw_gradient(screen: pg.Surface, width: int, height: int) -> None:
    top = pg.Color(*BG_TOP)
    bottom = pg.Color(*BG_BOTTOM)
    for y in range(height):
        t = y / max(1, height - 1)
        c = top.lerp(bottom, t)
        pg.draw.line(screen, c, (0, y), (width, y))


def draw_rounded_panel(screen: pg.Surface, rect: pg.Rect, fill: tuple[int, int, int], edge: tuple[int, int, int], radius: int = 16) -> None:
    pg.draw.rect(screen, fill, rect, border_radius=radius)
    pg.draw.rect(screen, edge, rect, width=2, border_radius=radius)


def blit_rounded_image(screen: pg.Surface, image: pg.Surface, rect: pg.Rect, radius: int) -> None:
    clipped = pg.Surface((rect.w, rect.h), pg.SRCALPHA)
    clipped.blit(image, (0, 0))

    mask = pg.Surface((rect.w, rect.h), pg.SRCALPHA)
    mask.fill((255, 255, 255, 0))
    pg.draw.rect(mask, (255, 255, 255, 255), mask.get_rect(), border_radius=radius)
    clipped.blit(mask, (0, 0), special_flags=pg.BLEND_RGBA_MULT)

    screen.blit(clipped, rect.topleft)


def draw_button(
    screen: pg.Surface,
    rect: pg.Rect,
    text: str,
    font: pg.font.Font,
    hovered: bool,
    pressed: bool,
    disabled: bool = False,
) -> None:
    if disabled:
        color = (74, 62, 48)
        edge = (132, 108, 76)
        txt_color = (188, 168, 139)
    else:
        color = BUTTON_PRESS if pressed else (BUTTON_HOVER if hovered else BUTTON)
        edge = BUTTON_EDGE
        txt_color = WHITE
    draw_rounded_panel(screen, rect, color, edge, radius=14)
    txt = font.render(text, True, txt_color)
    txt_rect = txt.get_rect(center=rect.center)
    screen.blit(txt, txt_rect)
