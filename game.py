import argparse
import json
import math
import random
import re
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
LAST_ROLL_RESULT: dict[str, int | bool] | None = None
ROLL_HISTORY: list[dict[str, int | bool]] = []
ANIMATION_SPEED = 0.7
FAST_ANIMATION_SPEED = 120.0

# 원본(1050x1050) 보드 좌표: 시작칸 -> 마지막칸, 마지막 다음은 시작칸으로 순환
BOARD_SOURCE_SIZE = (1050, 1050)
BOARD_PATH_ORIGINAL: list[tuple[int, int]] = [
    (99, 960),
    (255, 953),
    (391, 961),
    (541, 950),
    (677, 934),
    (814, 946),
    (963, 962),
    (954, 806),
    (956, 663),
    (953, 520),
    (953, 391),
    (952, 255),
    (960, 103),
    (799, 98),
    (657, 98),
    (508, 97),
    (361, 106),
    (236, 107),
    (93, 111),
    (98, 254),
    (97, 388),
    (95, 517),
    (94, 660),
    (98, 788),
]

# 원본(1050x1050) 지름길 좌표 (현재는 렌더/이동 예약 데이터)
SHORTCUT_PATHS_ORIGINAL: list[list[tuple[int, int]]] = [
    # p4 => p16
    [(541, 950), (524, 797), (513, 654), (543, 506), (542, 361), (523, 224), (508, 97)],
    # p10 => p22
    [(953, 520), (826, 508), (683, 507), (543, 506), (383, 487), (237, 506), (95, 517)],
]
# 적 내부 루프는 제거됨
INNER_PATH_ORIGINAL: list[tuple[int, int]] = []

# (플레이어 보드 1~24) <=> (적 보드 1~16) meet 칸 매핑 (1-based)
MEET_PAIRS_1B: list[tuple[int, int]] = [
    (2, 1), (3, 2), (4, 3), (5, 4), (6, 5),
    (8, 5), (9, 6), (10, 7), (11, 8), (12, 9),
    (14, 9), (15, 10), (16, 11), (17, 12), (18, 13),
    (20, 13), (21, 14), (22, 15), (23, 16), (24, 1),
]
MEET_PAIRS_0B: set[tuple[int, int]] = {(p - 1, b - 1) for p, b in MEET_PAIRS_1B}
ABILITY_STUN_CELL_1B = 0
ABILITY_ADD_BLUE_CELL_1B = 0
ABILITY_BARRICADE_CELL_1B = 9
ABILITY_T2_ENHANCE_CELL_1B = 0
ABILITY_REMOVE_CELL_1B = 0
LAW_CELL_1B = 16
SAVED_DRINK_DEPOSIT_CELL_1B = 10
SAVED_DRINK_PAYOUT_CELL_1B = 13
TEMP_EFFECT_DURATION_TURNS = 5
TEMP_EFFECT_DOUBLE_CELL_1B = 19
TEMP_EFFECT_SPLASH_CELL_1B = 3
TEMP_EFFECT_NYANG_CELL_1B = 21
ISLAND_CELL_1B = 7
COMBAT_START_HAND = 4.0
COMBAT_PRE_GAME_ENHANCE_ROLLS = 0
COMBAT_MEET_ENHANCE_ROLLS = 0
COMBAT_ENHANCE_ROLLS_PER_KILL = 0
COMBAT_T2_PLUS_TIER = 2
COMBAT_MAX_ENCOUNTER_ENEMIES = 8
STUN_SPIN_CYCLE_MS = 4500.0
STUN_HAMMER_SWING_BASE_MS = 120
STUN_HAMMER_HIT_HOLD_BASE_MS = 240
BARRICADE_BOUNCE_BASE_MS = 280
BARRICADE_BOUNCE_REACH_T = 0.58
HAMMER_HITTING_IMAGE_PATH = Path("images/effects/hammer_hitting.png")
HAMMER_HIT_IMAGE_PATH = Path("images/effects/hammer_hit.png")
UNIT_ARROW_IMAGE_PATH = Path("images/effects/unit_arrow.png")
HAMMER_REF_SIZE = (1536.0, 1024.0)
HAMMER_IMPACT_CENTER_REF = (296.0, 778.0)
HAMMER_PIVOT_REF = (1236.0, 473.0)
HAMMER_IMPACT_WIDTH_REF = 450.0
HAMMER_SWING_START_DEG = 60.0
HAMMER_DEBUG_OVERLAY = True
MARKER_REF_BOARD_SIZE = 700.0
T2_MARKER_CENTER_REF = (683.0, 94.0)
T2_MARKER_RADIUS_REF = 11.0
COMBAT_PLAYER_PROFILE: dict[str, float | str] = {
    "unit_id": "Player",
    "unit_key": "Player",
    "name": "플레이어",
    "max_hp": 500.0,
    "attack": 100.0,
    "armor": 50.0,
    "shield_power": 30.0,
}
COMBAT_UNIT_ARCHETYPES: dict[str, dict[str, float | str]] = {
    "Wolf": {"name": "늑대", "max_hp": 200.0, "attack": 70.0, "armor": 50.0},
    "Archer": {"name": "궁수", "max_hp": 150.0, "attack": 100.0, "armor": 30.0},
    "Mage": {"name": "마법사", "max_hp": 100.0, "attack": 150.0, "armor": 20.0},
}
ENEMY_UNIT_TYPES: tuple[str, ...] = ("suul_1", "suul_2", "suul_3", "suul_4")
ENEMY_UNIT_WEIGHTS: tuple[float, ...] = tuple(1.0 for _ in ENEMY_UNIT_TYPES)
ANGRY_SOJU_UNIT_TYPE = "suul_angry"
ANGRY_SOJU_UNLOCK_LAP = 3
NORMAL_SOJU_DRINK_VALUE = 1
ANGRY_SOJU_DRINK_VALUE = 2
MEET_MAX_DRINKS = 3
DICE_CONTROL_ITEM_FIND_CHANCE = 0.2
DICE_CONTROL_PREMIUM_ITEM_FIND_CHANCE = 0.1
DICE_THROW_SPAWN_CHANCE = 0.33
START_PASS_SPAWN_COUNT = 5
ENEMY_NAME_POOL: tuple[str, ...] = (
    "초록몬", "그리니", "뚜껑이", "투명이", "맑음이", "깨끗이", "이슬이",
    "이슬방울", "라벨이", "스티커", "초록동자", "쨍이",
    "칭칭이", "딸랑이", "찰랑", "찰랑몬", "출렁이", "토도독",
    "꼴깍이", "꿀꺽이", "꿀꺽몬", "톡톡이",
    "짠쿵이",
    "회오리", "회오리몽", "흔들이",
    "술술이", "술술몬",
    "소링이", "주링이", "소주몽", "소주링", "소주팡",
    "술토리", "주토리", "짠토리",
    "이슬요정", "초록요정", "병요정",
    "술꼬마", "주꼬마",
    "몽글이", "방울이", "톡방울", "소롱이",
    "소주냥", "소주곰",
    "알코리", "몽롱이", "헤롱이", "빙글이", "뱅글이",
    "몽몽이", "살랑이", "콩콩이", "복실이", "말랑이",
    "포동이", "동글이", "쫑긋이", "폴짝이", "통통이",
    "꼬물이", "보들이", "솜솜이", "방실이", "초롱이",
    "콩알이", "몽실이", "랑이", "쪼꼬미", "토실이",
)
ENEMY_HOVER_STATES: tuple[str, ...] = (
    "자고 있다",
    "놀고 있다",
    "걸리기를 기대하고 있다",
    "언제 오나 목빠지게 기다린다",
    "웃고 있다",
    "노려보고 있다",
    "화가 났다",
    "안주를 찾고 있다",
    "잔을 닦는 척하고 있다",
    "주사위 눈치를 보고 있다",
    "다음 희생양을 물색 중이다",
    "살짝 취한 척하고 있다",
    "취하지 않았다고 우기고 있다",
    "물인 척하고 있다",
    "건배 타이밍을 재고 있다",
    "분위기를 타고 있다",
    "몰래 도망갈 각을 보고 있다",
    "누가 걸릴지 베팅하고 있다",
    "이미 신이 나 있다",
    "아무 일도 없는 척 서 있다",
    "점프할 준비를 하고 있다",
    "오늘은 꼭 걸리게 하겠다고 다짐 중이다",
    "기억을 잃을 준비를 하고 있다",
    "잔을 들었다 놨다 하고 있다",
    "괜히 아는 척하고 있다",
    "박수칠 준비를 하고 있다",
    "속으로 카운트다운 중이다",
    "이미 한 잔 들어간 표정이다",
    "갑자기 진지해졌다",
    "조용히 압박하고 있다",
    "은근히 기대 중이다",
    "괜히 빙글빙글 돌고 있다",
    "아무나 걸리길 기도하고 있다",
)
ENEMY_START_COUNT = 6
ENEMY_ANIM_REFERENCE_COUNT = 5
# 적 애니메이션 기본 속도를 기존 대비 1/2로 늦춤.
ENEMY_ANIM_BASE_MULTIPLIER = 1.0
ENEMY_SUMMON_BASE_MS = 560
SOJU_SLEEP_CHANCE = 1.0 / 3.0
SOJU_SLEEP_DURATION_RANGE_SEC = (2.0, 6.0)
UNIT_FALLBACK_COLORS: dict[str, tuple[int, int, int]] = {
    "Player": (226, 114, 108),
    "suul_1": (118, 194, 255),
    "suul_2": (247, 171, 108),
    "suul_3": (194, 148, 255),
    "suul_4": (132, 224, 154),
    ANGRY_SOJU_UNIT_TYPE: (224, 106, 106),
}
AURA_TEXTURE_PATH = Path("images/text_effects/aura1.png")
AURA_DOWNSCALE = 0.28
_AURA_TEXTURE_CACHE: pg.Surface | None = None
_AURA_PATCH_CACHE: dict[tuple[int, int], pg.Surface] = {}
_AURA_RUN_VARIANT_SEED = random.randrange(1 << 30)
CELL_INFO_PATH = Path("cell_info.json")
CAH_DATA_PATH = Path("cards_against_humanity.json")


def run_enhancement_choices(*args, **kwargs) -> list[str]:
    # Card enhancement is removed in simple dice mode.
    return ["단순 주사위 모드", "카드/강화 시스템 비활성화됨"]


def run_meet_combat(*args, **kwargs) -> bool:
    # Combat is removed in simple dice mode. Keep player hp unchanged.
    player_state_out = kwargs.get("player_state_out")
    player_profile = kwargs.get("player_profile")
    if isinstance(player_state_out, dict) and isinstance(player_profile, dict):
        current_hp = player_profile.get("current_hp")
        if current_hp is not None:
            player_state_out["hp"] = float(current_hp)
    return True


def roll_weighted_total(charge_ratio: float, sigma: float = 0.72) -> int:
    """0~1 충전 비율을 1~6 단일 주사위 눈금으로 매핑해 가중치로 뽑는다."""
    faces = list(range(1, 7))
    weights = []
    gauge_level = 1.0 + (max(0.0, min(1.0, charge_ratio)) * 5.0)

    for x in faces:
        weight = math.exp(-((x - gauge_level) ** 2) / (2 * sigma ** 2))
        weights.append(weight)

    return random.choices(faces, weights=weights, k=1)[0]


def throw_dice(charge_ratio: float, sigma: float = 0.72) -> tuple[int, int]:
    """가중치 기반으로 단일 주사위를 굴리고 (눈금, 이동칸수)를 반환한다."""
    value = roll_weighted_total(charge_ratio, sigma=sigma)
    return value, value


def throw_dice_forced_total(total_hint: int) -> tuple[int, int]:
    """디버그용: 지정 눈금(1~6)을 강제로 던진다."""
    value = max(1, min(6, int(total_hint)))
    return value, value


def load_cell_info(path: Path, max_cell_idx: int = 34) -> dict[int, dict[str, str | list[str]]]:
    defaults: dict[int, dict[str, str | list[str]]] = {
        idx: {"title": f"칸 {idx}", "description": []}
        for idx in range(1, max_cell_idx + 1)
    }
    if not path.exists():
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return defaults
    if not isinstance(raw, dict):
        return defaults
    parsed: dict[int, dict[str, str | list[str]]] = {}
    for idx in range(1, max_cell_idx + 1):
        entry = raw.get(str(idx), defaults[idx])
        if not isinstance(entry, dict):
            entry = defaults[idx]
        title = str(entry.get("title", defaults[idx]["title"])).strip() or defaults[idx]["title"]
        raw_desc = entry.get("description", defaults[idx]["description"])
        descriptions: list[str] = []
        if isinstance(raw_desc, list):
            for item in raw_desc:
                text = str(item).strip()
                if text:
                    descriptions.append(text)
        else:
            text = str(raw_desc).strip()
            if text:
                descriptions.append(text)
        parsed[idx] = {"title": title, "description": descriptions}
    return parsed


def load_cah_data(path: Path) -> tuple[list[str], list[str]]:
    if not path.exists():
        return [], []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return [], []
    if not isinstance(raw, dict):
        return [], []
    raw_questions = raw.get("questions", [])
    raw_answers = raw.get("answers", [])
    questions = [str(item).strip() for item in raw_questions if str(item).strip()] if isinstance(raw_questions, list) else []
    answers = [str(item).strip() for item in raw_answers if str(item).strip()] if isinstance(raw_answers, list) else []
    return questions, answers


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


def scale_board_path(
    source_points: list[tuple[int, int]],
    target_rect: pg.Rect,
    source_size: tuple[int, int] = (1024, 1024),
) -> list[tuple[float, float]]:
    sx = target_rect.w / float(source_size[0])
    sy = target_rect.h / float(source_size[1])
    return [
        (target_rect.x + (x * sx), target_rect.y + (y * sy))
        for x, y in source_points
    ]


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - ((1.0 - t) ** 3)


def ease_in_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t ** 3


def lerp(a: float, b: float, t: float) -> float:
    return a + ((b - a) * t)


def compute_step_duration_ms(total_steps: int, steps_left: int) -> int:
    del total_steps, steps_left
    # 전체 칸 이동 속도는 고정(가속/감속 없음)
    return int(170 / ANIMATION_SPEED)


def parabolic_step_position(
    from_pos: tuple[float, float],
    to_pos: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    """칸 사이 이동에서 포물선(상향 아크) + 약간의 측면 흔들림을 준다."""
    from_x, from_y = from_pos
    to_x, to_y = to_pos
    base_x = lerp(from_x, to_x, t)
    base_y = lerp(from_y, to_y, t)

    dx = to_x - from_x
    dy = to_y - from_y
    distance = math.hypot(dx, dy)
    jump = max(14.0, min(36.0, distance * 0.2))

    # 포물선: 4t(1-t)
    arc = 4.0 * t * (1.0 - t)
    y = base_y - (jump * arc)

    # 귀엽게 보이도록 진행 중 좌우 흔들림(시작/끝 0)
    wobble = math.sin(t * math.pi) * jump * 0.08
    if distance > 1e-6:
        nx = -dy / distance
        ny = dx / distance
        x = base_x + (nx * wobble)
        y = y + (ny * wobble * 0.5)
    else:
        x = base_x

    return x, y


def polyline_position(points: list[tuple[float, float]], t: float) -> tuple[float, float]:
    if not points:
        return 0.0, 0.0
    if len(points) == 1:
        return float(points[0][0]), float(points[0][1])
    lengths: list[float] = []
    total = 0.0
    for i in range(len(points) - 1):
        ax, ay = points[i]
        bx, by = points[i + 1]
        seg = math.hypot(bx - ax, by - ay)
        lengths.append(seg)
        total += seg
    if total <= 1e-6:
        x, y = points[-1]
        return float(x), float(y)
    target = max(0.0, min(1.0, t)) * total
    walked = 0.0
    for i, seg_len in enumerate(lengths):
        if walked + seg_len >= target:
            local_t = (target - walked) / max(1e-6, seg_len)
            ax, ay = points[i]
            bx, by = points[i + 1]
            return (lerp(ax, bx, local_t), lerp(ay, by, local_t))
        walked += seg_len
    x, y = points[-1]
    return float(x), float(y)


def inner_route_points(
    path: list[tuple[float, float]],
    start_idx: int,
    steps: int,
) -> list[tuple[float, float]]:
    if not path:
        return []
    pts: list[tuple[float, float]] = [path[start_idx % len(path)]]
    idx = start_idx % len(path)
    for _ in range(max(0, steps)):
        idx = (idx + 1) % len(path)
        pts.append(path[idx])
    return pts


def main(*, fast: bool = False) -> int | None:
    global LAST_ROLL_RESULT, ANIMATION_SPEED
    fast_mode = bool(fast)
    if fast:
        ANIMATION_SPEED = FAST_ANIMATION_SPEED
    pg.init()

    screen_w, screen_h = 1500, 920
    desktop_info = pg.display.Info()
    window_w = desktop_info.current_w if desktop_info.current_w > 0 else screen_w
    window_h = desktop_info.current_h if desktop_info.current_h > 0 else screen_h
    window = pg.display.set_mode((window_w, window_h), pg.FULLSCREEN)
    pg.display.set_caption("주사위 술게임")
    clock = pg.time.Clock()
    screen = pg.Surface((screen_w, screen_h)).convert_alpha()

    def _compute_viewport_rect(ww: int, wh: int) -> pg.Rect:
        return pg.Rect(0, 0, ww, wh)

    viewport_rect = _compute_viewport_rect(window_w, window_h)

    def _window_to_screen_pos(pos: tuple[int, int]) -> tuple[int, int]:
        px, py = pos
        if viewport_rect.w <= 0 or viewport_rect.h <= 0:
            return (-99999, -99999)
        sx = (px - viewport_rect.x) * (screen_w / float(viewport_rect.w))
        sy = (py - viewport_rect.y) * (screen_h / float(viewport_rect.h))
        return int(round(sx)), int(round(sy))

    def _present_frame() -> None:
        window.fill((255, 255, 255))
        if viewport_rect.w == screen_w and viewport_rect.h == screen_h:
            window.blit(screen, viewport_rect.topleft)
        else:
            scaled = pg.transform.smoothscale(screen, (viewport_rect.w, viewport_rect.h))
            window.blit(scaled, viewport_rect.topleft)
        pg.display.flip()

    def _restore_board_display() -> None:
        nonlocal window, window_w, window_h, viewport_rect
        info = pg.display.Info()
        window_w = info.current_w if info.current_w > 0 else window_w
        window_h = info.current_h if info.current_h > 0 else window_h
        window = pg.display.set_mode((window_w, window_h), pg.FULLSCREEN)
        pg.display.set_caption("주사위 술게임")
        viewport_rect = _compute_viewport_rect(window_w, window_h)
        pg.event.clear()

    font_button = load_font(34, "keriskedu_regular")
    font_button_bold = load_font(34, "keriskedu_bold")
    preview_path_num_scale = 2.5
    font_path_num = load_font(max(1, int(round(26 * preview_path_num_scale))), "keriskedu_bold")
    font_path_num_corner = load_font(max(1, int(round(34 * preview_path_num_scale))), "keriskedu_bold")
    font_deck_button = load_font(24, "keriskedu_bold")
    font_deck_title = load_font(30, "keriskedu_bold")
    font_deck_line = load_font(19, "keriskedu_regular")
    popup_desc_text_scale = 1.5
    font_popup_desc = load_font(max(1, int(round(19 * popup_desc_text_scale))), "keriskedu_regular")
    font_t2_counter = load_font(29, "keriskedu_bold")
    font_temp_effect_counter = load_font(20, "keriskedu_bold")
    font_law_body = load_font(21, "keriskedu_regular")
    font_law_hint = load_font(18, "keriskedu_regular")

    def draw_loading_overlay(text: str = "불러오는 중...") -> None:
        # 전투/강화 UI 전환 중 검은 공백 대신 로딩 문구를 고정 표시한다.
        screen.fill((8, 10, 14))
        loading_surf = font_button_bold.render(_system_message_text(text), True, (245, 245, 245))
        screen.blit(loading_surf, loading_surf.get_rect(center=(screen_w // 2, screen_h // 2)))
        _present_frame()
        pg.event.pump()

    # Layout
    board_size = min(int(screen_h * 0.92), 770)
    board_rect = pg.Rect(0, 0, board_size, board_size)
    board_rect.x = 24
    board_rect.centery = screen_h // 2
    board_path = scale_board_path(BOARD_PATH_ORIGINAL, board_rect, source_size=BOARD_SOURCE_SIZE)
    # suul 보드에서는 적도 외곽 24칸을 순환한다.
    inner_path = list(board_path)
    shortcut_path_p4_to_p16 = scale_board_path(SHORTCUT_PATHS_ORIGINAL[0], board_rect, source_size=BOARD_SOURCE_SIZE)
    shortcut_path_p10_to_p22 = scale_board_path(SHORTCUT_PATHS_ORIGINAL[1], board_rect, source_size=BOARD_SOURCE_SIZE)
    cell_info_points: dict[int, tuple[float, float]] = {
        idx + 1: pos
        for idx, pos in enumerate(board_path)
    }
    for idx, pos in enumerate(shortcut_path_p4_to_p16[1:-1], start=25):
        if idx > 29:
            break
        cell_info_points[idx] = pos
    for idx, pos in enumerate(shortcut_path_p10_to_p22[1:-1], start=30):
        if idx > 34:
            break
        cell_info_points[idx] = pos
    cell_info_data = load_cell_info(CELL_INFO_PATH, max_cell_idx=34)
    cah_questions, cah_answers = load_cah_data(CAH_DATA_PATH)

    right_column_x = board_rect.right + 20
    right_column_w = max(220, (screen_w - 24) - right_column_x)
    deck_panel_rect = pg.Rect(0, 0, min(760, screen_w - 72), min(620, screen_h - 72))
    deck_panel_rect.center = (screen_w // 2, screen_h // 2)
    turn_effect_names: tuple[str, ...] = (
        "hangul",
        "thirdperson",
        "tinkerbell",
        "twotouch",
        "ban4",
        "yaja",
    )
    turn_effect_display_names: dict[str, str] = {
        "hangul": "훈민정음",
        "thirdperson": "3인칭",
        "tinkerbell": "팅커벨",
        "twotouch": "투터치",
        "ban4": "아봉",
        "yaja": "야자타임",
    }
    turn_effect_activation_messages: dict[str, str] = {
        "hangul": "지금부터 훈민정음이 시작됩니다! 2잔으로 해제가 가능합니다.",
        "thirdperson": "지금부터 3인칭으로 말해야 합니다! 2잔으로 해제가 가능합니다.",
        "tinkerbell": "지금부터 요정이 당신의 잔에 자꾸 스쿠버다이빙을 시도합니다! 2잔으로 해제가 가능합니다.",
        "twotouch": "지금부터 두 번 터치하셔야 합니다! 2잔으로 해제가 가능합니다.",
        "ban4": "지금부터 아봉입니다! 아니, 근데, 시발, 진짜를 사용할 수 없게 된다! 2잔으로 해제가 가능합니다.",
        "yaja": "지금부터 야자타임이다! 이제부터는 누구든지 반말을 써야 한다. 2잔으로 해제가 가능하다.",
    }
    turn_effect_hover_messages: dict[str, str] = {
        "hangul": "훈민정음 / 한글만 써서 말해야 한다. 세종대왕 최고.",
        "thirdperson": "3인칭 / 더 이상 '나'는 없다. 귀여운 우리만 있을 뿐.",
        "tinkerbell": "팅커벨 / 당신의 잔에 들어간 요정을 꺼내고 술을 마시자.",
        "twotouch": "투터치 / 모든 것을 두 번 내려놓지 않은 자, 벌을 받아라.",
        "ban4": "아봉 / 아니, 근데, 시발, 진짜를 사용할 수 없게 된다!",
        "yaja": "야자타임 / 이제부터는 누구든지 반말을 써야 한다.",
    }
    temp_effect_names: tuple[str, ...] = ("double", "splash", "nyang")
    temp_effect_cell_map: dict[str, int] = {
        "double": TEMP_EFFECT_DOUBLE_CELL_1B,
        "splash": TEMP_EFFECT_SPLASH_CELL_1B,
        "nyang": TEMP_EFFECT_NYANG_CELL_1B,
    }
    temp_effect_label_map: dict[str, str] = {
        "double": "두 배",
        "splash": "스플래시",
        "nyang": "냥체",
    }
    temp_effect_hover_messages: dict[str, str] = {
        "double": f"두 배 / {TEMP_EFFECT_DURATION_TURNS}턴 동안 유지되는 임시 효과.",
        "splash": f"스플래시 / {TEMP_EFFECT_DURATION_TURNS}턴 동안 유지되는 임시 효과.",
        "nyang": f"냥체 / {TEMP_EFFECT_DURATION_TURNS}턴 동안 유지되는 임시 효과.",
    }
    cluster_w = min(460, right_column_w)
    cluster_x = right_column_x + max(0, (right_column_w - cluster_w) // 2)
    turn_effect_grid_cols = 3
    turn_effect_grid_rows = max(1, math.ceil(len(turn_effect_names) / float(turn_effect_grid_cols)))
    turn_effect_gap = 10
    turn_effect_icon_size = max(
        42,
        min(128, int((cluster_w - turn_effect_gap) / float(turn_effect_grid_cols))),
    )
    turn_effect_grid_w = (turn_effect_icon_size * turn_effect_grid_cols) + (
        turn_effect_gap * (turn_effect_grid_cols - 1)
    )
    turn_effect_grid_h = (turn_effect_icon_size * turn_effect_grid_rows) + (
        turn_effect_gap * (turn_effect_grid_rows - 1)
    )
    temp_effect_icon_size = max(34, min(84, int(turn_effect_icon_size * 0.78)))
    temp_effect_gap = 7
    temp_effect_grid_h = (temp_effect_icon_size * len(temp_effect_names)) + (
        temp_effect_gap * max(0, len(temp_effect_names) - 1)
    )
    # 상단 임시효과 렌더는 줄이되, 아래 법정/주사위 UI 위치는 기존 기준을 유지한다.
    temp_effect_layout_icon_size = max(38, min(96, int(turn_effect_icon_size * 0.92)))
    temp_effect_layout_gap = 8
    temp_effect_layout_h = (temp_effect_layout_icon_size * len(temp_effect_names)) + (
        temp_effect_layout_gap * max(0, len(temp_effect_names) - 1)
    )
    top_effect_h = max(turn_effect_grid_h, temp_effect_layout_h)
    top_effect_divider_w = 2
    top_effect_mid_space = max(0, cluster_w - turn_effect_grid_w - temp_effect_icon_size - top_effect_divider_w)
    top_effect_left_pad = top_effect_mid_space // 2
    top_effect_right_pad = top_effect_mid_space - top_effect_left_pad
    top_effect_total_w = (
        turn_effect_grid_w
        + top_effect_left_pad
        + top_effect_divider_w
        + top_effect_right_pad
        + temp_effect_icon_size
    )
    turn_effect_grid_x = cluster_x + max(0, (cluster_w - top_effect_total_w) // 2)
    # 오른쪽 UI 묶음(토글/임시효과/법정/주사위)을 전체적으로 위로 올린다.
    right_ui_lift_y = 36
    turn_effect_grid_y = board_rect.y + 16 - right_ui_lift_y
    top_effect_divider_x = turn_effect_grid_x + turn_effect_grid_w + top_effect_left_pad + (top_effect_divider_w // 2)
    turn_effect_rects: dict[str, pg.Rect] = {}
    for idx, effect_name in enumerate(turn_effect_names):
        row = idx // turn_effect_grid_cols
        col = idx % turn_effect_grid_cols
        rx = turn_effect_grid_x + (col * (turn_effect_icon_size + turn_effect_gap))
        ry = turn_effect_grid_y + (row * (turn_effect_icon_size + turn_effect_gap))
        turn_effect_rects[effect_name] = pg.Rect(rx, ry, turn_effect_icon_size, turn_effect_icon_size)
    temp_effect_grid_x = turn_effect_grid_x + turn_effect_grid_w + top_effect_left_pad + top_effect_divider_w + top_effect_right_pad
    temp_effect_grid_y = turn_effect_grid_y
    temp_effect_rects: dict[str, pg.Rect] = {}
    for idx, effect_name in enumerate(temp_effect_names):
        ry = temp_effect_grid_y + (idx * (temp_effect_icon_size + temp_effect_gap))
        temp_effect_rects[effect_name] = pg.Rect(temp_effect_grid_x, ry, temp_effect_icon_size, temp_effect_icon_size)

    law_panel_gap_top = 3
    law_panel_gap_bottom = 6
    law_panel_h = max(44, min(56, int(top_effect_h * 0.28)))
    lower_info_ui_lift_y = 30
    cluster_rect = pg.Rect(0, 0, cluster_w, 272)
    cluster_rect.x = cluster_x
    cluster_rect.y = (
        turn_effect_grid_y
        + top_effect_h
        + law_panel_gap_top
        + law_panel_h
        + law_panel_gap_bottom
        - lower_info_ui_lift_y
    )
    cluster_y_min = board_rect.y + 18
    cluster_y_max = board_rect.bottom - 20 - cluster_rect.h
    if cluster_y_max < cluster_y_min:
        cluster_y_max = cluster_y_min
    if cluster_rect.y < cluster_y_min:
        cluster_rect.y = cluster_y_min
    if cluster_rect.y > cluster_y_max:
        cluster_rect.y = cluster_y_max
    law_panel_rect = pg.Rect(cluster_x, 0, cluster_w, law_panel_h)
    law_panel_rect.y = cluster_rect.y - law_panel_gap_bottom - law_panel_h
    law_panel_min_y = turn_effect_grid_y + top_effect_h + law_panel_gap_top
    if law_panel_rect.y < law_panel_min_y:
        law_panel_rect.y = law_panel_min_y
    if law_panel_rect.bottom + law_panel_gap_bottom > cluster_rect.y:
        law_panel_rect.bottom = cluster_rect.y - law_panel_gap_bottom

    cluster_pad_x = 12
    cluster_pad_y = 24
    stack_gap = 10

    dice_size_normal_px = 132
    # off 모드는 게이지 영역을 쓰지 않으므로 주사위를 더 크게 표시한다.
    dice_size_off_px = 166
    gauge_height = 20
    button_h = 52
    mode_button_gap = 8
    # 롤 버튼과 컨트롤 아이콘 버튼의 높이(y 크기)를 동일하게 맞춘다.
    mode_button_size = button_h
    button_w = max(140, cluster_rect.w - (cluster_pad_x * 2) - mode_button_gap - mode_button_size)

    def _compute_cluster_ui_layout(gauge_visibility: float) -> tuple[pg.Rect, pg.Rect, pg.Rect, pg.Rect]:
        vis = max(0.0, min(1.0, float(gauge_visibility)))
        dice_px = int(round(dice_size_off_px + ((dice_size_normal_px - dice_size_off_px) * vis)))
        dice_px = max(8, dice_px)
        dice_rect = pg.Rect(0, 0, dice_px, dice_px)
        dice_rect.centerx = cluster_rect.centerx
        dice_rect.y = cluster_rect.y + cluster_pad_y

        gauge = pg.Rect(0, 0, cluster_rect.w - (cluster_pad_x * 2), gauge_height)
        gauge.centerx = cluster_rect.centerx
        gauge.y = cluster_rect.y + cluster_rect.h - cluster_pad_y - button_h - stack_gap - gauge_height

        button = pg.Rect(0, 0, button_w, button_h)
        button.x = cluster_rect.x + cluster_pad_x
        button.y = cluster_rect.y + cluster_rect.h - cluster_pad_y - button_h

        mode_button = pg.Rect(
            button.right + mode_button_gap,
            button.y,
            mode_button_size,
            mode_button_size,
        )
        return dice_rect, gauge, button, mode_button

    dice1_rect, gauge_rect, button_rect, mode_button_rect = _compute_cluster_ui_layout(0.0)
    cell_info_rect = pg.Rect(
        cluster_rect.x,
        cluster_rect.bottom + 12,
        cluster_rect.w,
        160,
    )
    cah_gauge_gap_left = board_rect.right + 28
    cah_gauge_gap_right = cluster_x - 28
    cah_gauge_w = 32
    cah_gauge_h = max(220, min(320, cell_info_rect.bottom - board_rect.y - 92))
    cah_gauge_rect = pg.Rect(0, 0, cah_gauge_w, cah_gauge_h)
    if cah_gauge_gap_right > cah_gauge_gap_left:
        cah_gauge_rect.centerx = cah_gauge_gap_left + ((cah_gauge_gap_right - cah_gauge_gap_left) // 2)
    else:
        cah_gauge_rect.centerx = board_rect.right + 44
    cah_gauge_rect.y = board_rect.y + 70
    meet_popup_rect = pg.Rect(0, 0, 280, 182)
    meet_popup_rect.center = (screen_w // 2, screen_h // 2)
    meet_confirm_rect = pg.Rect(0, 0, 112, 46)
    meet_confirm_rect.centerx = meet_popup_rect.centerx
    meet_confirm_rect.bottom = meet_popup_rect.bottom - 18
    landed_info_popup_w = min(920, screen_w - 72)
    landed_info_popup_rect = pg.Rect(0, 0, landed_info_popup_w, 320)
    landed_info_popup_rect.center = (screen_w // 2, screen_h // 2)
    landed_info_confirm_rect = pg.Rect(0, 0, 120, 46)
    landed_info_confirm_rect.centerx = landed_info_popup_rect.centerx
    landed_info_confirm_rect.bottom = landed_info_popup_rect.bottom - 16

    def _compute_landed_info_popup_layout(
        cell_idx: int,
        title_text: str,
        desc_text: str,
    ) -> tuple[pg.Rect, pg.Rect]:
        del cell_idx
        popup_w = landed_info_popup_w
        popup_h_min = 320
        popup_h_max = max(popup_h_min, screen_h - 72)
        content_top = 22
        content_side_pad = 22
        image_size = 136
        image_text_gap = 18
        title_top_pad = 4
        title_desc_gap = 14
        content_button_gap = 14
        button_h = 46
        button_bottom_pad = 16

        text_width = max(
            120,
            popup_w - (content_side_pad * 2) - image_size - image_text_gap,
        )
        title_h = max(font_button_bold.get_linesize(), font_button_bold.size(title_text or "칸")[1])
        desc_lines = _wrap_lines(_system_message_text(desc_text or "설명이 없습니다."), font_popup_desc, text_width)
        desc_line_h = font_popup_desc.get_linesize() + 2
        text_block_h = (
            title_top_pad
            + title_h
            + title_desc_gap
            + (max(1, len(desc_lines)) * desc_line_h)
            + 4
        )
        content_h = max(image_size, text_block_h)
        popup_h = max(
            popup_h_min,
            min(popup_h_max, content_top + content_h + content_button_gap + button_h + button_bottom_pad),
        )

        popup_rect = pg.Rect(0, 0, popup_w, popup_h)
        popup_rect.center = (screen_w // 2, screen_h // 2)
        confirm_rect = pg.Rect(0, 0, 120, button_h)
        confirm_rect.centerx = popup_rect.centerx
        confirm_rect.bottom = popup_rect.bottom - button_bottom_pad
        return popup_rect, confirm_rect

    turn_effect_notice_w = min(1020, screen_w - 56)
    turn_effect_notice_rect = pg.Rect(0, 0, turn_effect_notice_w, 230)
    turn_effect_notice_rect.center = (screen_w // 2, screen_h // 2)
    turn_effect_notice_confirm_rect = pg.Rect(0, 0, 120, 46)
    turn_effect_notice_confirm_rect.centerx = turn_effect_notice_rect.centerx
    turn_effect_notice_confirm_rect.bottom = turn_effect_notice_rect.bottom - 16
    law_delete_popup_rect = pg.Rect(0, 0, min(640, screen_w - 72), 186)
    law_delete_popup_rect.center = (screen_w // 2, screen_h // 2)
    law_delete_confirm_rect = pg.Rect(0, 0, 128, 46)
    law_delete_confirm_rect.right = law_delete_popup_rect.centerx - 8
    law_delete_confirm_rect.bottom = law_delete_popup_rect.bottom - 16
    law_delete_cancel_rect = pg.Rect(0, 0, 128, 46)
    law_delete_cancel_rect.left = law_delete_popup_rect.centerx + 8
    law_delete_cancel_rect.bottom = law_delete_popup_rect.bottom - 16
    turn_effect_toggle_popup_rect = pg.Rect(0, 0, min(700, screen_w - 72), 196)
    turn_effect_toggle_popup_rect.center = (screen_w // 2, screen_h // 2)
    turn_effect_toggle_confirm_rect = pg.Rect(0, 0, 128, 46)
    turn_effect_toggle_confirm_rect.right = turn_effect_toggle_popup_rect.centerx - 8
    turn_effect_toggle_confirm_rect.bottom = turn_effect_toggle_popup_rect.bottom - 16
    turn_effect_toggle_cancel_rect = pg.Rect(0, 0, 128, 46)
    turn_effect_toggle_cancel_rect.left = turn_effect_toggle_popup_rect.centerx + 8
    turn_effect_toggle_cancel_rect.bottom = turn_effect_toggle_popup_rect.bottom - 16
    dice_item_popup_rect = pg.Rect(0, 0, min(760, screen_w - 72), 220)
    dice_item_popup_rect.center = (screen_w // 2, screen_h // 2)
    dice_item_confirm_rect = pg.Rect(0, 0, 120, 46)
    dice_item_confirm_rect.centerx = dice_item_popup_rect.centerx
    dice_item_confirm_rect.bottom = dice_item_popup_rect.bottom - 16
    cah_popup_rect = pg.Rect(0, 0, min(980, screen_w - 72), min(620, screen_h - 72))
    cah_popup_rect.center = (screen_w // 2, screen_h // 2)
    cah_confirm_rect = pg.Rect(0, 0, 120, 46)
    cah_confirm_rect.centerx = cah_popup_rect.centerx
    cah_confirm_rect.bottom = cah_popup_rect.bottom - 18

    def _compute_cah_choice_rects() -> list[pg.Rect]:
        pad_x = 20
        top = cah_popup_rect.y + 148
        gap = 14
        card_w = max(150, (cah_popup_rect.w - (pad_x * 2) - gap) // 2)
        card_h = 132
        rects: list[pg.Rect] = []
        for idx in range(4):
            row = idx // 2
            col = idx % 2
            rects.append(
                pg.Rect(
                    cah_popup_rect.x + pad_x + (col * (card_w + gap)),
                    top + (row * (card_h + gap)),
                    card_w,
                    card_h,
                )
            )
        return rects

    cah_choice_rects = _compute_cah_choice_rects()

    sound_enabled = False
    try:
        if not pg.mixer.get_init():
            pg.mixer.init()
        pg.mixer.set_num_channels(24)
        sound_enabled = True
    except Exception:
        sound_enabled = False

    # Assets
    board_image = load_scaled_image(
        Path("images/board/board_suul.png"),
        (board_rect.w, board_rect.h),
        (40, 50, 64),
    )

    meet_soju_audio_dir = Path("audio")
    meet_soju_variants_by_number: dict[int, Path] = {}
    for path in sorted(meet_soju_audio_dir.iterdir(), key=lambda item: item.name):
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".wav", ".mp3"):
            continue
        if not path.stem.startswith("meet_soju"):
            continue
        suffix = path.stem[len("meet_soju"):]
        if not suffix.isdigit():
            continue
        variant_number = int(suffix)
        existing = meet_soju_variants_by_number.get(variant_number)
        if existing is None or (
            existing.suffix.lower() != ".mp3" and path.suffix.lower() == ".mp3"
        ):
            meet_soju_variants_by_number[variant_number] = path
    meet_soju_variant_files = tuple(
        meet_soju_variants_by_number[number].name
        for number in sorted(meet_soju_variants_by_number)
    )
    sound_file_map: dict[str, str] = {
        "ui_click": "ui_click.mp3",
        "ui_confirm": "ui_confirm.wav",
        "ui_cancel": "ui_cancel.wav",
        "popup_open": "popup_open.mp3",
        "popup_close": "popup_close.wav",
        "roll_loop": "roll_loop.wav",
        "roll_stop": "player_step.wav",
        "player_step": "player_step.wav",
        "player_land": "roll_stop.wav",
        "lap_pass": "popup_open.mp3",
        "saved_drink_add": "popup_open.mp3",
        "saved_drink_payout": "popup_open.mp3",
        "turn_effect_on": "popup_open.mp3",
        "turn_effect_off": "ui_cancel.wav",
        "turn_effect_notice": "popup_open.mp3",
        "temp_effect_gain": "popup_open.mp3",
        "law_save": "ui_confirm.wav",
        "law_delete": "ui_cancel.wav",
        "soju_spawn": "popup_open.mp3",
        "soju_angry_spawn": "popup_open.mp3",
        "meet_green": meet_soju_variant_files[0] if meet_soju_variant_files else "",
        "meet_red": meet_soju_variant_files[0] if meet_soju_variant_files else "",
        "meet_lightning": "barricade_block.wav",
        "hammer_swing": "roll_loop.wav",
        "hammer_hit": "hammer.mp3",
        "game_over": "barricade_block.wav",
        "barricade_place": "ui_click.mp3",
        "barricade_block": "barricade_block.wav",
        "island_escape_success": "success.wav",
        "island_escape_fail": "ui_cancel.wav",
        "soju_move": "player_step.wav",
        "soju_sleep": "soju_sleep.wav",
        "soju_remove": "popup_open.mp3",
        "soju_stun": "barricade_block.wav",
        "dice_mode_toggle": "ui_click.mp3",
        "gauge_start": "ui_click.mp3",
    }
    sound_variant_map: dict[str, tuple[str, ...]] = {
        "meet_green": meet_soju_variant_files,
        "meet_red": meet_soju_variant_files,
    }
    sound_volume_map: dict[str, float] = {
        "ui_click": 0.45,
        "ui_confirm": 0.55,
        "ui_cancel": 0.52,
        "popup_open": 0.42,
        "popup_close": 0.44,
        "roll_loop": 0.34,
        "roll_stop": 0.56,
        "player_step": 0.44,
        "player_land": 0.48,
        "lap_pass": 0.62,
        "saved_drink_add": 0.60,
        "saved_drink_payout": 0.64,
        "turn_effect_on": 0.58,
        "turn_effect_off": 0.48,
        "turn_effect_notice": 0.46,
        "temp_effect_gain": 0.58,
        "law_save": 0.55,
        "law_delete": 0.52,
        "soju_spawn": 0.40,
        "soju_angry_spawn": 0.48,
        "meet_green": 0.62,
        "meet_red": 0.70,
        "meet_lightning": 0.64,
        "hammer_swing": 0.32,
        "hammer_hit": 0.68,
        "game_over": 0.72,
        "barricade_place": 0.44,
        "barricade_block": 0.72,
        "island_escape_success": 0.60,
        "island_escape_fail": 0.52,
        "soju_move": 0.36,
        "soju_sleep": 0.32,
        "soju_remove": 0.60,
        "soju_stun": 0.60,
        "dice_mode_toggle": 0.44,
        "gauge_start": 0.38,
    }
    sound_cache: dict[str, pg.mixer.Sound | None] = {}
    sound_loop_channels: dict[str, pg.mixer.Channel] = {}
    sound_tracked_channels: dict[str, pg.mixer.Channel] = {}
    sound_last_play_ms: dict[str, int] = {}

    def _pick_sound_filename(sound_name: str) -> str:
        variants = sound_variant_map.get(sound_name, ())
        if variants:
            return random.choice(variants)
        return sound_file_map.get(sound_name, "")

    def _load_sound(sound_name: str) -> pg.mixer.Sound | None:
        if not sound_enabled:
            return None
        filename = _pick_sound_filename(sound_name)
        if not filename:
            return None
        cached = sound_cache.get(filename)
        if filename in sound_cache:
            return cached
        path = Path("audio") / filename
        if not path.exists():
            sound_cache[filename] = None
            return None
        try:
            sound = pg.mixer.Sound(str(path))
        except Exception:
            sound = None
        sound_cache[filename] = sound
        return sound

    def _play_sound(sound_name: str, *, cooldown_ms: int = 0, track_key: str | None = None) -> None:
        sound = _load_sound(sound_name)
        if sound is None:
            return
        now_ms = pg.time.get_ticks()
        last_ms = sound_last_play_ms.get(sound_name, -cooldown_ms)
        if cooldown_ms > 0 and (now_ms - last_ms) < cooldown_ms:
            return
        if track_key:
            existing = sound_tracked_channels.get(track_key)
            if existing is not None:
                existing.stop()
        channel = sound.play()
        if channel is not None:
            channel.set_volume(sound_volume_map.get(sound_name, 0.5))
            sound_last_play_ms[sound_name] = now_ms
            if track_key:
                sound_tracked_channels[track_key] = channel

    def _get_sound_length_ms(sound_name: str) -> int:
        sound = _load_sound(sound_name)
        if sound is None:
            return 0
        try:
            return max(0, int(round(sound.get_length() * 1000.0)))
        except Exception:
            return 0

    def _stop_tracked_sound(track_key: str) -> None:
        channel = sound_tracked_channels.pop(track_key, None)
        if channel is not None:
            channel.stop()

    def _play_loop_sound(sound_name: str) -> None:
        sound = _load_sound(sound_name)
        if sound is None:
            return
        existing = sound_loop_channels.get(sound_name)
        if existing is not None and existing.get_busy():
            return
        channel = sound.play(loops=-1)
        if channel is not None:
            channel.set_volume(sound_volume_map.get(sound_name, 0.5))
            sound_loop_channels[sound_name] = channel

    def _stop_loop_sound(sound_name: str) -> None:
        channel = sound_loop_channels.pop(sound_name, None)
        if channel is not None:
            channel.stop()

    def _stop_all_loop_sounds() -> None:
        for sound_name in list(sound_loop_channels.keys()):
            _stop_loop_sound(sound_name)

    dice_cache: dict[tuple[int, int], pg.Surface] = {}
    dice_control_icon_cache: dict[tuple[str, int], pg.Surface] = {}
    turn_effect_icon_cache: dict[tuple[str, bool, int], pg.Surface] = {}
    cell_panel_image_cache: dict[tuple[int, int, int], pg.Surface | None] = {}
    turn_effect_file_candidates: dict[tuple[str, bool], tuple[str, ...]] = {}
    for effect_name in turn_effect_names:
        turn_effect_file_candidates[(effect_name, False)] = (f"{effect_name}_off.png",)
        turn_effect_file_candidates[(effect_name, True)] = (f"{effect_name}_on.png",)

    def get_dice(v: int, size_px: int) -> pg.Surface:
        size = max(16, int(size_px))
        face = max(1, min(6, int(v)))
        key = (face, size)
        if key in dice_cache:
            return dice_cache[key]
        surf = load_scaled_image(
            Path(f"images/dice_images/dice{face}.png"),
            (size, size),
            (90, 96, 112),
        )
        dice_cache[key] = surf
        return surf

    def get_dice_control_icon(mode: str, size_px: int) -> pg.Surface:
        size = max(16, int(size_px))
        key = (mode, size)
        cached = dice_control_icon_cache.get(key)
        if cached is not None:
            return cached

        filename = {
            "off": "dice_off.png",
            "on": "dice_on.png",
            "premium": "dice_premium.png",
        }.get(mode, "dice_off.png")
        path = Path("images/icons") / filename
        try:
            raw = pg.image.load(str(path)).convert_alpha()
            icon = pg.transform.smoothscale(raw, (size, size))
        except Exception:
            # 아이콘이 없으면 플레이스홀더 대신 투명 이미지로 처리한다.
            icon = pg.Surface((size, size), pg.SRCALPHA)
        dice_control_icon_cache[key] = icon
        return icon

    def get_turn_effect_icon(effect_name: str, enabled: bool, size_px: int) -> pg.Surface:
        size = max(16, int(size_px))
        key = (effect_name, bool(enabled), size)
        cached = turn_effect_icon_cache.get(key)
        if cached is not None:
            return cached

        loaded: pg.Surface | None = None
        for filename in turn_effect_file_candidates.get((effect_name, bool(enabled)), ()):
            path = Path("images/turn_effects") / filename
            if not path.exists():
                continue
            try:
                loaded = pg.image.load(str(path)).convert_alpha()
                break
            except Exception:
                loaded = None

        if loaded is None:
            fallback = pg.Surface((size, size), pg.SRCALPHA)
            bg_color = (84, 68, 52) if enabled else (52, 42, 34)
            fallback.fill((*bg_color, 255))
            text = load_font(max(12, int(size * 0.18)), "keriskedu_bold").render(
                effect_name[:2].upper(),
                True,
                WHITE if enabled else MUTED,
            )
            fallback.blit(text, text.get_rect(center=(size // 2, size // 2)))
            turn_effect_icon_cache[key] = fallback
            return fallback

        scaled = pg.transform.smoothscale(loaded, (size, size))
        turn_effect_icon_cache[key] = scaled
        return scaled

    def get_cell_panel_image(cell_idx: int, width: int, height: int) -> pg.Surface | None:
        w = max(1, int(width))
        h = max(1, int(height))
        key = (int(cell_idx), w, h)
        if key in cell_panel_image_cache:
            return cell_panel_image_cache[key]
        path = Path("images/board/panels") / f"p{int(cell_idx)}.png"
        if not path.exists():
            cell_panel_image_cache[key] = None
            return None
        try:
            raw = pg.image.load(str(path)).convert_alpha()
            scaled = pg.transform.smoothscale(raw, (w, h))
        except Exception:
            scaled = None
        cell_panel_image_cache[key] = scaled
        return scaled

    def _wrap_lines(text: str, font: pg.font.Font, max_width: int) -> list[str]:
        raw_text = str(text)
        forced_lines = raw_text.split("\n")
        if not forced_lines:
            return [""]
        lines: list[str] = []
        for raw_line in forced_lines:
            words = raw_line.split()
            if not words:
                lines.append("")
                continue
            cur = words[0]
            for w in words[1:]:
                nxt = f"{cur} {w}"
                if font.size(nxt)[0] <= max_width:
                    cur = nxt
                else:
                    lines.append(cur)
                    cur = w
            lines.append(cur)
        return lines if lines else [""]

    def _single_line_text(text: object) -> str:
        return " ".join(str(text).splitlines()).strip()

    def _ellipsize_single_line(text: object, font: pg.font.Font, max_width: int) -> str:
        clean = _single_line_text(text)
        if not clean:
            return ""
        if font.size(clean)[0] <= max_width:
            return clean
        ellipsis = "..."
        if font.size(ellipsis)[0] > max_width:
            return ""
        lo, hi = 0, len(clean)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            probe = clean[:mid] + ellipsis
            if font.size(probe)[0] <= max_width:
                lo = mid
            else:
                hi = mid - 1
        return clean[:lo] + ellipsis

    def _cell_description_candidates(cell_idx: int) -> list[str]:
        info = cell_info_data.get(cell_idx, {"title": f"칸 {cell_idx}", "description": []})
        raw_desc = info.get("description", [])
        candidates: list[str] = []
        if isinstance(raw_desc, list):
            for item in raw_desc:
                text = str(item).strip()
                if text:
                    candidates.append(text)
        else:
            text = str(raw_desc).strip()
            if text:
                candidates.append(text)
        return candidates

    def _draw_cell_description(cell_idx: int, *, prefer_first: bool = False) -> str:
        candidates = _cell_description_candidates(cell_idx)
        if not candidates:
            return ""
        if prefer_first:
            return candidates[0]
        return random.choice(candidates)

    def _draw_random_cell_description(cell_idx: int) -> str:
        return _draw_cell_description(cell_idx, prefer_first=False)

    def _display_cell_title(raw_title: object, cell_idx: int) -> str:
        text = str(raw_title).strip()
        if not text:
            return f"칸 {cell_idx}"
        normalized = text.lower().replace(" ", "")
        if normalized.startswith("p") and normalized[1:].isdigit():
            return f"칸 {cell_idx}"
        return text

    def _is_angry_enemy_unit_type(unit_type: str) -> bool:
        return str(unit_type) == ANGRY_SOJU_UNIT_TYPE

    def _enemy_drink_value(unit_type: str) -> int:
        if _is_angry_enemy_unit_type(unit_type):
            return ANGRY_SOJU_DRINK_VALUE
        return NORMAL_SOJU_DRINK_VALUE

    def _select_meet_enemy_ids(target_ids: set[int]) -> tuple[list[int], int, bool]:
        valid_ids = sorted(i for i in target_ids if 0 <= i < len(blue_tokens))
        if not valid_ids:
            return [], 0, False

        angry_ids: list[int] = []
        normal_ids: list[int] = []
        for idx in valid_ids:
            unit_type = blue_token_types[idx] if 0 <= idx < len(blue_token_types) else ""
            if _is_angry_enemy_unit_type(unit_type):
                angry_ids.append(idx)
            else:
                normal_ids.append(idx)

        selected_ids: list[int] = []
        if angry_ids and normal_ids:
            selected_ids = [angry_ids[0], normal_ids[0]]
        elif normal_ids:
            selected_ids = normal_ids[:MEET_MAX_DRINKS]
        elif angry_ids:
            selected_ids = [angry_ids[0]]

        drink_total = 0
        has_angry = False
        for idx in selected_ids:
            unit_type = blue_token_types[idx] if 0 <= idx < len(blue_token_types) else ""
            drink_total += _enemy_drink_value(unit_type)
            if _is_angry_enemy_unit_type(unit_type):
                has_angry = True

        return selected_ids, drink_total, has_angry

    def _random_enemy_unit_type() -> str:
        unit_types = list(ENEMY_UNIT_TYPES) if ENEMY_UNIT_TYPES else ["suul_1"]
        weights = list(ENEMY_UNIT_WEIGHTS) if ENEMY_UNIT_WEIGHTS else [1.0 for _ in unit_types]
        if len(weights) < len(unit_types):
            weights.extend(1.0 for _ in range(len(unit_types) - len(weights)))
        if player_lap_count >= ANGRY_SOJU_UNLOCK_LAP:
            unit_types.append(ANGRY_SOJU_UNIT_TYPE)
            weights.append(1.0)
        return random.choices(unit_types, weights=weights, k=1)[0]

    enemy_name_bag: list[str] = list(ENEMY_NAME_POOL)
    random.shuffle(enemy_name_bag)

    def _draw_enemy_name() -> str:
        if not enemy_name_bag:
            enemy_name_bag.extend(ENEMY_NAME_POOL if ENEMY_NAME_POOL else ("술이",))
            random.shuffle(enemy_name_bag)
        return enemy_name_bag.pop() if enemy_name_bag else "술이"

    def _draw_enemy_hover_state() -> str:
        if not ENEMY_HOVER_STATES:
            return "놀고 있다"
        return random.choice(ENEMY_HOVER_STATES)

    def _spawn_soju(
        now_ms: int,
        *,
        enqueue_current_turn: bool,
        stagger_ms: int = 0,
        force_move: bool = False,
    ) -> int | None:
        if not inner_path:
            return None
        unit_type = _random_enemy_unit_type()
        blue_tokens.append(random.randrange(len(inner_path)))
        blue_token_types.append(unit_type)
        blue_token_names.append(_draw_enemy_name())
        blue_token_hover_states.append(_draw_enemy_hover_state())
        blue_stun_turns.append(0)
        new_blue_i = len(blue_tokens) - 1
        _register_blue_spawn(new_blue_i, now_ms, stagger_ms=stagger_ms)
        if enqueue_current_turn:
            _enqueue_blue_for_current_turn(new_blue_i, force_move=force_move)
        _play_sound("soju_angry_spawn" if _is_angry_enemy_unit_type(unit_type) else "soju_spawn", cooldown_ms=40)
        return new_blue_i

    def _subject_particle(word: str) -> str:
        text = str(word).strip()
        if not text:
            return "가"
        for ch in reversed(text):
            code = ord(ch)
            if 0xAC00 <= code <= 0xD7A3:
                has_batchim = ((code - 0xAC00) % 28) != 0
                return "이" if has_batchim else "가"
        return "가"

    def _sanitize_law_text(raw_text: object) -> str:
        return " ".join(str(raw_text).replace("\r", " ").replace("\n", " ").split()).strip()

    def _normalize_law_input_chunk(raw_text: object) -> str:
        return str(raw_text).replace("\r", "").replace("\n", " ").replace("\t", " ")

    def _compute_law_panel_ui() -> tuple[pg.Rect, pg.Rect, pg.Rect]:
        panel_pad_x = 10
        body_top = law_panel_rect.y + 6
        body_h = max(28, law_panel_rect.h - 12)
        save_w = max(72, min(94, int(law_panel_rect.w * 0.20)))
        save_rect = pg.Rect(0, 0, save_w, min(36, body_h))
        save_rect.right = law_panel_rect.right - panel_pad_x
        save_rect.centery = body_top + (body_h // 2)
        input_rect = pg.Rect(
            law_panel_rect.x + panel_pad_x,
            body_top,
            max(80, save_rect.left - (law_panel_rect.x + panel_pad_x) - 8),
            body_h,
        )
        delete_size = max(18, min(24, int(law_panel_rect.h * 0.44)))
        delete_rect = pg.Rect(0, 0, delete_size, delete_size)
        delete_rect.top = law_panel_rect.y + 3
        delete_rect.right = law_panel_rect.right - 4
        return input_rect, save_rect, delete_rect

    unit_image_cache: dict[tuple[str, int], pg.Surface] = {}
    unit_center_offset_cache: dict[tuple[str, int], tuple[float, float]] = {}
    unit_raw_cache: dict[str, pg.Surface] = {}
    unit_arrow_cache: dict[int, pg.Surface] = {}
    unit_arrow_raw: pg.Surface | None = None
    stun_effect_cache: dict[int, pg.Surface] = {}
    stun_raw_image: pg.Surface | None = None
    hammer_effect_cache: dict[tuple[str, int, int], pg.Surface] = {}
    hammer_raw_images: dict[str, pg.Surface] = {}

    def trim_alpha_bounds(image: pg.Surface, pad: int = 2) -> pg.Surface:
        bounds = image.get_bounding_rect(min_alpha=1)
        if bounds.w <= 0 or bounds.h <= 0:
            return image
        x = max(0, bounds.x - pad)
        y = max(0, bounds.y - pad)
        w = min(image.get_width() - x, bounds.w + (pad * 2))
        h = min(image.get_height() - y, bounds.h + (pad * 2))
        cropped = pg.Surface((w, h), pg.SRCALPHA)
        cropped.blit(image, (0, 0), area=pg.Rect(x, y, w, h))
        return cropped

    def get_unit_image(unit_key: str, size_px: int) -> pg.Surface:
        size = max(8, int(size_px))
        key = (unit_key, size)
        if key in unit_image_cache:
            return unit_image_cache[key]

        raw = unit_raw_cache.get(unit_key)
        if raw is None:
            path = Path(f"images/units/{unit_key}.png")
            try:
                raw = trim_alpha_bounds(pg.image.load(str(path)).convert_alpha())
            except Exception:
                fallback = UNIT_FALLBACK_COLORS.get(unit_key, (132, 136, 150))
                raw = pg.Surface((128, 128), pg.SRCALPHA)
                raw.fill((*fallback, 255))
            unit_raw_cache[unit_key] = raw

        raw_w = max(1, raw.get_width())
        raw_h = max(1, raw.get_height())
        fit_scale = min(size / float(raw_w), size / float(raw_h))
        dst_w = max(1, int(round(raw_w * fit_scale)))
        dst_h = max(1, int(round(raw_h * fit_scale)))
        scaled = pg.transform.smoothscale(raw, (dst_w, dst_h))
        surf = pg.Surface((size, size), pg.SRCALPHA)
        surf.blit(scaled, scaled.get_rect(center=(size // 2, size // 2)))
        unit_image_cache[key] = surf
        return surf

    def get_unit_arrow_image(size_px: int) -> pg.Surface:
        nonlocal unit_arrow_raw
        size = max(8, int(size_px))
        cached = unit_arrow_cache.get(size)
        if cached is not None:
            return cached

        if unit_arrow_raw is None:
            try:
                unit_arrow_raw = trim_alpha_bounds(pg.image.load(str(UNIT_ARROW_IMAGE_PATH)).convert_alpha())
            except Exception:
                unit_arrow_raw = pg.Surface((96, 96), pg.SRCALPHA)
                pts = [(48, 8), (88, 62), (64, 62), (64, 88), (32, 88), (32, 62), (8, 62)]
                pg.draw.polygon(unit_arrow_raw, (255, 240, 170), pts)
                pg.draw.polygon(unit_arrow_raw, (42, 30, 16), pts, width=4)

        raw_w = max(1, unit_arrow_raw.get_width())
        raw_h = max(1, unit_arrow_raw.get_height())
        fit_scale = min(size / float(raw_w), size / float(raw_h))
        dst_w = max(1, int(round(raw_w * fit_scale)))
        dst_h = max(1, int(round(raw_h * fit_scale)))
        scaled = pg.transform.smoothscale(unit_arrow_raw, (dst_w, dst_h))
        surf = pg.Surface((size, size), pg.SRCALPHA)
        surf.blit(scaled, scaled.get_rect(center=(size // 2, size // 2)))
        unit_arrow_cache[size] = surf
        return surf

    def get_unit_center_offset(unit_key: str, size_px: int) -> tuple[float, float]:
        size = max(8, int(size_px))
        key = (unit_key, size)
        cached = unit_center_offset_cache.get(key)
        if cached is not None:
            return cached

        surf = get_unit_image(unit_key, size)
        mask = pg.mask.from_surface(surf)
        centroid = mask.centroid() if mask.count() > 0 else None
        if centroid is None:
            offset = (0.0, 0.0)
        else:
            target_x = surf.get_width() * 0.5
            target_y = surf.get_height() * 0.5
            offset = (target_x - (centroid[0] + 0.5), target_y - (centroid[1] + 0.5))

        unit_center_offset_cache[key] = offset
        return offset

    def get_stun_effect_image(size_px: int) -> pg.Surface:
        nonlocal stun_raw_image
        size = max(8, int(size_px))
        if size in stun_effect_cache:
            return stun_effect_cache[size]
        if stun_raw_image is None:
            try:
                stun_raw_image = trim_alpha_bounds(pg.image.load("images/effects/stun.png").convert_alpha())
            except Exception:
                stun_raw_image = pg.Surface((96, 96), pg.SRCALPHA)
                pg.draw.circle(stun_raw_image, (186, 136, 255), (48, 48), 34)
        raw_w = max(1, stun_raw_image.get_width())
        raw_h = max(1, stun_raw_image.get_height())
        fit_scale = min(size / float(raw_w), size / float(raw_h))
        dst_w = max(1, int(round(raw_w * fit_scale)))
        dst_h = max(1, int(round(raw_h * fit_scale)))
        scaled = pg.transform.smoothscale(stun_raw_image, (dst_w, dst_h))
        surf = pg.Surface((size, size), pg.SRCALPHA)
        surf.blit(scaled, scaled.get_rect(center=(size // 2, size // 2)))
        stun_effect_cache[size] = surf
        return surf

    def get_hammer_effect_image(kind: str, impact_width_px: float) -> pg.Surface:
        raw = hammer_raw_images.get(kind)
        if raw is None:
            path = HAMMER_HITTING_IMAGE_PATH if kind == "hitting" else HAMMER_HIT_IMAGE_PATH
            try:
                raw = pg.image.load(str(path)).convert_alpha()
            except Exception:
                raw = pg.Surface((int(HAMMER_REF_SIZE[0]), int(HAMMER_REF_SIZE[1])), pg.SRCALPHA)
                pg.draw.rect(raw, (206, 172, 118), (540, 420, 430, 210), border_radius=28)
            hammer_raw_images[kind] = raw

        raw_w = max(1, raw.get_width())
        raw_h = max(1, raw.get_height())
        impact_width_norm = HAMMER_IMPACT_WIDTH_REF / max(1.0, HAMMER_REF_SIZE[0])
        target_w = max(32, int(round(float(impact_width_px) / max(1e-6, impact_width_norm))))
        target_h = max(32, int(round(target_w * (raw_h / float(raw_w)))))
        key = (kind, target_w, target_h)
        cached = hammer_effect_cache.get(key)
        if cached is not None:
            return cached
        scaled = pg.transform.smoothscale(raw, (target_w, target_h))
        hammer_effect_cache[key] = scaled
        return scaled

    def blit_hammer_swing(
        kind: str,
        impact_xy: tuple[float, float],
        impact_width_px: float,
        angle_deg: float,
        alpha: int = 255,
    ) -> None:
        hammer = get_hammer_effect_image(kind, impact_width_px)
        hw, hh = hammer.get_size()

        # 원본(1536x1024) 기준 좌표를 현재 리사이즈된 해머 로컬 좌표로 변환
        impact_local = pg.Vector2(
            hw * (HAMMER_IMPACT_CENTER_REF[0] / HAMMER_REF_SIZE[0]),
            hh * (HAMMER_IMPACT_CENTER_REF[1] / HAMMER_REF_SIZE[1]),
        )
        pivot_local = pg.Vector2(
            hw * (HAMMER_PIVOT_REF[0] / HAMMER_REF_SIZE[0]),
            hh * (HAMMER_PIVOT_REF[1] / HAMMER_REF_SIZE[1]),
        )

        impact_world = pg.Vector2(float(impact_xy[0]), float(impact_xy[1]))
        pivot_to_impact = impact_local - pivot_local
        # 0도(원본 각도)에서 impact_local이 impact_world에 정확히 맞도록 pivot 월드 좌표를 고정한다.
        pivot_world = impact_world - pivot_to_impact

        # pygame.transform.rotozoom(+deg)는 시각적으로 반시계(CCW) 회전,
        # Vector2.rotate(+deg)는 화면 좌표에서 시계(CW) 방향이므로 부호를 반대로 맞춘다.
        vec_rot_deg = -angle_deg

        # pivot 기준으로 center의 월드 좌표를 계산해, 회전 후 이미지를 정확히 배치한다.
        center_local = pg.Vector2(hw * 0.5, hh * 0.5)
        pivot_to_center = center_local - pivot_local
        center_world = pivot_world + pivot_to_center.rotate(vec_rot_deg)

        rotated = pg.transform.rotozoom(hammer, angle_deg, 1.0)
        if alpha < 255:
            rotated = rotated.copy()
            rotated.set_alpha(max(0, min(255, int(alpha))))

        rect = rotated.get_rect(center=(int(round(center_world.x)), int(round(center_world.y))))
        screen.blit(rotated, rect.topleft)

        if HAMMER_DEBUG_OVERLAY:
            pg.draw.rect(screen, (250, 92, 92), rect, width=2)

            # 목표점 (노랑)
            pg.draw.circle(screen, (255, 236, 122),
                        (int(round(impact_world.x)), int(round(impact_world.y))), 6, width=2)

            # 피봇 (파랑) - 항상 고정
            pg.draw.circle(screen, (108, 220, 255),
                        (int(round(pivot_world.x)), int(round(pivot_world.y))), 7, width=2)

            # 현재 타격점 (주황) - 파랑 중심 원호
            current_impact_world = pivot_world + pivot_to_impact.rotate(vec_rot_deg)
            pg.draw.circle(screen, (255, 148, 92),
                        (int(round(current_impact_world.x)), int(round(current_impact_world.y))), 5, width=2)
    # Gauge state
    max_gauge = 100
    current_gauge = 0
    # 파워바 왕복 속도(값이 작을수록 느림)
    gauge_differential = 3
    gauge_dir = 1
    is_charging = False
    shuffle_interval_ms = int(70 / ANIMATION_SPEED)
    next_shuffle_ms = 0
    resolve_duration_ms = int(3000 / ANIMATION_SPEED)
    is_resolving = False
    resolve_start_ms = 0
    resolve_next_shuffle_ms = 0
    final_dice_value = 1

    # Dice state
    dice_value = 1

    # Move state
    current_phase = "Throw"
    player_pre_move_ms = int(1000 / ANIMATION_SPEED)
    player_post_move_ms = int(500 / ANIMATION_SPEED)
    enemy_pre_move_base_ms = int(500 / ANIMATION_SPEED)
    enemy_post_move_base_ms = int(500 / ANIMATION_SPEED)
    phase_timer_start_ms = 0
    token_position = 0
    selected_cell_info_idx = token_position + 1
    selected_cell_info_description = _draw_cell_description(selected_cell_info_idx, prefer_first=True)
    landed_cell_visit_history: set[int] = set()
    hovered_cell_info_desc_idx: int | None = None
    hovered_cell_info_description = ""
    move_total = 0
    move_left = 0
    pending_move_total = 0
    island_escape_pending_reroll = False
    step_from_position = 0
    step_to_position = 0
    step_path_points: list[tuple[float, float]] | None = None
    step_start_ms = 0
    step_duration_ms = 220
    player_bounce_start_ms = 0
    player_bounce_duration_ms = int(BARRICADE_BOUNCE_BASE_MS / ANIMATION_SPEED)
    player_bounce_from_position = 0
    player_bounce_to_position = 0
    player_lap_count = 0
    roll_result_pause_ms = int(520 / ANIMATION_SPEED)
    roll_result_start_ms = 0
    roll_result_wait_until_ms = 0

    # 적 말 초기 배치: 게임 시작 시에는 시작 칸(플레이어 0번 칸) 제외
    blue_tokens: list[int] = []
    if inner_path:
        initial_enemy_cells = [i for i in range(len(inner_path)) if i != token_position]
        if initial_enemy_cells:
            blue_tokens = [random.choice(initial_enemy_cells) for _ in range(ENEMY_START_COUNT)]
    blue_token_types: list[str] = [_random_enemy_unit_type() for _ in blue_tokens]
    blue_token_names: list[str] = [_draw_enemy_name() for _ in blue_tokens]
    blue_token_hover_states: list[str] = [_draw_enemy_hover_state() for _ in blue_tokens]
    blue_stun_turns: list[int] = [0 for _ in blue_tokens]
    blue_move_queue: list[dict[str, int | str]] = []
    blue_active_token_i: int | None = None
    blue_active_order = 0
    blue_active_steps_left = 0
    blue_active_mode = "move"
    blue_active_from = 0
    blue_active_to = 0
    blue_active_start_ms = 0
    enemy_move_base_ms = int(155 / ANIMATION_SPEED)
    enemy_sleep_base_ms = int(1000 / ANIMATION_SPEED)
    enemy_stun_base_ms = int(700 / ANIMATION_SPEED)
    enemy_remove_base_ms = int(650 / ANIMATION_SPEED)
    enemy_spawn_base_ms = int(ENEMY_SUMMON_BASE_MS / ANIMATION_SPEED)
    blue_active_duration_ms = enemy_move_base_ms
    blue_sleep_duration_ms = enemy_sleep_base_ms
    blue_sleep_sound_until_ms = 0
    blue_stun_duration_ms = enemy_stun_base_ms
    blue_remove_duration_ms = enemy_remove_base_ms
    blue_sleep_batch_token_ids: list[int] = []
    blue_stun_recovered_this_turn: set[int] = set()
    blue_spawn_effects: list[dict[str, float]] = []
    meet_banner_until_ms = 0
    meet_effects: list[dict[str, float]] = []
    current_meeting_blue_ids: set[int] = set()
    meet_lightning_duration_ms = 60 if fast_mode else 2000
    meet_lightning_refresh_ms = 8 if fast_mode else 300
    meet_lightning_start_ms = 0
    meet_lightning_next_refresh_ms = 0
    meet_pending_blue_ids: set[int] = set()
    meet_return_phase = "PlayerPostMove"
    meet_lightning_paths: dict[int, list[tuple[list[tuple[float, float]], bool]]] = {}
    inner_pick_radius = max(16, int(board_rect.w * 0.03))
    outer_pick_radius = max(16, int(board_rect.w * 0.028))
    # i는 i번째 칸 -> i+1번째 칸 사이(순환)의 벽을 의미
    barricade_edges: set[int] = set()
    blue_remove_effects: list[dict[str, float]] = []
    pending_remove_token_ids: set[int] = set()
    blue_remove_return_phase = "PlayerPostMove"
    stun_hammer_swing_ms = int(STUN_HAMMER_SWING_BASE_MS / ANIMATION_SPEED)
    stun_hammer_hit_hold_ms = int(STUN_HAMMER_HIT_HOLD_BASE_MS / ANIMATION_SPEED)
    stun_hammer_total_ms = stun_hammer_swing_ms + stun_hammer_hit_hold_ms
    stun_hammer_effect: dict[str, float] | None = None
    board_game_over = False
    board_game_over_text = ""
    saved_drink_counter = 0
    saved_drink_banner_until_ms = 0
    saved_drink_banner_text = ""
    saved_drink_counter_pulse_start_ms = -1
    saved_drink_counter_pulse_duration_ms = int(480 / ANIMATION_SPEED)
    deck_panel_open = False
    deck_preview_lines: list[str] = []
    combat_template_state: list[dict[str, object]] = []
    combat_enhance_gacha_state: dict[str, object] = {}
    board_player_hp = float(COMBAT_PLAYER_PROFILE.get("max_hp", 500.0))
    turn_effect_states: dict[str, bool] = {name: False for name in turn_effect_names}
    turn_effect_toggle_pulse_start_ms: dict[str, int] = {name: -1 for name in turn_effect_names}
    turn_effect_manual_toggle_costs: dict[str, int] = {name: 2 for name in turn_effect_names}
    turn_effect_toggle_pulse_duration_ms = int(220 / ANIMATION_SPEED)
    turn_effect_hover_scale_bonus = 0.08
    turn_effect_toggle_scale_peak = 0.16
    turn_effect_toggle_confirm_active = False
    turn_effect_toggle_confirm_effect = ""
    turn_effect_toggle_confirm_target_state = False
    turn_effect_notice_active = False
    turn_effect_notice_effect = ""
    turn_effect_notice_message = ""
    turn_effect_notice_resume_phase = "Throw"
    yaja_exact_messages = {
        "불러오는 중...": "불러오는 중이다. 얌전히 기다려라.",
        "법을 한 줄 입력하세요": "법 한 줄 써라.",
        "등록된 법이 없습니다.": "등록된 법 없다.",
        "덱 정보가 없습니다.": "덱 정보 없다.",
        "설명이 없습니다.": "설명 없다.",
        "또다른 한 바퀴의 시작입니다. 이 칸에 도착하면 주사위컨트롤(프리미엄) 한 장을 받습니다.": "또 한 바퀴 시작이다. 여기 왔으니 프리미엄 하나 챙겨라.",
        "다같이 사이좋게 한잔! 건배사는 던진 사람이 하죠.": "다 같이 한 잔이다. 건배사는 던진 놈이 한다.",
        "던진 사람의 건배사로 한잔 합시다!": "던진 놈 건배사에 맞춰 한 잔해라!",
        "전 임원진도 포함입니다 수고하세요~": "전 임원진도 포함이다. 빠지지 말고 처마셔라~",
        "6이 나오지 않으면 나갈 수 없는 섬. 못 나가면 한 잔입니다.": "6 안 뜨면 못 나가는 섬이다. 못 나가면 한 잔 처마셔라.",
        "바리케이드를 칸 사이에 설치하세요. 가다가 막혀버리게요.": "칸 사이에 바리케이드 깔아라. 누가 가다 처막히는지 보자.",
        "남을 골탕먹입시다.": "남 골탕 좀 먹여라.",
        "한 잔을 저장했습니다! 누가 마시게 될까요?": "한 잔 쟁여뒀다! 누가 독박쓸지 보자.",
        "어둠의 손병호도 가능합니다.": "어둠의 손병호도 된다. 알아서 접어라.",
        "무엇이든 방어할 수 있는 보호막을 한 장 드립니다!": "뭐든 막는 보호막 한 장 준다. 잃어버리지 마라!",
        "진행자가 제시하는 단어로 삼행시! 과반수의 인정을 받으면 세이프.": "진행자가 던진 단어로 삼행시 해라! 과반이 인정하면 살고 아니면 마셔라.",
        "법을 제정하세요! 과반수의 찬성을 받는다면 어떤 법이든 가능합니다.": "법 하나 정해라! 과반만 꼬시면 별 이상한 법도 다 된다.",
        "우리모두 바보가 됩시다": "다 같이 바보 돼라.",
        "진행자의 최애 게임입니다.": "진행자가 제일 좋아하는 게임이다. 토 달지 마라.",
        "5턴동안 두 배 이벤트를 하겠습니다!": "5턴 동안 두 배다. 운 없으면 배로 처맞아라.",
        "깐부를 한 명 지정하세요!": "깐부 하나 찍어라.",
        "10턴동안 당신은 냥체를 쓰게 됩니다. 어길 때마다 1잔, 풀려면 3잔을 마시면 됩니다.": "10턴 동안 냥체 써라. 어길 때마다 1잔이고, 풀려면 3잔 처마셔라.",
        "한 병을 5명이서 나눠 마십시다! 주사위 던지는 방향으로~": "한 병 5명이서 나눠 처마셔라! 주사위 던진 방향대로 간다.",
        "새내기 한 잔! 즐거운 새내기 생활 되세요.": "새내기 한 잔이다. 풋내나게 마셔라.",
        "원하는 한 명을 골라 한 병을 같이 나눠 마십시다!": "원하는 놈 하나 골라서 한 병 같이 나눠 처마셔라!",
        "노래 한 곡 합시다. 싫으면 세 잔 마셔!": "노래 한 곡 불러라. 싫으면 세 잔 처마셔!",
        "춤 한 번 춥시다. 싫으면 세 잔 마셔!": "춤 한 번 춰라. 싫으면 세 잔 처마셔!",
        "신나는 춤 한 번 조지시죠": "신나는 춤 한 번 제대로 조져라.",
        "전화 걸어서 12초 내로 받으면 세이프. 실패하면 두 잔 마시는겁니다!": "전화 걸어라. 12초 안에 받으면 살고, 실패하면 두 잔 처마셔라!",
        "지금부터 훈민정음이 시작됩니다! 2잔으로 해제가 가능합니다.": "지금부터 훈민정음이다. 영어 튀어나오면 바로 걸린다. 2잔 내면 풀어준다.",
        "지금부터 3인칭으로 말해야 합니다! 2잔으로 해제가 가능합니다.": "지금부터 3인칭으로만 떠들어라. 2잔 내면 풀어준다.",
        "지금부터 요정이 당신의 잔에 자꾸 스쿠버다이빙을 시도합니다! 2잔으로 해제가 가능합니다.": "지금부터 네 잔에 요정이 처박힌다. 2잔 내면 풀어준다.",
        "지금부터 두 번 터치하셔야 합니다! 2잔으로 해제가 가능합니다.": "지금부터 뭐든 두 번씩 건드려라. 한 번만 하면 바로 걸린다. 2잔 내면 풀어준다.",
        "지금부터 아봉입니다! 아니, 근데, 시발, 진짜를 사용할 수 없게 된다! 2잔으로 해제가 가능합니다.": "지금부터 아봉이다. 아니, 근데, 시발, 진짜 쓰면 바로 걸린다. 2잔 내면 풀어준다.",
        "지금부터 야자타임이다! 이제부터는 누구든지 반말을 써야 한다. 2잔으로 해제가 가능하다.": "지금부터 야자타임이다. 전부 반말 써라. 안 그러면 바로 찍힌다. 2잔 내면 풀어준다.",
        "훈민정음 / 한글만 써서 말해야 한다. 세종대왕 최고.": "훈민정음 / 한글만 써라. 영어 쓰면 바로 털린다.",
        "3인칭 / 더 이상 '나'는 없다. 귀여운 우리만 있을 뿐.": "3인칭 / 나, 너 금지다. 이름 불러가며 떠들어라.",
        "팅커벨 / 당신의 잔에 들어간 요정을 꺼내고 술을 마시자.": "팅커벨 / 잔에 빠진 요정부터 건져라. 그리고 마셔라.",
        "투터치 / 모든 것을 두 번 내려놓지 않은 자, 벌을 받아라.": "투터치 / 뭐든 두 번 건드려라. 한 번만 하면 바로 걸린다.",
        "아봉 / 아니, 근데, 시발, 진짜를 사용할 수 없게 된다!": "아봉 / 아니, 근데, 시발, 진짜 금지다. 입 조심해라.",
        "야자타임 / 이제부터는 누구든지 반말을 써야 한다.": "야자타임 / 전부 반말이다. 존댓말 튀어나오면 바로 걸린다.",
        "주사위컨트롤 프리미엄 발견!": "주사위컨트롤 프리미엄 나왔다.",
        "프리미엄 아이템을 찾았습니다.": "프리미엄 아이템 찾았다. 냉큼 챙겨라.",
        "주사위컨트롤 발견!": "주사위컨트롤 나왔다.",
        "주사위컨트롤 아이템을 찾았습니다.": "주사위컨트롤 아이템 찾았다. 얼른 챙겨라.",
        "턴 효과가 적용되었습니다.": "턴 효과 적용됐다. 얌전히 받아들여라.",
        "지우시겠습니까?": "지울 거냐?",
        "비용은 세 잔입니다.": "세 잔 내라.",
        "켜겠습니까?": "켤 거냐?",
        "끄겠습니까?": "끌 거냐?",
        "창을 닫아 종료": "창 닫고 끝내라.",
        "!!조우!!": "조우다. 술 준비해라.",
        "소환 중...": "소환 중이다. 도망치지 마라.",
        "움직임...": "움직이는 중이다. 잘 봐라.",
        "막힘!": "막혔다. 가만히 있어라.",
        "플레이어 준비...": "플레이어 준비 중이다.",
        "플레이어 종료...": "플레이어 차례 끝났다.",
        "칸 정보": "칸 정보다.",
        "아이템 발견!": "아이템 나왔다.",
        "법 입력 중...": "법 쓰는 중이다.",
        "법 제정 중...": "법 만드는 중이다.",
        "왜 그런지 설명해주세요! 설명하지 못하면 두 잔을 마시면 됩니다.": "왜 그런지 설명해라. 버벅대면 두 잔 처마셔라.",
        "불안한 선택": "카드 하나 골라라.",
        "불안한 선택 변명 타임": "왜 그런지 얼른 씨부려라.",
        "안녕!": "어이, 나왔다.",
        "안뇽!": "인사 끝이다. 마셔라.",
        "잠시만...": "잠깐만 기다려라.",
        "대치 중...": "노려보는 중이다.",
        "턴 효과 발동!": "턴 효과 터졌다.",
        "자는 소주들...": "다 퍼자고 있다.",
        "망치 타임!!!": "망치 타임이다. 얌전히 골라라.",
        "전부 제거": "전부 치워라.",
        "바리케이드 설치": "바리케이드 깔아라.",
        "내리치기!": "내려찍어라.",
        "굴리는 중...": "굴리는 중이다. 입 다물고 봐라.",
        "놓기": "놔라.",
        "주사위 굴리기": "주사위 던져라.",
        "건배!": "건배해라.",
        "흑기사 없나요? 제발요...": "흑기사 없냐? 빨리 나와라...",
        "무인도입니다.": "무인도다. 꼼짝 마라.",
        "탈출하셨습니다! 한 번 더 던지세요": "탈출했다! 한 번 더 던져라.",
    }
    yaja_dynamic_patterns = (
        (re.compile(r"^한 바퀴 완주 적립! 현재 (\d+)잔$"), lambda m: f"한 바퀴 돌았다. 지금 {m.group(1)}잔 쌓였다."),
        (re.compile(r"^적립! 현재 (\d+)잔$"), lambda m: f"적립됐다. 지금 {m.group(1)}잔이다."),
        (re.compile(r"^(\d+)잔을 마셔야 합니다\.$"), lambda m: f"{m.group(1)}잔 마셔라."),
        (re.compile(r"^(\d+)잔을 받게 되었습니다!$"), lambda m: f"{m.group(1)}잔 받게 됐다. 잘 챙겨라."),
        (re.compile(r"^(.+) 이동 중\.\.\.$"), lambda m: f"{m.group(1)} 움직이는 중이다."),
        (re.compile(r"^(.+) 준비\.\.\.$"), lambda m: f"{m.group(1)} 준비 중이다."),
        (re.compile(r"^(.+) 제거 중\.\.\.$"), lambda m: f"{m.group(1)} 치우는 중이다."),
    )
    yaja_phrase_replacements = (
        ("하십시오", "해라"),
        ("하세요", "해라"),
        ("해 주세요", "해라"),
        ("해주세요", "해라"),
        ("내보내줘요", "내보내라"),
        ("수고하세요", "수고해라"),
        ("하셨습니다", "했다"),
        ("되었습니다", "됐다"),
        ("됐습니다", "됐다"),
        ("적용되었습니다", "적용됐다"),
        ("저장했습니다", "저장했다"),
        ("찾았습니다", "찾았다"),
        ("받았습니다", "받았다"),
        ("던지세요", "던져라"),
        ("제정하세요", "제정해라"),
        ("설치하세요", "설치해라"),
        ("입력하세요", "입력해라"),
        ("써야 합니다", "써라"),
        ("말해야 합니다", "말해라"),
        ("마셔야 합니다", "마셔라"),
        ("해야 합니다", "해라"),
        ("가능합니다", "가능하다"),
        ("불가능합니다", "불가능하다"),
        ("필요합니다", "필요하다"),
        ("받습니다", "받는다"),
        ("줍니다", "준다"),
        ("없습니다", "없다"),
        ("있습니다", "있다"),
        ("됩니다", "된다"),
        ("합니다", "한다"),
        ("입니다", "이다"),
        ("이에요", "이다"),
        ("예요", "다"),
        ("줘요", "줘라"),
        ("주세요", "줘라"),
        ("합시다", "하자"),
        ("하죠", "한다"),
    )

    def _is_yaja_time_active() -> bool:
        return bool(turn_effect_states.get("yaja", False))

    def _yajaify_system_line(line: object) -> str:
        text = str(line).strip()
        if not text:
            return ""
        exact = yaja_exact_messages.get(text)
        if exact is not None:
            return exact
        for pattern, repl in yaja_dynamic_patterns:
            match = pattern.fullmatch(text)
            if match is not None:
                return repl(match)
        transformed = text
        for old, new in yaja_phrase_replacements:
            transformed = transformed.replace(old, new)
        transformed = re.sub(r"인가요\?$", "이냐?", transformed)
        transformed = re.sub(r"나요\?$", "냐?", transformed)
        return transformed

    def _system_message_text(text: object) -> str:
        raw_text = str(text)
        if (not raw_text) or (not _is_yaja_time_active()):
            return raw_text
        return "\n".join(_yajaify_system_line(line) for line in raw_text.splitlines())

    temp_effect_turns: dict[str, int] = {name: 0 for name in temp_effect_names}
    temp_effect_activation_pulse_start_ms: dict[str, int] = {name: -1 for name in temp_effect_names}
    temp_effect_activation_pulse_duration_ms = int(260 / ANIMATION_SPEED)
    dice_control_modes: tuple[str, ...] = ("off", "on", "premium")
    dice_control_mode_index = 0
    dice_control_mode = dice_control_modes[dice_control_mode_index]
    dice_control_ui_progress = 0.0
    dice_control_ui_anim_start_ms = -1
    dice_control_ui_anim_from = 0.0
    dice_control_ui_anim_to = 0.0
    dice_control_ui_anim_duration_ms = int(260 / ANIMATION_SPEED)
    dice_pop_start_ms = -1
    dice_pop_duration_ms = int(320 / ANIMATION_SPEED)
    dice_pop_scale_peak = 0.24
    dice_shuffle_pulse_start_ms = -1
    dice_shuffle_pulse_duration_ms = int(120 / ANIMATION_SPEED)
    dice_shuffle_pulse_scale_peak = 0.065
    premium_segment_flash_start_ms = -1
    premium_segment_flash_duration_ms = int(420 / ANIMATION_SPEED)
    premium_segment_flash_segment = -1
    landed_info_popup_active = False
    landed_info_popup_cell_idx = 1
    landed_info_popup_title_override = ""
    landed_info_popup_description = ""
    landed_info_popup_apply_effects = True
    landed_info_popup_start_ms = 0
    landed_info_popup_fade_duration_ms = int(240 / ANIMATION_SPEED)
    landed_info_popup_delay_ms = 1000
    landed_info_popup_pending_cell_idx: int | None = None
    landed_info_popup_resume_phase = "PlayerPostMove"
    dice_item_popup_active = False
    dice_item_popup_mode = ""
    cah_probability_base = 0.10
    cah_probability = cah_probability_base
    cah_probability_step = 0.075
    cah_popup_stage = ""
    cah_popup_question = ""
    cah_popup_choices: list[str] = []
    cah_popup_selected_choice = ""
    cah_popup_message = "왜 그런지 설명해주세요! 설명하지 못하면 두 잔을 마시면 됩니다."
    cah_popup_return_phase = "PlayerPostMove"
    meet_popup_active = False
    meet_popup_start_ms = 0
    meet_greeting_active = False
    meet_greeting_start_ms = 0
    meet_greeting_duration_ms = int(900 / ANIMATION_SPEED)
    meet_popup_followup_delay_ms = 1000
    meet_popup_enemy_ids: set[int] = set()
    meet_popup_enemy_count = 0
    meet_popup_has_angry = False
    meet_popup_return_phase = "Throw"
    meet_popup_message = ""
    meet_popup_messages_by_count: dict[int, tuple[str, ...]] = {
        1: (
            "마셔라 마셔!",
            "흑기사 하실 분?",
            "누가 술을 마셔~",
            "술이 들어간다 쭉 쭉쭉 쭉쭉",
            "흑기사 없나요?",
        ),
        2: (
            "안됐네",
            "두잔정도면 거뜬하지",
            "한 잔은 옆친구가 마셔주자",
            "부럽다 나도 줘라",
            "흑기사 없나요? 제발요...",
        ),
        3: (
            "힘내라",
            "잘가라",
            "기억할게",
            "어우....",
        ),
        4: ("술의 왕",),
    }
    active_law_text = ""
    law_input_buffer = ""
    law_input_max_chars = 38
    law_text_input_enabled = False
    law_delete_confirm_active = False
    law_submit_wait_until_ms = 0
    debug_mode_enabled = False

    def _add_saved_drink(now_ms: int, source: str) -> None:
        nonlocal saved_drink_counter, saved_drink_banner_until_ms, saved_drink_banner_text
        nonlocal saved_drink_counter_pulse_start_ms
        saved_drink_counter = max(0, int(saved_drink_counter)) + 1
        saved_drink_counter_pulse_start_ms = now_ms
        if source == "lap":
            saved_drink_banner_text = f"한 바퀴 완주 적립! 현재 {saved_drink_counter}잔"
        else:
            saved_drink_banner_text = f"적립! 현재 {saved_drink_counter}잔"
        saved_drink_banner_until_ms = now_ms + int(1200 / ANIMATION_SPEED)
        _play_sound("lap_pass" if source == "lap" else "saved_drink_add")

    def _set_law_text_input_enabled(enabled: bool) -> None:
        nonlocal law_text_input_enabled
        if enabled and (not law_text_input_enabled):
            pg.key.start_text_input()
            law_text_input_enabled = True
            return
        if (not enabled) and law_text_input_enabled:
            pg.key.stop_text_input()
            law_text_input_enabled = False

    def _begin_law_input(now_ms: int) -> None:
        nonlocal current_phase, phase_timer_start_ms, is_charging, law_input_buffer
        nonlocal law_delete_confirm_active
        law_input_buffer = ""
        law_delete_confirm_active = False
        _set_law_text_input_enabled(True)
        current_phase = "LawInput"
        phase_timer_start_ms = now_ms
        is_charging = False
        _play_sound("popup_open")

    def _finish_law_input(now_ms: int, *, submit: bool) -> None:
        nonlocal current_phase, phase_timer_start_ms, active_law_text, law_input_buffer
        nonlocal law_submit_wait_until_ms
        if submit:
            sanitized = _sanitize_law_text(law_input_buffer)
            if sanitized:
                # 새 법을 등록하면 기존 법을 자동 교체(삭제)한다.
                active_law_text = sanitized
                _play_sound("hammer_hit")
                law_input_buffer = ""
                _set_law_text_input_enabled(False)
                current_phase = "LawInputSubmitDelay"
                phase_timer_start_ms = now_ms
                law_submit_wait_until_ms = now_ms + max(0, _get_sound_length_ms("hammer_hit"))
                return
        else:
            _play_sound("ui_cancel")
        law_input_buffer = ""
        _set_law_text_input_enabled(False)
        if _try_begin_player_meet(now_ms):
            return
        current_phase = "PlayerPostMove"
        phase_timer_start_ms = now_ms

    def _open_law_delete_confirm(now_ms: int) -> None:
        nonlocal law_delete_confirm_active, phase_timer_start_ms
        if not _sanitize_law_text(active_law_text):
            return
        law_delete_confirm_active = True
        phase_timer_start_ms = now_ms
        _play_sound("popup_open")

    def _close_law_delete_confirm() -> None:
        nonlocal law_delete_confirm_active
        if law_delete_confirm_active:
            _play_sound("popup_close")
        law_delete_confirm_active = False

    def _is_debug_toggle_event(event: pg.event.Event) -> bool:
        if event.type != pg.KEYDOWN:
            return False
        mods = int(getattr(event, "mod", 0))
        if not ((mods & pg.KMOD_GUI) and (mods & pg.KMOD_ALT)):
            return False
        if getattr(event, "scancode", -1) == getattr(pg, "KSCAN_E", -9999):
            return True
        if getattr(event, "key", None) == pg.K_e:
            return True
        event_unicode = str(getattr(event, "unicode", ""))
        return event_unicode in ("e", "E", "ㄷ")

    def _open_turn_effect_toggle_confirm(effect_name: str, now_ms: int) -> None:
        nonlocal turn_effect_toggle_confirm_active, turn_effect_toggle_confirm_effect
        nonlocal turn_effect_toggle_confirm_target_state, phase_timer_start_ms, is_charging
        if effect_name not in turn_effect_states:
            return
        turn_effect_toggle_confirm_active = True
        turn_effect_toggle_confirm_effect = effect_name
        turn_effect_toggle_confirm_target_state = not turn_effect_states.get(effect_name, False)
        phase_timer_start_ms = now_ms
        is_charging = False
        _play_sound("popup_open")

    def _close_turn_effect_toggle_confirm() -> None:
        nonlocal turn_effect_toggle_confirm_active, turn_effect_toggle_confirm_effect
        nonlocal turn_effect_toggle_confirm_target_state
        if turn_effect_toggle_confirm_active:
            _play_sound("popup_close")
        turn_effect_toggle_confirm_active = False
        turn_effect_toggle_confirm_effect = ""
        turn_effect_toggle_confirm_target_state = False

    def _confirm_turn_effect_toggle(now_ms: int) -> None:
        effect_name = turn_effect_toggle_confirm_effect
        if (not turn_effect_toggle_confirm_active) or effect_name not in turn_effect_states:
            _close_turn_effect_toggle_confirm()
            return
        turn_effect_states[effect_name] = bool(turn_effect_toggle_confirm_target_state)
        turn_effect_toggle_pulse_start_ms[effect_name] = now_ms
        turn_effect_manual_toggle_costs[effect_name] = (
            max(2, int(turn_effect_manual_toggle_costs.get(effect_name, 2))) + 1
        )
        _play_sound("turn_effect_on" if turn_effect_states[effect_name] else "turn_effect_off")
        _close_turn_effect_toggle_confirm()

    def _activate_temp_effect(effect_name: str, now_ms: int) -> None:
        if effect_name not in temp_effect_turns:
            return
        temp_effect_turns[effect_name] = max(0, int(temp_effect_turns.get(effect_name, 0))) + TEMP_EFFECT_DURATION_TURNS
        temp_effect_activation_pulse_start_ms[effect_name] = now_ms
        _play_sound("temp_effect_gain")

    def _consume_temp_effect_turns() -> None:
        for name in temp_effect_names:
            turns_left = max(0, int(temp_effect_turns.get(name, 0)))
            if turns_left > 0:
                temp_effect_turns[name] = turns_left - 1

    def _get_dice_control_ui_progress(now_ms: int) -> float:
        nonlocal dice_control_ui_progress
        nonlocal dice_control_ui_anim_start_ms, dice_control_ui_anim_from, dice_control_ui_anim_to
        if dice_control_ui_anim_start_ms < 0:
            return max(0.0, min(1.0, dice_control_ui_progress))
        elapsed = max(0, now_ms - dice_control_ui_anim_start_ms)
        duration = max(1, dice_control_ui_anim_duration_ms)
        if elapsed >= duration:
            dice_control_ui_progress = dice_control_ui_anim_to
            dice_control_ui_anim_start_ms = -1
            return max(0.0, min(1.0, dice_control_ui_progress))
        t = elapsed / float(duration)
        eased = ease_out_cubic(t)
        dice_control_ui_progress = dice_control_ui_anim_from + (
            (dice_control_ui_anim_to - dice_control_ui_anim_from) * eased
        )
        return max(0.0, min(1.0, dice_control_ui_progress))

    def _set_dice_control_ui_target(show_gauge: bool, now_ms: int) -> None:
        nonlocal dice_control_ui_progress
        nonlocal dice_control_ui_anim_start_ms, dice_control_ui_anim_from, dice_control_ui_anim_to
        target = 1.0 if show_gauge else 0.0
        current = _get_dice_control_ui_progress(now_ms)
        if abs(current - target) < 1e-5:
            dice_control_ui_progress = target
            dice_control_ui_anim_start_ms = -1
            dice_control_ui_anim_from = target
            dice_control_ui_anim_to = target
            return
        dice_control_ui_anim_start_ms = now_ms
        dice_control_ui_anim_from = current
        dice_control_ui_anim_to = target

    def _set_dice_control_mode(mode: str, now_ms: int) -> None:
        nonlocal dice_control_mode, dice_control_mode_index
        nonlocal is_charging, current_gauge, gauge_dir
        nonlocal premium_segment_flash_start_ms, premium_segment_flash_segment
        next_mode = str(mode).strip().lower()
        if next_mode not in dice_control_modes:
            next_mode = "off"
        dice_control_mode_index = dice_control_modes.index(next_mode)
        dice_control_mode = next_mode
        is_charging = False
        current_gauge = 0
        gauge_dir = 1
        premium_segment_flash_start_ms = -1
        premium_segment_flash_segment = -1
        if dice_control_mode == "premium":
            # 프리미엄 대기 상태도 고정 숫자 대신 셔플 대기 느낌을 유지한다.
            _set_dice_face(random.randint(1, 6), now_ms, pulse_on_change=False)
        _set_dice_control_ui_target(dice_control_mode != "off", now_ms)

    def _set_dice_face(face: int, now_ms: int, *, pulse_on_change: bool) -> None:
        nonlocal dice_value, dice_shuffle_pulse_start_ms
        clamped = max(1, min(6, int(face)))
        changed = clamped != dice_value
        dice_value = clamped
        if pulse_on_change and changed:
            dice_shuffle_pulse_start_ms = now_ms

    def _start_turn_effect_notice(effect_name: str, now_ms: int, resume_phase: str) -> None:
        nonlocal current_phase, phase_timer_start_ms, is_charging
        nonlocal turn_effect_notice_active, turn_effect_notice_effect, turn_effect_notice_message
        nonlocal turn_effect_notice_resume_phase
        name = effect_name if effect_name in turn_effect_names else random.choice(turn_effect_names)
        turn_effect_notice_active = True
        turn_effect_notice_effect = name
        turn_effect_notice_message = turn_effect_activation_messages.get(name, "")
        turn_effect_notice_resume_phase = resume_phase
        current_phase = "TurnEffectNotice"
        phase_timer_start_ms = now_ms
        is_charging = False
        _play_sound("turn_effect_notice")

    def _confirm_turn_effect_notice(now_ms: int) -> None:
        nonlocal current_phase, phase_timer_start_ms
        nonlocal turn_effect_notice_active, turn_effect_notice_effect, turn_effect_notice_message
        nonlocal turn_effect_notice_resume_phase
        nonlocal step_from_position, step_to_position, step_path_points, step_start_ms, step_duration_ms
        if not turn_effect_notice_active:
            return
        _play_sound("popup_close")
        resume_phase = turn_effect_notice_resume_phase or "Throw"
        turn_effect_notice_active = False
        turn_effect_notice_effect = ""
        turn_effect_notice_message = ""
        turn_effect_notice_resume_phase = "Throw"
        if resume_phase == "Move":
            if move_left > 0:
                current_phase = "Move"
                step_from_position = token_position
                step_to_position, step_path_points = _next_player_step(step_from_position, first_step_of_turn=False)
                step_start_ms = now_ms
                step_duration_ms = compute_step_duration_ms(move_total, move_left)
                phase_timer_start_ms = now_ms
            else:
                _resolve_player_landed_cell(now_ms)
            return
        current_phase = resume_phase
        phase_timer_start_ms = now_ms

    def _activate_random_turn_effect(now_ms: int, resume_phase: str = "Throw") -> str:
        candidates = [name for name in turn_effect_names if not turn_effect_states.get(name, False)]
        picked = random.choice(candidates if candidates else list(turn_effect_names))
        turn_effect_states[picked] = True
        turn_effect_toggle_pulse_start_ms[picked] = now_ms
        _start_turn_effect_notice(picked, now_ms, resume_phase)
        return picked

    def _premium_gauge_value() -> int:
        ratio = min(max(current_gauge / float(max(1, max_gauge)), 0.0), 1.0)
        return max(1, min(6, int(ratio * 6.0) + 1))

    def _start_landed_info_popup(
        cell_idx: int,
        now_ms: int,
        *,
        title_override: str = "",
        forced_description: str = "",
        apply_effects: bool = True,
        resume_phase_if_no_effect: str = "PlayerPostMove",
        play_open_sound: bool = True,
    ) -> None:
        nonlocal current_phase, phase_timer_start_ms, is_charging
        nonlocal selected_cell_info_idx, selected_cell_info_description
        nonlocal landed_info_popup_active, landed_info_popup_cell_idx, landed_info_popup_title_override
        nonlocal landed_info_popup_description, landed_info_popup_apply_effects
        nonlocal landed_info_popup_start_ms, landed_info_popup_resume_phase
        landed_info_popup_active = True
        landed_info_popup_cell_idx = max(1, min(34, int(cell_idx)))
        landed_info_popup_title_override = str(title_override).strip()
        landed_info_popup_apply_effects = bool(apply_effects)
        landed_info_popup_resume_phase = str(resume_phase_if_no_effect).strip() or "PlayerPostMove"
        landed_info_popup_start_ms = now_ms

        forced_desc_text = str(forced_description).strip()
        if forced_desc_text:
            landed_info_popup_description = forced_desc_text
        elif landed_info_popup_cell_idx == selected_cell_info_idx and selected_cell_info_description:
            landed_info_popup_description = selected_cell_info_description
        else:
            first_visit = landed_info_popup_cell_idx not in landed_cell_visit_history
            landed_info_popup_description = _draw_cell_description(
                landed_info_popup_cell_idx,
                prefer_first=first_visit,
            )
        if landed_info_popup_cell_idx == SAVED_DRINK_PAYOUT_CELL_1B:
            payout_msg = f"{max(0, int(saved_drink_counter))}잔을 받게 되었습니다!"
            if landed_info_popup_description:
                landed_info_popup_description = f"{landed_info_popup_description}\n{payout_msg}"
            else:
                landed_info_popup_description = payout_msg
            _play_sound("saved_drink_payout")
        elif play_open_sound:
            _play_sound("popup_open")
        current_phase = "CellInfoPopup"
        phase_timer_start_ms = now_ms
        is_charging = False

    def _confirm_landed_info_popup(now_ms: int) -> None:
        nonlocal current_phase, phase_timer_start_ms
        nonlocal landed_info_popup_active, landed_info_popup_cell_idx, landed_info_popup_title_override
        nonlocal landed_info_popup_apply_effects, landed_info_popup_resume_phase
        if not landed_info_popup_active:
            return
        _play_sound("popup_close")
        landed_info_popup_active = False
        landed_info_popup_title_override = ""
        landed_cell = max(1, int(landed_info_popup_cell_idx))
        if not landed_info_popup_apply_effects:
            landed_info_popup_apply_effects = True
            current_phase = landed_info_popup_resume_phase or "PlayerPostMove"
            landed_info_popup_resume_phase = "PlayerPostMove"
            phase_timer_start_ms = now_ms
            return
        landed_info_popup_apply_effects = True
        landed_info_popup_resume_phase = "PlayerPostMove"
        _resolve_player_landed_cell_effects(now_ms, landed_cell)

    def _roll_dice_item_popup_mode() -> str | None:
        roll = random.random()
        if roll < DICE_CONTROL_PREMIUM_ITEM_FIND_CHANCE:
            return "premium"
        if roll < (DICE_CONTROL_PREMIUM_ITEM_FIND_CHANCE + DICE_CONTROL_ITEM_FIND_CHANCE):
            return "on"
        return None

    def _start_dice_item_popup(mode: str, now_ms: int) -> bool:
        nonlocal current_phase, phase_timer_start_ms, is_charging
        nonlocal dice_item_popup_active, dice_item_popup_mode
        popup_mode = str(mode).strip().lower()
        if popup_mode not in ("on", "premium"):
            return False
        dice_item_popup_active = True
        dice_item_popup_mode = popup_mode
        current_phase = "DiceItemPopup"
        phase_timer_start_ms = now_ms
        is_charging = False
        _play_sound("popup_open")
        return True

    def _continue_landed_popup_sequence(now_ms: int) -> None:
        nonlocal landed_info_popup_pending_cell_idx
        pending_idx = (
            landed_info_popup_pending_cell_idx
            if landed_info_popup_pending_cell_idx is not None
            else (token_position + 1)
        )
        # 시작 칸 도착 보상은 랜덤 아이템 팝업보다 우선해서 확정 프리미엄을 준다.
        if pending_idx == 1 and _start_dice_item_popup("premium", now_ms):
            return
        found_mode = _roll_dice_item_popup_mode()
        if found_mode is not None and _start_dice_item_popup(found_mode, now_ms):
            return
        landed_info_popup_pending_cell_idx = None
        _start_landed_info_popup(pending_idx, now_ms)

    def _confirm_dice_item_popup(now_ms: int) -> None:
        nonlocal dice_item_popup_active, dice_item_popup_mode, landed_info_popup_pending_cell_idx
        if not dice_item_popup_active:
            return
        _play_sound("popup_close")
        dice_item_popup_active = False
        dice_item_popup_mode = ""
        pending_idx = (
            landed_info_popup_pending_cell_idx
            if landed_info_popup_pending_cell_idx is not None
            else (token_position + 1)
        )
        landed_info_popup_pending_cell_idx = None
        _start_landed_info_popup(pending_idx, now_ms)

    def _start_cah_popup(now_ms: int, return_phase: str = "PlayerPostMove") -> bool:
        nonlocal current_phase, phase_timer_start_ms, is_charging
        nonlocal cah_popup_stage, cah_popup_question, cah_popup_choices, cah_popup_selected_choice
        nonlocal cah_popup_return_phase
        if (not cah_questions) or len(cah_answers) < 4:
            return False
        cah_popup_question = random.choice(cah_questions)
        cah_popup_choices = random.sample(cah_answers, 4)
        cah_popup_selected_choice = ""
        cah_popup_stage = "choice"
        cah_popup_return_phase = str(return_phase).strip() or "PlayerPostMove"
        current_phase = "CAHChoicePopup"
        phase_timer_start_ms = now_ms
        is_charging = False
        _play_sound("popup_open")
        return True

    def _select_cah_choice(choice_idx: int, now_ms: int) -> None:
        nonlocal current_phase, phase_timer_start_ms, cah_popup_stage, cah_popup_selected_choice
        if cah_popup_stage != "choice":
            return
        if not (0 <= choice_idx < len(cah_popup_choices)):
            return
        cah_popup_selected_choice = cah_popup_choices[choice_idx]
        cah_popup_stage = "explain"
        current_phase = "CAHExplainPopup"
        phase_timer_start_ms = now_ms
        _play_sound("ui_confirm")

    def _confirm_cah_popup(now_ms: int) -> None:
        nonlocal current_phase, phase_timer_start_ms
        nonlocal cah_popup_stage, cah_popup_question, cah_popup_choices, cah_popup_selected_choice
        nonlocal cah_popup_return_phase
        if cah_popup_stage not in ("choice", "explain"):
            return
        _play_sound("popup_close")
        cah_popup_stage = ""
        cah_popup_question = ""
        cah_popup_choices = []
        cah_popup_selected_choice = ""
        current_phase = cah_popup_return_phase or "PlayerPostMove"
        cah_popup_return_phase = "PlayerPostMove"
        phase_timer_start_ms = now_ms

    def _maybe_trigger_cah_popup(now_ms: int, return_phase: str = "PlayerPostMove") -> bool:
        nonlocal cah_probability, pending_move_total, move_total, move_left
        if (not cah_questions) or len(cah_answers) < 4:
            return False
        if random.random() >= cah_probability:
            cah_probability = min(1.0, cah_probability + cah_probability_step)
            return False
        cah_probability = cah_probability_base
        pending_move_total = 0
        move_total = 0
        move_left = 0
        return _start_cah_popup(now_ms, return_phase=return_phase)

    def _start_meet_popup(target_ids: set[int], now_ms: int, return_phase: str) -> bool:
        nonlocal current_phase, phase_timer_start_ms, is_charging
        nonlocal meet_popup_active, meet_popup_start_ms, meet_greeting_active, meet_greeting_start_ms, meet_popup_enemy_ids
        nonlocal meet_popup_enemy_count, meet_popup_has_angry, meet_popup_return_phase, meet_popup_message
        selected_ids, drink_total, has_angry = _select_meet_enemy_ids(target_ids)
        if not selected_ids:
            return False
        meet_popup_active = False
        meet_popup_start_ms = 0
        meet_greeting_active = True
        meet_greeting_start_ms = now_ms
        meet_popup_enemy_ids = set(selected_ids)
        meet_popup_enemy_count = drink_total
        meet_popup_has_angry = has_angry
        meet_popup_return_phase = return_phase
        msg_key = meet_popup_enemy_count if meet_popup_enemy_count in meet_popup_messages_by_count else 3
        msg_pool = meet_popup_messages_by_count.get(msg_key, ("건배!",))
        if isinstance(msg_pool, str):
            meet_popup_message = msg_pool
        else:
            meet_popup_message = random.choice(msg_pool) if msg_pool else "건배!"
        current_phase = "MeetGreeting"
        phase_timer_start_ms = now_ms
        is_charging = False
        _play_sound("meet_red" if has_angry else "meet_green", track_key="meet_popup")
        return True

    def _confirm_meet_popup(now_ms: int) -> None:
        nonlocal current_phase, phase_timer_start_ms, current_meeting_blue_ids
        nonlocal meet_popup_active, meet_greeting_active, meet_popup_enemy_ids, meet_popup_enemy_count, meet_popup_has_angry, meet_popup_return_phase
        nonlocal meet_popup_message
        nonlocal landed_info_popup_pending_cell_idx
        if not meet_popup_active:
            return
        _stop_tracked_sound("meet_popup")
        _play_sound("popup_close")
        _play_sound("soju_remove")
        for idx in sorted(meet_popup_enemy_ids, reverse=True):
            _remove_blue_by_index(idx)
        meet_popup_active = False
        meet_greeting_active = False
        meet_popup_enemy_ids.clear()
        meet_popup_enemy_count = 0
        meet_popup_has_angry = False
        meet_popup_message = ""
        current_meeting_blue_ids = _current_meeting_blue_ids()
        if meet_popup_return_phase == "ShowCellInfoPopup":
            if landed_info_popup_pending_cell_idx is None:
                landed_info_popup_pending_cell_idx = token_position + 1
            current_phase = "MeetPopupFollowupDelay"
            phase_timer_start_ms = now_ms
            return
        current_phase = meet_popup_return_phase
        phase_timer_start_ms = now_ms

    def _enemy_anim_speed_multiplier() -> float:
        enemy_count = max(1, len(blue_tokens))
        reference = float(max(1, ENEMY_ANIM_REFERENCE_COUNT))
        extra_ratio = max(0.0, float(enemy_count - 1) / reference)
        proportional_mul = ENEMY_ANIM_BASE_MULTIPLIER * (1.0 + (extra_ratio * 0.85))
        return max(1.0, proportional_mul)

    def _enemy_phase_duration(base_ms: int, min_ms: int = 40) -> int:
        speed_mul = max(1.0, _enemy_anim_speed_multiplier())
        return max(max(1, int(min_ms)), int(round(base_ms / speed_mul)))

    def _register_blue_spawn(token_i: int, now_ms: int, stagger_ms: int = 0) -> None:
        if not (0 <= token_i < len(blue_tokens)):
            return
        blue_spawn_effects.append(
            {
                "token_i": float(token_i),
                "start_ms": float(now_ms + max(0, int(stagger_ms))),
                "duration_ms": float(_enemy_phase_duration(enemy_spawn_base_ms, min_ms=120)),
            }
        )

    _initial_spawn_ms = pg.time.get_ticks()
    for _spawn_i in range(len(blue_tokens)):
        _register_blue_spawn(_spawn_i, _initial_spawn_ms, stagger_ms=36 * _spawn_i)

    player_outer_count = len(board_path)

    def _player_cell_xy(player_pos: int) -> tuple[float, float]:
        pos = cell_info_points.get(player_pos + 1)
        if pos is not None:
            return pos
        return board_path[player_pos % max(1, player_outer_count)]

    def _next_player_step(from_pos: int, first_step_of_turn: bool) -> tuple[int, list[tuple[float, float]] | None]:
        # p4/p10에서 "멈춘 뒤" 다음 이동 시작 시에만 지름길 진입.
        if first_step_of_turn and from_pos == 3:
            return 24, None  # p4 -> p25
        if first_step_of_turn and from_pos == 9:
            return 29, None  # p10 -> p30

        # 지름길 내부는 한 칸씩 고정 경로로 이동.
        if from_pos == 24:
            return 25, None
        if from_pos == 25:
            return 26, None
        if from_pos == 26:
            return 27, None
        if from_pos == 27:
            return 28, None
        if from_pos == 28:
            return 15, None  # p29 -> p16
        if from_pos == 29:
            return 30, None
        if from_pos == 30:
            return 31, None
        if from_pos == 31:
            return 32, None
        if from_pos == 32:
            return 33, None
        if from_pos == 33:
            return 21, None  # p34 -> p22

        return (from_pos + 1) % player_outer_count, None

    def _preview_path_cells(start_pos: int, steps: int, *, first_step_of_turn: bool) -> list[int]:
        positions: list[int] = []
        cur = start_pos
        for i in range(max(0, steps)):
            use_first_step_rule = first_step_of_turn if i == 0 else False
            nxt, _ = _next_player_step(cur, first_step_of_turn=use_first_step_rule)
            positions.append(nxt)
            cur = nxt
        return positions

    def _begin_player_pre_move(now_ms: int) -> None:
        nonlocal current_phase, move_total, move_left, pending_move_total, phase_timer_start_ms, is_charging
        nonlocal island_escape_pending_reroll
        if pending_move_total > 0:
            if token_position != (ISLAND_CELL_1B - 1):
                island_escape_pending_reroll = False
            # 무인도(p7)에 갇힌 상태에서는 6이 나와야 탈출 가능하다.
            if token_position == (ISLAND_CELL_1B - 1):
                if island_escape_pending_reroll:
                    island_escape_pending_reroll = False
                else:
                    if int(pending_move_total) != 6:
                        island_desc = _draw_cell_description(ISLAND_CELL_1B, prefer_first=True)
                        if not island_desc:
                            island_desc = "무인도입니다."
                        pending_move_total = 0
                        _play_sound("island_escape_fail")
                        _start_landed_info_popup(
                            ISLAND_CELL_1B,
                            now_ms,
                            title_override="탈출 실패!",
                            forced_description=island_desc,
                            apply_effects=False,
                        )
                        return
                    # 6으로 탈출 성공 시 즉시 6칸 이동하지 않고, 다음 1회 굴림만 정상 이동한다.
                    island_escape_pending_reroll = True
                    pending_move_total = 0
                    _play_sound("island_escape_success")
                    _start_landed_info_popup(
                        ISLAND_CELL_1B,
                        now_ms,
                        forced_description="탈출하셨습니다! 한 번 더 던지세요",
                        apply_effects=False,
                        resume_phase_if_no_effect="Throw",
                        play_open_sound=False,
                    )
                    return
            current_phase = "PlayerPreMove"
            move_total = pending_move_total
            move_left = pending_move_total
            pending_move_total = 0
            phase_timer_start_ms = now_ms
            is_charging = False
        else:
            current_phase = "Throw"

    def _is_enemy_animation_phase(phase_name: str) -> bool:
        return phase_name in ("BluePreMove", "InnerMove", "BlueSleep", "BluePostMove", "BlueStun")

    def _begin_next_blue_pre_move(now_ms: int) -> None:
        nonlocal current_phase, phase_timer_start_ms
        nonlocal blue_active_token_i, blue_active_order, blue_active_steps_left, blue_active_mode
        nonlocal blue_sleep_duration_ms, blue_sleep_batch_token_ids, blue_stun_recovered_this_turn
        nonlocal blue_sleep_sound_until_ms
        while blue_move_queue:
            head = blue_move_queue.pop(0)
            mode = str(head["mode"])
            # 기절은 적 턴에서 표시/대기 없이 즉시 소모한다.
            if mode == "stun":
                ti = int(head["token_i"])
                if 0 <= ti < len(blue_tokens):
                    blue_stun_recovered_this_turn.add(ti)
                continue
            if mode == "sleep":
                sleep_batch = [int(head["token_i"])]
                remain_queue: list[dict[str, int | str]] = []
                for item in blue_move_queue:
                    if str(item.get("mode", "")) == "sleep":
                        sleep_batch.append(int(item["token_i"]))
                    else:
                        remain_queue.append(item)
                blue_move_queue[:] = remain_queue
                blue_sleep_batch_token_ids = [i for i in sleep_batch if 0 <= i < len(blue_tokens)]
                if not blue_sleep_batch_token_ids:
                    continue
                blue_active_token_i = int(blue_sleep_batch_token_ids[0])
                blue_active_order = int(head["order"])
                blue_active_mode = mode
                blue_active_steps_left = 0
                blue_sleep_duration_ms = int(
                    round(random.uniform(*SOJU_SLEEP_DURATION_RANGE_SEC) * 1000.0)
                )
                blue_sleep_sound_until_ms = now_ms + blue_sleep_duration_ms
                current_phase = "BlueSleep"
                phase_timer_start_ms = now_ms
                _play_loop_sound("soju_sleep")
                return
            blue_sleep_batch_token_ids = []
            blue_active_token_i = int(head["token_i"])
            blue_active_order = int(head["order"])
            blue_active_mode = mode
            blue_active_steps_left = int(head["steps"])
            current_phase = "BluePreMove"
            phase_timer_start_ms = now_ms
            return
        blue_active_token_i = None
        blue_active_order = 0
        blue_active_steps_left = 0
        blue_active_mode = "move"
        blue_sleep_batch_token_ids = []
        blue_sleep_sound_until_ms = 0
        current_phase = "Throw"

    def _build_blue_action(order: int, token_i: int, force_move: bool = False) -> dict[str, int | str]:
        if force_move:
            return {"order": order, "token_i": token_i, "mode": "move", "steps": random.choice((1, 2, 3))}
        if 0 <= token_i < len(blue_stun_turns) and blue_stun_turns[token_i] > 0:
            blue_stun_turns[token_i] -= 1
            return {"order": order, "token_i": token_i, "mode": "stun", "steps": 0}
        if random.random() < SOJU_SLEEP_CHANCE:
            return {"order": order, "token_i": token_i, "mode": "sleep", "steps": 0}
        return {"order": order, "token_i": token_i, "mode": "move", "steps": random.choice((1, 2, 3))}

    def _prioritize_blue_turn_actions(
        actions: list[dict[str, int | str]],
    ) -> list[dict[str, int | str]]:
        sleep_actions = [item for item in actions if str(item.get("mode", "")) == "sleep"]
        other_actions = [item for item in actions if str(item.get("mode", "")) != "sleep"]
        return sleep_actions + other_actions

    def _next_blue_order() -> int:
        return max((int(x["order"]) for x in blue_move_queue), default=0) + 1

    def _enqueue_blue_for_current_turn(token_i: int, force_move: bool = False) -> None:
        blue_move_queue.append(_build_blue_action(_next_blue_order(), token_i, force_move=force_move))
        blue_move_queue[:] = _prioritize_blue_turn_actions(blue_move_queue)

    def _pick_inner_cell(mouse: tuple[int, int]) -> int | None:
        mx, my = mouse
        best_idx = None
        best_d2 = float("inf")
        for i, (x, y) in enumerate(inner_path):
            dx = mx - x
            dy = my - y
            d2 = (dx * dx) + (dy * dy)
            if d2 < best_d2:
                best_idx = i
                best_d2 = d2
        if best_idx is None:
            return None
        if best_d2 <= float(inner_pick_radius * inner_pick_radius):
            return int(best_idx)
        return None

    def _edge_midpoint(edge_idx: int) -> tuple[float, float]:
        a = board_path[edge_idx % len(board_path)]
        b = board_path[(edge_idx + 1) % len(board_path)]
        return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)

    def _pick_outer_edge(mouse: tuple[int, int]) -> int | None:
        mx, my = mouse
        best_idx = None
        best_d2 = float("inf")
        for i in range(len(board_path)):
            x, y = _edge_midpoint(i)
            dx = mx - x
            dy = my - y
            d2 = (dx * dx) + (dy * dy)
            if d2 < best_d2:
                best_idx = i
                best_d2 = d2
        if best_idx is None:
            return None
        if best_d2 <= float(outer_pick_radius * outer_pick_radius):
            return int(best_idx)
        return None

    def _pick_cell_info_idx(mouse: tuple[int, int]) -> int | None:
        mx, my = mouse
        best_idx: int | None = None
        best_d2 = float("inf")
        pick_radius = max(24, int(board_rect.w * 0.05))
        for cell_idx, (x, y) in cell_info_points.items():
            dx = mx - x
            dy = my - y
            d2 = (dx * dx) + (dy * dy)
            if d2 < best_d2:
                best_idx = cell_idx
                best_d2 = d2
        if best_idx is None:
            return None
        if best_d2 <= float(pick_radius * pick_radius):
            return int(best_idx)
        return None

    def _retarget_queue_to_stun(token_i: int) -> None:
        for item in blue_move_queue:
            if int(item["token_i"]) == token_i:
                item["mode"] = "stun"
                item["steps"] = 0

    def _remove_blue_by_index(token_i: int) -> None:
        nonlocal blue_active_token_i, current_meeting_blue_ids, blue_spawn_effects, blue_sleep_batch_token_ids
        nonlocal blue_stun_recovered_this_turn
        if not (0 <= token_i < len(blue_tokens)):
            return
        blue_tokens.pop(token_i)
        if 0 <= token_i < len(blue_token_types):
            blue_token_types.pop(token_i)
        if 0 <= token_i < len(blue_token_names):
            blue_token_names.pop(token_i)
        if 0 <= token_i < len(blue_token_hover_states):
            blue_token_hover_states.pop(token_i)
        blue_stun_turns.pop(token_i)

        fixed_queue: list[dict[str, int | str]] = []
        for item in blue_move_queue:
            ti = int(item["token_i"])
            if ti == token_i:
                continue
            if ti > token_i:
                item["token_i"] = ti - 1
            fixed_queue.append(item)
        blue_move_queue[:] = fixed_queue

        if blue_active_token_i is not None:
            if blue_active_token_i == token_i:
                blue_active_token_i = None
            elif blue_active_token_i > token_i:
                blue_active_token_i -= 1

        fixed_sleep_batch: list[int] = []
        for ti in blue_sleep_batch_token_ids:
            if ti == token_i:
                continue
            fixed_sleep_batch.append(ti - 1 if ti > token_i else ti)
        blue_sleep_batch_token_ids = fixed_sleep_batch

        fixed_stun_recovered: set[int] = set()
        for ti in blue_stun_recovered_this_turn:
            if ti == token_i:
                continue
            fixed_stun_recovered.add(ti - 1 if ti > token_i else ti)
        blue_stun_recovered_this_turn = fixed_stun_recovered

        fixed_meeting: set[int] = set()
        for i in current_meeting_blue_ids:
            if i == token_i:
                continue
            fixed_meeting.add(i - 1 if i > token_i else i)
        current_meeting_blue_ids = fixed_meeting

        fixed_effects: list[dict[str, float]] = []
        for e in meet_effects:
            bi = int(e.get("blue_i", -1))
            if bi == token_i:
                continue
            if bi > token_i:
                e["blue_i"] = float(bi - 1)
            fixed_effects.append(e)
        meet_effects[:] = fixed_effects

        fixed_spawn_effects: list[dict[str, float]] = []
        for e in blue_spawn_effects:
            bi = int(e.get("token_i", -1))
            if bi == token_i:
                continue
            if bi > token_i:
                e["token_i"] = float(bi - 1)
            fixed_spawn_effects.append(e)
        blue_spawn_effects = fixed_spawn_effects

    def _apply_cell_stun(cell_idx: int) -> None:
        targets = [i for i, p in enumerate(blue_tokens) if p == cell_idx]
        if not targets:
            return
        for target_i in targets:
            blue_stun_turns[target_i] = max(blue_stun_turns[target_i], 1)
            _retarget_queue_to_stun(target_i)

    def _start_stun_hammer_effect(cell_idx: int, now_ms: int) -> None:
        nonlocal current_phase, phase_timer_start_ms, stun_hammer_effect
        stun_hammer_effect = {
            "cell_idx": float(cell_idx),
            "start_ms": float(now_ms),
            "hit_sound_played": 0.0,
        }
        current_phase = "StunHammer"
        phase_timer_start_ms = now_ms
        _play_sound("hammer_swing")
        _play_sound("soju_stun")

    def _start_remove_effect(cell_idx: int, now_ms: int) -> bool:
        nonlocal current_phase, phase_timer_start_ms
        nonlocal blue_remove_effects, pending_remove_token_ids, blue_remove_return_phase
        nonlocal blue_remove_duration_ms
        targets = [i for i, p in enumerate(blue_tokens) if p == cell_idx]
        if not targets:
            return False
        pending_remove_token_ids = set(targets)
        blue_remove_return_phase = "PlayerPostMove"
        blue_remove_duration_ms = _enemy_phase_duration(enemy_remove_base_ms, min_ms=110)
        blue_remove_effects = [
            {
                "token_i": float(i),
                "start_ms": float(now_ms),
                "duration_ms": float(blue_remove_duration_ms),
            }
            for i in targets
        ]
        current_phase = "BlueRemoveEffect"
        phase_timer_start_ms = now_ms
        _play_sound("soju_remove")
        return True

    def _is_blue_stunned_visual(token_i: int) -> bool:
        if 0 <= token_i < len(blue_stun_turns) and blue_stun_turns[token_i] > 0:
            return True
        if token_i == blue_active_token_i and current_phase == "BlueStun":
            return True
        for item in blue_move_queue:
            if int(item["token_i"]) == token_i and str(item["mode"]) == "stun":
                return True
        return False

    def _apply_edge_barricade(edge_idx: int) -> None:
        barricade_edges.add(edge_idx % len(board_path))
        _play_sound("barricade_place")

    def _current_meeting_blue_ids(excluded_ids: set[int] | None = None) -> set[int]:
        blocked = excluded_ids if excluded_ids is not None else set()
        if token_position >= len(inner_path):
            return set()
        return {
            i
            for i, bpos in enumerate(blue_tokens)
            if bpos == token_position
            and (i not in blocked)
            and (not _is_blue_stunned_visual(i))
        }

    def _build_lightning_path(
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        segments: int,
        jitter: float,
    ) -> list[tuple[float, float]]:
        sx, sy = start_xy
        ex, ey = end_xy
        dx = ex - sx
        dy = ey - sy
        length = max(1.0, math.hypot(dx, dy))
        nx = -dy / length
        ny = dx / length
        seg_count = max(4, int(segments))
        points: list[tuple[float, float]] = [(sx, sy)]
        for s in range(1, seg_count):
            t = s / float(seg_count)
            base_x = sx + (dx * t)
            base_y = sy + (dy * t)
            taper = 1.0 - abs((t - 0.5) * 1.4)
            amp = jitter * max(0.28, taper)
            off = (random.random() * 2.0 - 1.0) * amp
            points.append((base_x + (nx * off), base_y + (ny * off)))
        points.append((ex, ey))
        return points

    def _build_lightning_bundle(
        start_xy: tuple[float, float],
        end_xy: tuple[float, float],
        segments: int,
        jitter: float,
    ) -> list[tuple[list[tuple[float, float]], bool]]:
        sx, sy = start_xy
        ex, ey = end_xy
        dx = ex - sx
        dy = ey - sy
        length = max(1.0, math.hypot(dx, dy))
        nx = -dy / length
        ny = dx / length

        bolts: list[tuple[list[tuple[float, float]], bool]] = []
        bolts.append((_build_lightning_path(start_xy, end_xy, segments, jitter), False))

        heavy_extra_idx = random.randrange(3)
        for extra_i in range(3):
            start_off = (random.random() * 2.0 - 1.0) * min(10.0, length * 0.04)
            end_off = (random.random() * 2.0 - 1.0) * min(24.0, length * 0.11)
            end_jitter_x = (random.random() * 2.0 - 1.0) * min(9.0, length * 0.04)
            end_jitter_y = (random.random() * 2.0 - 1.0) * min(9.0, length * 0.04)
            extra_start = (sx + (nx * start_off), sy + (ny * start_off))
            extra_end = (
                ex + (nx * end_off) + end_jitter_x,
                ey + (ny * end_off) + end_jitter_y,
            )
            extra_segments = max(5, int(segments + random.choice((-1, 0, 1, 2))))
            extra_jitter = jitter * random.uniform(0.85, 1.35)
            bolts.append(
                (
                    _build_lightning_path(extra_start, extra_end, extra_segments, extra_jitter),
                    extra_i == heavy_extra_idx,
                )
            )
        return bolts

    def _begin_meet_lightning(new_meets: set[int], now_ms: int, return_phase: str) -> bool:
        nonlocal current_phase, phase_timer_start_ms
        nonlocal meet_lightning_start_ms, meet_lightning_next_refresh_ms, meet_pending_blue_ids
        nonlocal meet_return_phase, meet_lightning_paths
        if not new_meets:
            return False
        meet_pending_blue_ids = set(new_meets)
        meet_return_phase = return_phase
        meet_lightning_paths = {}
        meet_lightning_start_ms = now_ms
        meet_lightning_next_refresh_ms = 0
        current_phase = "MeetLightning"
        phase_timer_start_ms = now_ms
        _play_sound("meet_lightning")
        return True

    def _start_meet_combat(new_meets: set[int], now_ms: int) -> bool:
        nonlocal current_phase, phase_timer_start_ms
        nonlocal current_meeting_blue_ids, meet_banner_until_ms
        nonlocal board_game_over, board_game_over_text
        nonlocal is_charging, is_resolving, current_gauge, gauge_dir
        nonlocal blue_remove_effects, pending_remove_token_ids, blue_remove_return_phase
        nonlocal blue_remove_duration_ms
        nonlocal deck_preview_lines, combat_template_state, board_player_hp
        if not new_meets:
            return False
        candidate_ids = sorted(i for i in new_meets if 0 <= i < len(blue_tokens))
        if not candidate_ids:
            return False
        if len(candidate_ids) > COMBAT_MAX_ENCOUNTER_ENEMIES:
            encounter_ids = sorted(random.sample(candidate_ids, COMBAT_MAX_ENCOUNTER_ENEMIES))
        else:
            encounter_ids = candidate_ids
        encounter_types = [
            blue_token_types[i] if 0 <= i < len(blue_token_types) else _random_enemy_unit_type()
            for i in encounter_ids
        ]
        combat_player_profile = dict(COMBAT_PLAYER_PROFILE)
        max_hp = float(combat_player_profile.get("max_hp", 500.0) or 500.0)
        combat_player_profile["current_hp"] = max(0.0, min(max_hp, float(board_player_hp)))
        player_state_out: dict[str, object] = {}
        draw_loading_overlay("불러오는 중...")
        result = run_meet_combat(
            enemy_count=len(encounter_ids),
            enemy_types=encounter_types,
            seed=random.randrange(1 << 30),
            start_enhance_rolls=COMBAT_MEET_ENHANCE_ROLLS,
            initial_draw=COMBAT_START_HAND,
            min_enhance_tier=0,
            min_enhance_tier_rolls=0,
            width=screen_w,
            height=screen_h,
            player_profile=combat_player_profile,
            unit_archetypes=COMBAT_UNIT_ARCHETYPES,
            template_state=combat_template_state,
            template_state_out=combat_template_state,
            player_state_out=player_state_out,
            enhance_gacha_state=combat_enhance_gacha_state,
            enhance_gacha_state_out=combat_enhance_gacha_state,
        )
        if "hp" in player_state_out:
            board_player_hp = max(0.0, float(player_state_out["hp"]))

        # 전투 UI가 display mode를 바꾸므로 보드 화면을 복구한다.
        _restore_board_display()

        if result is True:
            remove_targets = [i for i in encounter_ids if 0 <= i < len(blue_tokens)]
            reward_rolls = max(0, len(remove_targets) * COMBAT_ENHANCE_ROLLS_PER_KILL)
            if reward_rolls > 0:
                draw_loading_overlay("불러오는 중...")
                updated_deck = run_enhancement_choices(
                    enhance_rolls=reward_rolls,
                    min_enhance_tier=0,
                    min_enhance_tier_rolls=0,
                    seed=random.randrange(1 << 30),
                    width=screen_w,
                    height=screen_h,
                    player_profile=COMBAT_PLAYER_PROFILE,
                    unit_archetypes=COMBAT_UNIT_ARCHETYPES,
                    template_state=combat_template_state,
                    template_state_out=combat_template_state,
                    enhance_gacha_state=combat_enhance_gacha_state,
                    enhance_gacha_state_out=combat_enhance_gacha_state,
                )
                if updated_deck:
                    deck_preview_lines = list(updated_deck)
                # 강화 UI가 display mode를 바꾸므로 보드 화면을 복구한다.
                _restore_board_display()
            if remove_targets:
                _play_sound("soju_remove")
                pending_remove_token_ids = set(remove_targets)
                blue_remove_duration_ms = _enemy_phase_duration(enemy_remove_base_ms, min_ms=110)
                blue_remove_effects = [
                    {
                        "token_i": float(i),
                        "start_ms": float(now_ms),
                        "duration_ms": float(blue_remove_duration_ms),
                    }
                    for i in remove_targets
                ]
                blue_remove_return_phase = meet_return_phase
                current_phase = "BlueRemoveEffect"
                phase_timer_start_ms = now_ms
                meet_banner_until_ms = now_ms + int(900 / ANIMATION_SPEED)
                return True
            current_meeting_blue_ids = _current_meeting_blue_ids()
            meet_banner_until_ms = now_ms + int(900 / ANIMATION_SPEED)
            return False

        board_game_over = True
        board_game_over_text = "패배"
        current_phase = "GameOver"
        phase_timer_start_ms = now_ms
        is_charging = False
        is_resolving = False
        current_gauge = 0
        gauge_dir = 1
        _stop_loop_sound("roll_loop")
        _play_sound("game_over")
        return True

    def _update_meet_events(now_ms: int, excluded_ids: set[int] | None = None) -> set[int]:
        nonlocal current_meeting_blue_ids
        del now_ms
        meeting_now = _current_meeting_blue_ids(excluded_ids=excluded_ids)
        new_meets = meeting_now - current_meeting_blue_ids
        current_meeting_blue_ids = meeting_now
        return new_meets

    def _try_begin_meet(now_ms: int, return_phase: str, excluded_ids: set[int] | None = None) -> bool:
        return _start_meet_popup(_update_meet_events(now_ms, excluded_ids=excluded_ids), now_ms, return_phase)

    def _try_begin_player_meet(now_ms: int) -> bool:
        return _try_begin_meet(now_ms, "PlayerPostMove")

    def _try_begin_enemy_meet(now_ms: int) -> bool:
        # 적 턴 종료 후 일괄 교전. 이번 턴에 기절이 막 풀린 적은 즉시 교전에서 제외한다.
        return _try_begin_meet(now_ms, "Throw", excluded_ids=set(blue_stun_recovered_this_turn))

    def _finalize_enemy_turn_with_meet(now_ms: int) -> bool:
        started = _try_begin_enemy_meet(now_ms)
        blue_stun_recovered_this_turn.clear()
        return started

    def _resolve_player_landed_cell_effects(now_ms: int, landed_cell: int) -> None:
        nonlocal current_phase, phase_timer_start_ms
        nonlocal selected_cell_info_idx, selected_cell_info_description
        landed_cell = max(1, int(landed_cell))
        if not (landed_cell == selected_cell_info_idx and selected_cell_info_description):
            selected_cell_info_idx = landed_cell
            first_visit = landed_cell not in landed_cell_visit_history
            selected_cell_info_description = _draw_cell_description(landed_cell, prefer_first=first_visit)
            landed_cell_visit_history.add(landed_cell)
        if landed_cell == SAVED_DRINK_DEPOSIT_CELL_1B:
            _add_saved_drink(now_ms, "deposit")
        if landed_cell == TEMP_EFFECT_DOUBLE_CELL_1B:
            _activate_temp_effect("double", now_ms)
        elif landed_cell == TEMP_EFFECT_SPLASH_CELL_1B:
            _activate_temp_effect("splash", now_ms)
        elif landed_cell == TEMP_EFFECT_NYANG_CELL_1B:
            _activate_temp_effect("nyang", now_ms)

        if landed_cell == ABILITY_ADD_BLUE_CELL_1B and inner_path:
            _spawn_soju(now_ms, enqueue_current_turn=True)

        if landed_cell == ABILITY_STUN_CELL_1B and len(blue_tokens) > 0:
            current_phase = "AbilitySelectStun"
            return
        elif landed_cell == ABILITY_BARRICADE_CELL_1B:
            current_phase = "AbilitySelectBarricade"
            return
        elif landed_cell == ABILITY_REMOVE_CELL_1B and len(blue_tokens) > 0:
            current_phase = "AbilitySelectRemove"
            return

        if landed_cell == LAW_CELL_1B:
            _begin_law_input(now_ms)
            return

        if _try_begin_player_meet(now_ms):
            return
        current_phase = "PlayerPostMove"
        phase_timer_start_ms = now_ms

    def _resolve_player_landed_cell(now_ms: int) -> None:
        nonlocal selected_cell_info_idx, selected_cell_info_description
        nonlocal current_phase, phase_timer_start_ms, landed_info_popup_pending_cell_idx
        landed_cell = token_position + 1  # 1-based
        selected_cell_info_idx = landed_cell
        first_visit = landed_cell not in landed_cell_visit_history
        selected_cell_info_description = _draw_cell_description(landed_cell, prefer_first=first_visit)
        landed_cell_visit_history.add(landed_cell)
        landed_info_popup_pending_cell_idx = landed_cell
        # 도착 칸 설명 팝업보다 소주 만남 팝업을 먼저 보여준다.
        if _try_begin_meet(now_ms, "ShowCellInfoPopup"):
            return
        current_phase = "LandedInfoPopupDelay"
        phase_timer_start_ms = now_ms

    # 게임 시작 전에 강화 선택 10회를 먼저 진행한다.
    draw_loading_overlay("불러오는 중...")
    deck_preview_lines = run_enhancement_choices(
        enhance_rolls=COMBAT_PRE_GAME_ENHANCE_ROLLS,
        seed=random.randrange(1 << 30),
        width=screen_w,
        height=screen_h,
        player_profile=COMBAT_PLAYER_PROFILE,
        unit_archetypes=COMBAT_UNIT_ARCHETYPES,
        template_state=combat_template_state,
        template_state_out=combat_template_state,
        enhance_gacha_state=combat_enhance_gacha_state,
        enhance_gacha_state_out=combat_enhance_gacha_state,
    )
    if not deck_preview_lines:
        deck_preview_lines = ["덱 정보가 없습니다."]
    # 강화 UI가 display mode를 바꾸므로 보드 화면을 복구한다.
    _restore_board_display()

    running = True
    last_total: int | None = None
    while running:
        now_ms_frame = pg.time.get_ticks()
        if landed_info_popup_active:
            popup_cell_idx = max(1, int(landed_info_popup_cell_idx))
            popup_info = cell_info_data.get(
                popup_cell_idx,
                {"title": f"칸 {popup_cell_idx}", "description": []},
            )
            popup_title_text = (
                landed_info_popup_title_override
                if landed_info_popup_title_override
                else _display_cell_title(popup_info.get("title", f"칸 {popup_cell_idx}"), popup_cell_idx)
            )
            popup_desc_text = landed_info_popup_description or "설명이 없습니다."
            landed_info_popup_rect, landed_info_confirm_rect = _compute_landed_info_popup_layout(
                popup_cell_idx,
                popup_title_text,
                popup_desc_text,
            )
        cah_popup_active = cah_popup_stage in ("choice", "explain")
        meet_sequence_active = (
            meet_popup_active
            or meet_greeting_active
            or current_phase == "MeetPopupFollowupDelay"
            or dice_item_popup_active
        )
        dice_control_ui_progress_now = _get_dice_control_ui_progress(now_ms_frame)
        dice1_rect, gauge_rect, button_rect, mode_button_rect = _compute_cluster_ui_layout(
            dice_control_ui_progress_now
        )
        mouse_pos = _window_to_screen_pos(pg.mouse.get_pos())
        can_throw = current_phase == "Throw" and (not is_resolving) and move_left == 0
        mode_toggle_enabled = (
            can_throw
            and (not is_charging)
            and (not deck_panel_open)
            and (not landed_info_popup_active)
            and (not cah_popup_active)
            and (not meet_sequence_active)
            and (not turn_effect_notice_active)
            and (not law_delete_confirm_active)
            and (not turn_effect_toggle_confirm_active)
        )
        turn_effect_manual_toggle_enabled = (
            can_throw
            and (not is_charging)
            and (not deck_panel_open)
            and (not landed_info_popup_active)
            and (not cah_popup_active)
            and (not meet_sequence_active)
            and (not turn_effect_notice_active)
            and (not law_delete_confirm_active)
            and (not turn_effect_toggle_confirm_active)
        )
        mode_button_hovered = mode_toggle_enabled and mode_button_rect.collidepoint(mouse_pos)
        hovered = button_rect.collidepoint(mouse_pos) and can_throw and (not turn_effect_toggle_confirm_active)
        law_input_rect, law_save_rect, law_delete_rect = _compute_law_panel_ui()
        active_temp_effects = [name for name in temp_effect_names if max(0, int(temp_effect_turns.get(name, 0))) > 0]
        active_temp_effect_rects: dict[str, pg.Rect] = {}
        for idx, effect_name in enumerate(active_temp_effects):
            active_temp_effect_rects[effect_name] = pg.Rect(
                temp_effect_grid_x,
                temp_effect_grid_y + (idx * (temp_effect_icon_size + temp_effect_gap)),
                temp_effect_icon_size,
                temp_effect_icon_size,
            )
        law_panel_hovered = law_panel_rect.collidepoint(mouse_pos)
        law_has_text = bool(_sanitize_law_text(active_law_text))
        law_delete_visible = (
            law_has_text
            and law_panel_hovered
            and (current_phase != "LawInput")
            and (not law_delete_confirm_active)
            and (not turn_effect_toggle_confirm_active)
            and (not landed_info_popup_active)
            and (not cah_popup_active)
            and (not meet_sequence_active)
            and (not turn_effect_notice_active)
        )
        law_delete_hovered = law_delete_visible and law_delete_rect.collidepoint(mouse_pos)
        law_save_hovered = (current_phase == "LawInput") and law_save_rect.collidepoint(mouse_pos)
        cah_choice_hovered_idx = -1
        if cah_popup_stage == "choice":
            for idx, choice_rect in enumerate(cah_choice_rects):
                if choice_rect.collidepoint(mouse_pos):
                    cah_choice_hovered_idx = idx
                    break
        cah_confirm_hovered = (cah_popup_stage == "explain") and cah_confirm_rect.collidepoint(mouse_pos)
        hovered_turn_effect: str | None = None
        for effect_name, effect_rect in turn_effect_rects.items():
            if effect_rect.collidepoint(mouse_pos):
                hovered_turn_effect = effect_name
                break
        hovered_temp_effect: str | None = None
        for effect_name, effect_rect in active_temp_effect_rects.items():
            if effect_rect.collidepoint(mouse_pos):
                hovered_temp_effect = effect_name
                break
        if (
            landed_info_popup_active
            or cah_popup_active
            or meet_sequence_active
            or turn_effect_notice_active
            or law_delete_confirm_active
            or turn_effect_toggle_confirm_active
        ):
            hovered_turn_effect = None
            hovered_temp_effect = None
        hovered_cell_info_idx = _pick_cell_info_idx(mouse_pos)
        if (
            landed_info_popup_active
            or cah_popup_active
            or meet_sequence_active
            or turn_effect_notice_active
            or law_delete_confirm_active
            or turn_effect_toggle_confirm_active
        ):
            hovered_cell_info_idx = None
        if hovered_cell_info_idx != hovered_cell_info_desc_idx:
            hovered_cell_info_desc_idx = hovered_cell_info_idx
            if hovered_cell_info_idx is None:
                hovered_cell_info_description = ""
            else:
                hovered_cell_info_description = _draw_cell_description(
                    hovered_cell_info_idx,
                    prefer_first=True,
                )
        enemy_anim_active = _is_enemy_animation_phase(current_phase)
        landed_info_confirm_hovered = landed_info_popup_active and landed_info_confirm_rect.collidepoint(mouse_pos)
        dice_item_confirm_hovered = dice_item_popup_active and dice_item_confirm_rect.collidepoint(mouse_pos)
        popup_confirm_hovered = meet_popup_active and meet_confirm_rect.collidepoint(mouse_pos)
        turn_effect_notice_confirm_hovered = (
            turn_effect_notice_active and turn_effect_notice_confirm_rect.collidepoint(mouse_pos)
        )
        law_delete_confirm_hovered = (
            law_delete_confirm_active and law_delete_confirm_rect.collidepoint(mouse_pos)
        )
        law_delete_cancel_hovered = (
            law_delete_confirm_active and law_delete_cancel_rect.collidepoint(mouse_pos)
        )
        turn_effect_toggle_confirm_hovered = (
            turn_effect_toggle_confirm_active and turn_effect_toggle_confirm_rect.collidepoint(mouse_pos)
        )
        turn_effect_toggle_cancel_hovered = (
            turn_effect_toggle_confirm_active and turn_effect_toggle_cancel_rect.collidepoint(mouse_pos)
        )

        for event in pg.event.get():
            if event.type == pg.QUIT:
                running = False
            elif event.type == pg.KEYDOWN:
                if _is_debug_toggle_event(event):
                    debug_mode_enabled = not debug_mode_enabled
                    _play_sound("ui_click")
                    continue
                if turn_effect_toggle_confirm_active:
                    if event.key in (pg.K_ESCAPE, pg.K_n):
                        _close_turn_effect_toggle_confirm()
                    elif event.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_y):
                        _confirm_turn_effect_toggle(pg.time.get_ticks())
                    continue
                if law_delete_confirm_active:
                    if event.key in (pg.K_ESCAPE, pg.K_n):
                        _close_law_delete_confirm()
                    elif event.key in (pg.K_RETURN, pg.K_KP_ENTER, pg.K_y):
                        _play_sound("law_delete")
                        active_law_text = ""
                        _close_law_delete_confirm()
                    continue
                if current_phase == "LawInput":
                    now_law_key = pg.time.get_ticks()
                    if event.key == pg.K_ESCAPE:
                        _finish_law_input(now_law_key, submit=False)
                    elif event.key in (pg.K_RETURN, pg.K_KP_ENTER):
                        _finish_law_input(now_law_key, submit=True)
                    elif event.key == pg.K_BACKSPACE:
                        law_input_buffer = law_input_buffer[:-1]
                    continue
                if dice_item_popup_active:
                    if event.key in (pg.K_ESCAPE, pg.K_RETURN, pg.K_KP_ENTER):
                        _confirm_dice_item_popup(pg.time.get_ticks())
                    continue
                if current_phase == "CAHExplainPopup":
                    if event.key in (pg.K_ESCAPE, pg.K_RETURN, pg.K_KP_ENTER):
                        _confirm_cah_popup(pg.time.get_ticks())
                    continue
                if current_phase == "CAHChoicePopup":
                    continue
                if landed_info_popup_active:
                    continue
                if meet_sequence_active:
                    continue
                if turn_effect_notice_active:
                    continue
                if event.key == pg.K_ESCAPE and deck_panel_open:
                    deck_panel_open = False
                    continue
                if deck_panel_open:
                    continue
                if not (can_throw and (not is_charging)):
                    continue
                debug_key_map = {
                    pg.K_1: 1,
                    pg.K_2: 2,
                    pg.K_3: 3,
                    pg.K_4: 4,
                    pg.K_5: 5,
                    pg.K_6: 6,
                }
                if debug_mode_enabled and event.key in debug_key_map:
                    forced_total = debug_key_map[event.key]
                    final_dice_value, last_total = throw_dice_forced_total(forced_total)
                    LAST_ROLL_RESULT = {
                        "dice": final_dice_value,
                        "total": last_total,
                    }
                    ROLL_HISTORY.append(LAST_ROLL_RESULT.copy())
                    _consume_temp_effect_turns()
                    pending_move_total = last_total or 0
                    is_resolving = True
                    resolve_start_ms = pg.time.get_ticks()
                    resolve_next_shuffle_ms = resolve_start_ms
                    _play_sound("roll_loop")
                    continue
            elif event.type == pg.TEXTINPUT:
                if current_phase != "LawInput":
                    continue
                chunk = _normalize_law_input_chunk(event.text)
                if not chunk:
                    continue
                if len(law_input_buffer) >= law_input_max_chars:
                    continue
                room = max(0, law_input_max_chars - len(law_input_buffer))
                law_input_buffer += chunk[:room]
            elif event.type == pg.MOUSEBUTTONDOWN and event.button == 1:
                event_pos = _window_to_screen_pos(event.pos)
                if turn_effect_toggle_confirm_active:
                    if turn_effect_toggle_confirm_rect.collidepoint(event_pos):
                        _confirm_turn_effect_toggle(pg.time.get_ticks())
                    elif turn_effect_toggle_cancel_rect.collidepoint(event_pos):
                        _close_turn_effect_toggle_confirm()
                    continue
                if law_delete_confirm_active:
                    if law_delete_confirm_rect.collidepoint(event_pos):
                        _play_sound("law_delete")
                        active_law_text = ""
                        _close_law_delete_confirm()
                    elif law_delete_cancel_rect.collidepoint(event_pos):
                        _close_law_delete_confirm()
                    continue
                if turn_effect_notice_active:
                    if turn_effect_notice_confirm_rect.collidepoint(event_pos):
                        _confirm_turn_effect_notice(pg.time.get_ticks())
                    continue
                if cah_popup_stage == "choice":
                    for idx, choice_rect in enumerate(cah_choice_rects):
                        if choice_rect.collidepoint(event_pos):
                            _select_cah_choice(idx, pg.time.get_ticks())
                            break
                    continue
                if cah_popup_stage == "explain":
                    if cah_confirm_rect.collidepoint(event_pos):
                        _confirm_cah_popup(pg.time.get_ticks())
                    continue
                if dice_item_popup_active:
                    if dice_item_confirm_rect.collidepoint(event_pos):
                        _confirm_dice_item_popup(pg.time.get_ticks())
                    continue
                if landed_info_popup_active:
                    if landed_info_confirm_rect.collidepoint(event_pos):
                        _confirm_landed_info_popup(pg.time.get_ticks())
                    continue
                if meet_popup_active:
                    if meet_confirm_rect.collidepoint(event_pos):
                        _confirm_meet_popup(pg.time.get_ticks())
                    continue
                if meet_greeting_active:
                    continue
                if current_phase == "LawInput":
                    if law_save_rect.collidepoint(event_pos):
                        _finish_law_input(pg.time.get_ticks(), submit=True)
                    continue
                if deck_panel_open:
                    continue
                if law_delete_visible and law_delete_rect.collidepoint(event_pos):
                    _open_law_delete_confirm(pg.time.get_ticks())
                    continue
                if mode_toggle_enabled and mode_button_rect.collidepoint(event_pos):
                    now_mode_toggle = pg.time.get_ticks()
                    _play_sound("dice_mode_toggle")
                    next_mode_index = (dice_control_mode_index + 1) % len(dice_control_modes)
                    _set_dice_control_mode(dice_control_modes[next_mode_index], now_mode_toggle)
                    continue
                toggled_effect = None
                for effect_name, effect_rect in turn_effect_rects.items():
                    if effect_rect.collidepoint(event_pos):
                        toggled_effect = effect_name
                        break
                if toggled_effect is not None and turn_effect_manual_toggle_enabled:
                    _open_turn_effect_toggle_confirm(toggled_effect, pg.time.get_ticks())
                    continue
                if current_phase == "AbilitySelectStun":
                    picked = _pick_inner_cell(event_pos)
                    if picked is not None:
                        now_pick = pg.time.get_ticks()
                        _apply_cell_stun(picked)
                        _start_stun_hammer_effect(picked, now_pick)
                    continue
                if current_phase == "AbilitySelectRemove":
                    picked = _pick_inner_cell(event_pos)
                    if picked is not None:
                        now_pick = pg.time.get_ticks()
                        if not _start_remove_effect(picked, now_pick):
                            if not _try_begin_player_meet(now_pick):
                                current_phase = "PlayerPostMove"
                                phase_timer_start_ms = now_pick
                    continue
                if current_phase == "AbilitySelectBarricade":
                    picked = _pick_outer_edge(event_pos)
                    if picked is not None:
                        _apply_edge_barricade(picked)
                        now_pick = pg.time.get_ticks()
                        if not _try_begin_player_meet(now_pick):
                            current_phase = "PlayerPostMove"
                            phase_timer_start_ms = now_pick
                    continue
                if hovered:
                    if dice_control_mode == "off":
                        now_roll = pg.time.get_ticks()
                        rolled = random.randint(1, 6)
                        final_dice_value = rolled
                        last_total = rolled
                        LAST_ROLL_RESULT = {
                            "dice": final_dice_value,
                            "total": last_total,
                        }
                        ROLL_HISTORY.append(LAST_ROLL_RESULT.copy())
                        _consume_temp_effect_turns()
                        pending_move_total = last_total or 0
                        # off 모드도 클릭 즉시 결과는 확정하되, 굴림 연출은 동일하게 재생한다.
                        _set_dice_face(random.randint(1, 6), now_roll, pulse_on_change=True)
                        is_resolving = True
                        resolve_start_ms = now_roll
                        resolve_next_shuffle_ms = now_roll
                        current_gauge = 0
                        gauge_dir = 1
                        _play_sound("roll_loop")
                    else:
                        current_gauge = 0
                        gauge_dir = 1
                        is_charging = True
                        next_shuffle_ms = 0
                        _play_sound("gauge_start", cooldown_ms=80)
            elif (
                event.type == pg.MOUSEBUTTONUP
                and event.button == 1
                and is_charging
                and can_throw
                and (not deck_panel_open)
            ):
                is_charging = False
                charge_ratio = min(max(current_gauge / max_gauge, 0.0), 1.0)
                if dice_control_mode == "premium":
                    selected_value = _premium_gauge_value()
                    final_dice_value, last_total = throw_dice_forced_total(selected_value)
                else:
                    final_dice_value, last_total = throw_dice(charge_ratio)
                LAST_ROLL_RESULT = {
                    "dice": final_dice_value,
                    "total": last_total,
                }
                ROLL_HISTORY.append(LAST_ROLL_RESULT.copy())
                _consume_temp_effect_turns()
                pending_move_total = last_total or 0
                is_resolving = True
                resolve_start_ms = pg.time.get_ticks()
                resolve_next_shuffle_ms = resolve_start_ms
                _play_sound("roll_loop")

        if is_charging and can_throw:
            current_gauge += gauge_differential * gauge_dir
            if current_gauge >= max_gauge:
                current_gauge = max_gauge
                gauge_dir = -1
            elif current_gauge <= 0:
                current_gauge = 0
                gauge_dir = 1
            now_ms = pg.time.get_ticks()
            if now_ms >= next_shuffle_ms:
                # 프리미엄도 충전 중 주사위 숫자는 랜덤 셔플로 유지한다.
                _set_dice_face(random.randint(1, 6), now_ms, pulse_on_change=True)
                next_shuffle_ms = now_ms + shuffle_interval_ms

        if is_resolving:
            now_ms = pg.time.get_ticks()
            elapsed = max(0, now_ms - resolve_start_ms)
            p = min(1.0, elapsed / resolve_duration_ms)
            # 처음에는 빠르게 바뀌고, 끝으로 갈수록 느려지게 간격을 증가시킨다.
            interval = int((30 + (470 * (p ** 2.2))) / ANIMATION_SPEED)
            if now_ms >= resolve_next_shuffle_ms and p < 0.98:
                # 결과 확정 직전까지는 모든 모드에서 동일하게 셔플 애니메이션을 보여준다.
                _set_dice_face(random.randint(1, 6), now_ms, pulse_on_change=True)
                resolve_next_shuffle_ms = now_ms + interval
            if p >= 1.0:
                _set_dice_face(final_dice_value, now_ms, pulse_on_change=False)
                is_resolving = False
                _play_sound("roll_stop")
                dice_shuffle_pulse_start_ms = -1
                dice_pop_start_ms = now_ms
                if dice_control_mode == "premium":
                    premium_segment_flash_segment = max(0, min(5, int(final_dice_value) - 1))
                    premium_segment_flash_start_ms = now_ms
                if dice_control_mode == "off":
                    current_gauge = 0
                    gauge_dir = 1

                if inner_path and random.random() < DICE_THROW_SPAWN_CHANCE:
                    _spawn_soju(now_ms, enqueue_current_turn=False)

                # 플레이어가 주사위를 1회 던질 때마다 파란 말 이동 계획(실제 이동은 플레이어 이후).
                blue_stun_recovered_this_turn.clear()
                if blue_tokens:
                    ordered = sorted(range(len(blue_tokens)), key=lambda i: blue_tokens[i], reverse=True)
                    blue_move_queue = _prioritize_blue_turn_actions(
                        [
                            _build_blue_action(order=k + 1, token_i=i, force_move=False)
                            for k, i in enumerate(ordered)
                        ]
                    )
                else:
                    blue_move_queue = []
                current_phase = "RollResultDelay"
                roll_result_start_ms = now_ms
                roll_result_wait_until_ms = now_ms + max(
                    roll_result_pause_ms,
                    _get_sound_length_ms("roll_stop"),
                )

        if current_phase == "RollResultDelay":
            now_ms = pg.time.get_ticks()
            if now_ms >= roll_result_wait_until_ms:
                if dice_control_mode != "off":
                    _set_dice_control_mode("off", now_ms)
                if not _maybe_trigger_cah_popup(now_ms, return_phase="PlayerPostMove"):
                    _begin_player_pre_move(now_ms)

        if current_phase == "MeetGreeting":
            now_ms = pg.time.get_ticks()
            if now_ms - meet_greeting_start_ms >= meet_greeting_duration_ms:
                meet_greeting_active = False
                meet_popup_active = True
                meet_popup_start_ms = now_ms
                current_phase = "MeetPopup"
                phase_timer_start_ms = now_ms

        if current_phase == "MeetPopupFollowupDelay":
            now_ms = pg.time.get_ticks()
            if now_ms - phase_timer_start_ms >= meet_popup_followup_delay_ms:
                _continue_landed_popup_sequence(now_ms)

        if current_phase == "LawInputSubmitDelay":
            now_ms = pg.time.get_ticks()
            if now_ms >= law_submit_wait_until_ms:
                law_submit_wait_until_ms = 0
                if _try_begin_player_meet(now_ms):
                    continue
                current_phase = "PlayerPostMove"
                phase_timer_start_ms = now_ms

        if current_phase == "LandedInfoPopupDelay":
            now_ms = pg.time.get_ticks()
            if now_ms - phase_timer_start_ms >= landed_info_popup_delay_ms:
                _continue_landed_popup_sequence(now_ms)

        if current_phase == "PlayerPreMove":
            now_ms = pg.time.get_ticks()
            if now_ms - phase_timer_start_ms >= player_pre_move_ms:
                current_phase = "Move"
                step_from_position = token_position
                step_to_position, step_path_points = _next_player_step(step_from_position, first_step_of_turn=True)
                step_start_ms = now_ms
                step_duration_ms = compute_step_duration_ms(move_total, move_left)

        if current_phase == "Move" and move_left > 0:
            now_ms = pg.time.get_ticks()
            # 바리케이드는 칸 사이 벽이며 1회용: 통과를 시도하면 소모되고 즉시 정지
            if step_from_position in barricade_edges:
                barricade_edges.discard(step_from_position)
                move_left = 0
                _play_sound("barricade_block")
                player_bounce_from_position = step_from_position
                player_bounce_to_position = step_to_position
                player_bounce_start_ms = now_ms
                player_bounce_duration_ms = max(1, int(BARRICADE_BOUNCE_BASE_MS / ANIMATION_SPEED))
                current_phase = "PlayerBarricadeBounce"
                phase_timer_start_ms = now_ms
                continue
            elapsed = max(0, now_ms - step_start_ms)
            step_t = min(1.0, elapsed / float(max(1, step_duration_ms)))
            if step_t >= 1.0:
                prev_position = token_position
                token_position = step_to_position
                _play_sound("player_step", cooldown_ms=70)

                # 외곽 루프 한 바퀴 완주 시 카운터 적립 + 턴 효과 적용
                if prev_position == (len(board_path) - 1) and token_position == 0:
                    player_lap_count += 1
                    _add_saved_drink(now_ms, "lap")
                    _activate_random_turn_effect(now_ms, resume_phase="Move")
                    for spawn_i in range(START_PASS_SPAWN_COUNT if inner_path else 0):
                        _spawn_soju(
                            now_ms,
                            enqueue_current_turn=True,
                            stagger_ms=30 * spawn_i,
                        )

                move_left -= 1
                if turn_effect_notice_active:
                    continue
                if move_left <= 0:
                    _resolve_player_landed_cell(now_ms)
                else:
                    step_from_position = token_position
                    step_to_position, step_path_points = _next_player_step(step_from_position, first_step_of_turn=False)
                    step_start_ms = now_ms
                    step_duration_ms = compute_step_duration_ms(move_total, move_left)

        if current_phase == "PlayerBarricadeBounce":
            now_ms = pg.time.get_ticks()
            if now_ms - player_bounce_start_ms >= player_bounce_duration_ms:
                token_position = player_bounce_from_position
                _resolve_player_landed_cell(now_ms)

        if current_phase == "PlayerPostMove":
            now_ms = pg.time.get_ticks()
            if now_ms - phase_timer_start_ms >= player_post_move_ms:
                _begin_next_blue_pre_move(now_ms)

        if current_phase == "BluePreMove":
            now_ms = pg.time.get_ticks()
            if now_ms - phase_timer_start_ms >= _enemy_phase_duration(enemy_pre_move_base_ms, min_ms=80):
                if blue_active_token_i is None:
                    _begin_next_blue_pre_move(now_ms)
                    if current_phase == "Throw":
                        _finalize_enemy_turn_with_meet(now_ms)
                else:
                    current_phase = "InnerMove"
                    blue_active_from = blue_tokens[blue_active_token_i]
                    blue_active_to = (blue_active_from + 1) % len(inner_path)
                    blue_active_start_ms = now_ms
                    blue_active_duration_ms = _enemy_phase_duration(enemy_move_base_ms, min_ms=36)

        if current_phase == "BlueSleep":
            now_ms = pg.time.get_ticks()
            if blue_sleep_sound_until_ms > 0 and now_ms >= blue_sleep_sound_until_ms:
                _stop_loop_sound("soju_sleep")
                blue_sleep_sound_until_ms = 0
            if now_ms - phase_timer_start_ms >= blue_sleep_duration_ms:
                _stop_loop_sound("soju_sleep")
                blue_sleep_sound_until_ms = 0
                current_phase = "BluePostMove"
                phase_timer_start_ms = now_ms

        if current_phase == "BlueStun":
            now_ms = pg.time.get_ticks()
            _begin_next_blue_pre_move(now_ms)
            if current_phase == "Throw":
                _finalize_enemy_turn_with_meet(now_ms)

        if current_phase == "BlueRemoveEffect":
            now_ms = pg.time.get_ticks()
            if now_ms - phase_timer_start_ms >= blue_remove_duration_ms:
                for remove_i in sorted(pending_remove_token_ids, reverse=True):
                    _remove_blue_by_index(remove_i)
                pending_remove_token_ids.clear()
                blue_remove_effects.clear()
                if not _try_begin_meet(now_ms, blue_remove_return_phase):
                    current_phase = blue_remove_return_phase
                    phase_timer_start_ms = now_ms

        if current_phase == "StunHammer":
            now_ms = pg.time.get_ticks()
            start_ms = int(stun_hammer_effect["start_ms"]) if stun_hammer_effect is not None else now_ms
            if (
                stun_hammer_effect is not None
                and int(stun_hammer_effect.get("hit_sound_played", 0.0)) == 0
                and (now_ms - start_ms) >= stun_hammer_swing_ms
            ):
                stun_hammer_effect["hit_sound_played"] = 1.0
                _play_sound("hammer_hit")
            if now_ms - start_ms >= stun_hammer_total_ms:
                stun_hammer_effect = None
                if not _try_begin_player_meet(now_ms):
                    current_phase = "PlayerPostMove"
                    phase_timer_start_ms = now_ms

        if current_phase == "MeetLightning":
            now_ms = pg.time.get_ticks()
            if now_ms - meet_lightning_start_ms >= meet_lightning_duration_ms:
                target_ids = set(meet_pending_blue_ids)
                meet_pending_blue_ids.clear()
                meet_lightning_paths.clear()
                if not _start_meet_combat(target_ids, now_ms):
                    current_phase = meet_return_phase
                    phase_timer_start_ms = now_ms

        if current_phase == "InnerMove" and blue_active_token_i is not None:
            now_ms = pg.time.get_ticks()
            elapsed = max(0, now_ms - blue_active_start_ms)
            t = min(1.0, elapsed / float(max(1, blue_active_duration_ms)))
            if t >= 1.0:
                blue_tokens[blue_active_token_i] = blue_active_to
                _play_sound("soju_move", cooldown_ms=45)
                blue_active_steps_left -= 1
                if blue_active_steps_left > 0:
                    blue_active_from = blue_tokens[blue_active_token_i]
                    blue_active_to = (blue_active_from + 1) % len(inner_path)
                    blue_active_start_ms = now_ms
                    blue_active_duration_ms = _enemy_phase_duration(enemy_move_base_ms, min_ms=36)
                else:
                    current_phase = "BluePostMove"
                    phase_timer_start_ms = now_ms

        if current_phase == "BluePostMove":
            now_ms = pg.time.get_ticks()
            if now_ms - phase_timer_start_ms >= _enemy_phase_duration(enemy_post_move_base_ms, min_ms=60):
                _begin_next_blue_pre_move(now_ms)
                if current_phase == "Throw":
                    _finalize_enemy_turn_with_meet(now_ms)

        # Draw
        screen.fill((255, 255, 255))

        # 보드 자체를 라운드 마스크로 잘라서 그린다.
        board_radius = 28
        blit_rounded_image(screen, board_image, board_rect, board_radius)
        pg.draw.rect(screen, PANEL_EDGE, board_rect, width=2, border_radius=board_radius)
        if SAVED_DRINK_PAYOUT_CELL_1B > 0:
            # 보드 기준(700x700) 좌표의 p13 우하단 카운터 숫자를 표시한다.
            marker_x = board_rect.x + (T2_MARKER_CENTER_REF[0] * (board_rect.w / MARKER_REF_BOARD_SIZE))
            marker_y = board_rect.y + (T2_MARKER_CENTER_REF[1] * (board_rect.h / MARKER_REF_BOARD_SIZE))
            marker_center = (int(marker_x), int(marker_y))
            counter_value = str(max(0, int(saved_drink_counter)))
            counter_surface = render_aura_counter_text(counter_value, font_t2_counter)
            if counter_surface is not None:
                draw_counter = counter_surface
                if saved_drink_counter_pulse_start_ms >= 0:
                    pulse_elapsed = max(0, pg.time.get_ticks() - saved_drink_counter_pulse_start_ms)
                    if pulse_elapsed <= saved_drink_counter_pulse_duration_ms:
                        pulse_p = pulse_elapsed / float(max(1, saved_drink_counter_pulse_duration_ms))
                        scale = 1.0 + (0.34 * math.sin(pulse_p * math.pi))
                        sw = max(6, int(round(counter_surface.get_width() * scale)))
                        sh = max(6, int(round(counter_surface.get_height() * scale)))
                        draw_counter = pg.transform.smoothscale(counter_surface, (sw, sh))
                    else:
                        saved_drink_counter_pulse_start_ms = -1
                screen.blit(draw_counter, draw_counter.get_rect(center=marker_center))

        # 바리케이드 표시 (플레이어 외곽 보드)
        if barricade_edges:
            for edge_i in sorted(barricade_edges):
                a = board_path[edge_i % len(board_path)]
                b = board_path[(edge_i + 1) % len(board_path)]
                mx = (a[0] + b[0]) * 0.5
                my = (a[1] + b[1]) * 0.5
                dx = b[0] - a[0]
                dy = b[1] - a[1]
                length = math.hypot(dx, dy)
                if length <= 1e-6:
                    continue
                nx = -dy / length
                ny = dx / length
                half = max(32.0, min(72.0, board_rect.w * 0.072))
                thickness = max(18.0, min(32.0, board_rect.w * 0.031))
                # 칸 사이 벽을 화면 좌표로 계산
                p1 = (mx - (nx * half), my - (ny * half))
                p2 = (mx + (nx * half), my + (ny * half))
                tx, ty = (p2[0] - p1[0], p2[1] - p1[1])
                tlen = math.hypot(tx, ty)
                if tlen <= 1e-6:
                    continue
                # 로컬 직사각형(흰 바탕) 내부에 작은 체크무늬를 채운 후 회전 배치
                w = int(max(26, tlen))
                h = int(max(16, thickness))
                pad = 6
                surf = pg.Surface((w + pad * 2, h + pad * 2), pg.SRCALPHA)
                rect = pg.Rect(pad, pad, w, h)
                pg.draw.rect(surf, (250, 250, 250), rect, border_radius=max(4, h // 4))

                # 체크는 더 작게, 그리고 흰 사각형 안쪽으로만
                inner = rect.inflate(-6, -6)
                check = max(4, int(h * 0.28))
                rows = max(1, inner.h // check + 1)
                cols = max(1, inner.w // check + 1)
                for ry in range(rows):
                    for cx in range(cols):
                        if (ry + cx) % 2 != 0:
                            continue
                        x = inner.x + (cx * check)
                        y = inner.y + (ry * check)
                        sq = pg.Rect(x, y, check, check).clip(inner)
                        if sq.w > 0 and sq.h > 0:
                            pg.draw.rect(surf, (22, 22, 22), sq)

                pg.draw.rect(surf, (20, 20, 20), rect, width=2, border_radius=max(4, h // 4))

                angle = -math.degrees(math.atan2(ty, tx))
                rot = pg.transform.rotate(surf, angle)
                screen.blit(rot, rot.get_rect(center=(int(mx), int(my))))

        # 능력칸 선택 하이라이트
        if current_phase in ("AbilitySelectStun", "AbilitySelectRemove", "AbilitySelectBarricade"):
            overlay = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            if current_phase == "AbilitySelectStun":
                ring_color = (122, 199, 255, 120)
                dot_color = (193, 229, 255, 180)
                for x, y in inner_path:
                    pg.draw.circle(overlay, ring_color, (int(x), int(y)), inner_pick_radius, width=2)
                    pg.draw.circle(overlay, dot_color, (int(x), int(y)), 4)
            elif current_phase == "AbilitySelectRemove":
                ring_color = (255, 140, 140, 120)
                dot_color = (255, 198, 198, 180)
                for x, y in inner_path:
                    pg.draw.circle(overlay, ring_color, (int(x), int(y)), inner_pick_radius, width=2)
                    pg.draw.circle(overlay, dot_color, (int(x), int(y)), 4)
            else:
                # 바리케이드 설치 안내 원은 가시성을 위해 검은색/굵은 선으로 표시한다.
                ring_color = (0, 0, 0, 210)
                dot_color = (0, 0, 0, 245)
                for i in range(len(board_path)):
                    x, y = _edge_midpoint(i)
                    pg.draw.circle(overlay, ring_color, (int(x), int(y)), outer_pick_radius, width=5)
                    pg.draw.circle(overlay, dot_color, (int(x), int(y)), 5)
            screen.blit(overlay, (0, 0))

        # 블루 활성 말 이동 trajectory (반투명 파란 선 + 종착지 마커)
        # 이동 중에는 현재 1칸을 제외한 "남은 경로"만 표시한다.
        route_start = -1
        remaining = 0
        if current_phase == "BluePreMove" and blue_active_token_i is not None and blue_active_steps_left > 0:
            route_start = blue_tokens[blue_active_token_i]
            remaining = blue_active_steps_left
        elif current_phase == "InnerMove" and blue_active_token_i is not None and blue_active_steps_left > 1:
            route_start = blue_active_to
            remaining = blue_active_steps_left - 1

        if route_start >= 0 and remaining > 0:
            route = inner_route_points(inner_path, route_start, remaining)
            if len(route) >= 2:
                fx = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
                pg.draw.lines(fx, (86, 214, 138, 132), False, [(int(x), int(y)) for x, y in route], 5)
                end_x, end_y = route[-1]
                pg.draw.circle(fx, (104, 228, 150, 174), (int(end_x), int(end_y)), 14, width=3)
                pg.draw.circle(fx, (186, 248, 206, 146), (int(end_x), int(end_y)), 6)
                screen.blit(fx, (0, 0))

        # 이동 예정 칸 번호 데이터(실제 렌더링은 소주병 이후 레이어에서 처리)
        preview_steps = 0
        label_start = 1
        preview_first_step_of_turn = False
        if current_phase in ("PlayerPreMove", "Move") and move_left > 0:
            preview_steps = move_left
            moved_steps = max(0, move_total - move_left)
            label_start = moved_steps + 1
            # 턴의 첫 스텝일 때만 숏컷 시작칸 규칙을 프리뷰에 반영한다.
            preview_first_step_of_turn = moved_steps == 0
        elif current_phase == "Throw" and can_throw and (hovered or is_charging):
            # 단일 주사위 기준 가능한 눈금(1~6) 전체를 미리 표시한다.
            preview_steps = 6
            label_start = 1
            preview_first_step_of_turn = True

        # Token (이동 중에는 칸 단위 ease-out으로 보간)
        if current_phase == "Move" and move_left > 0:
            now_ms = pg.time.get_ticks()
            elapsed = max(0, now_ms - step_start_ms)
            raw_t = min(1.0, elapsed / float(max(1, step_duration_ms)))
            t = ease_out_cubic(raw_t)
            if step_path_points is not None and len(step_path_points) >= 2:
                token_x, token_y = polyline_position(step_path_points, t)
            else:
                from_xy = _player_cell_xy(step_from_position)
                to_xy = _player_cell_xy(step_to_position)
                token_x, token_y = parabolic_step_position(from_xy, to_xy, t)
        elif current_phase == "PlayerBarricadeBounce":
            now_ms = pg.time.get_ticks()
            elapsed = max(0, now_ms - player_bounce_start_ms)
            p = min(1.0, elapsed / float(max(1, player_bounce_duration_ms)))
            if p <= 0.5:
                q = ease_out_cubic(p / 0.5)
                travel_t = BARRICADE_BOUNCE_REACH_T * q
            else:
                q = ease_in_cubic((p - 0.5) / 0.5)
                travel_t = BARRICADE_BOUNCE_REACH_T * (1.0 - q)
            from_xy = _player_cell_xy(player_bounce_from_position)
            to_xy = _player_cell_xy(player_bounce_to_position)
            token_x, token_y = parabolic_step_position(from_xy, to_xy, travel_t)
        else:
            token_x, token_y = _player_cell_xy(token_position)
        now_ms_arrow = pg.time.get_ticks()
        # 보드 위 플레이어 말을 더 키우고, 지정 좌표의 중심에 정확히 맞춘다.
        player_size = max(93, int(board_rect.w * 0.1575 * 1.5))
        player_img = get_unit_image("player_2", player_size)
        player_rect = player_img.get_rect()
        player_visual = player_img.get_bounding_rect(min_alpha=1)
        if player_visual.w > 0 and player_visual.h > 0:
            # 실제 보이는 픽셀 중심이 보드 칸 중심과 일치하도록 배치한다.
            player_rect.x = int(round(token_x - player_visual.centerx))
            player_rect.y = int(round(token_y - player_visual.centery))
        else:
            player_rect.center = (int(round(token_x)), int(round(token_y)))
        # 플레이어가 이동 준비/이동 중일 때는 화살표가 소주병에 가려지지 않도록
        # 플레이어 레이어 전체를 소주병 뒤가 아니라 앞에서 렌더링한다.
        player_over_blue = current_phase in ("PlayerPreMove", "Move", "PlayerBarricadeBounce")

        def _draw_player_layer() -> None:
            screen.blit(player_img, player_rect.topleft)
            if (current_phase in ("PlayerPreMove", "Move")) and move_left > 0:
                arrow_size = max(18, int(player_size * 0.34))
                arrow_img = get_unit_arrow_image(arrow_size)
                bob = math.sin(now_ms_arrow * 0.0105) * 6.0
                arrow_rect = arrow_img.get_rect(
                    midbottom=(int(round(token_x)), int(round(player_rect.top - 6 + bob)))
                )
                screen.blit(arrow_img, arrow_rect.topleft)

        if not player_over_blue:
            _draw_player_layer()

        # Center cluster panel (button, bar, dice) - semi-transparent
        cluster_panel = pg.Surface(cluster_rect.size, pg.SRCALPHA)
        draw_rounded_panel(
            cluster_panel,
            cluster_panel.get_rect(),
            (24, 20, 17, 185),
            (142, 104, 62, 220),
            radius=18,
        )
        screen.blit(cluster_panel, cluster_rect.topleft)

        # 내부 루프 적 말
        blue_active_pos: tuple[float, float] | None = None
        if current_phase == "InnerMove" and blue_active_token_i is not None:
            now_ms = pg.time.get_ticks()
            elapsed = max(0, now_ms - blue_active_start_ms)
            raw_t = min(1.0, elapsed / float(max(1, blue_active_duration_ms)))
            t = ease_out_cubic(raw_t)
            blue_active_pos = parabolic_step_position(
                inner_path[blue_active_from],
                inner_path[blue_active_to],
                t,
            )

        # 내부 루프 적 말을 더 키우고, 같은 칸에서는 축소 + 균등 배치를 적용한다.
        blue_size = max(54, int(board_rect.w * 0.086))
        blue_draw_centers: dict[int, tuple[float, float]] = {}
        stationary_groups: dict[int, list[int]] = {}
        for i, idx in enumerate(blue_tokens):
            if blue_active_pos is not None and i == blue_active_token_i:
                continue
            stationary_groups.setdefault(idx, []).append(i)

        blue_layout: dict[int, tuple[float, float, int]] = {}
        for idx, token_ids in stationary_groups.items():
            cx, cy = inner_path[idx]
            count = len(token_ids)
            if count <= 1:
                blue_layout[token_ids[0]] = (cx, cy, blue_size)
                continue

            shrink_ratio = max(0.68, 1.0 - ((count - 1) * 0.10))
            stacked_size = max(28, int(blue_size * shrink_ratio))
            spread_radius = max(
                10.0,
                (stacked_size * 0.34) + ((count - 1) * (stacked_size * 0.07)),
            )
            start_angle = (-math.pi / 2.0) - (math.pi / count if (count % 2 == 0) else 0.0)

            for order, token_i in enumerate(token_ids):
                angle = start_angle + ((2.0 * math.pi * order) / count)
                px = cx + (math.cos(angle) * spread_radius)
                py = cy + (math.sin(angle) * spread_radius)
                blue_layout[token_i] = (px, py, stacked_size)

        now_ms_draw = pg.time.get_ticks()
        alive_remove_effects: list[dict[str, float]] = []
        remove_effect_progress: dict[int, float] = {}
        for e in blue_remove_effects:
            elapsed = now_ms_draw - e["start_ms"]
            duration = max(1.0, e["duration_ms"])
            if elapsed < 0 or elapsed > duration:
                continue
            alive_remove_effects.append(e)
            remove_effect_progress[int(e["token_i"])] = float(elapsed / duration)
        blue_remove_effects = alive_remove_effects
        alive_spawn_effects: list[dict[str, float]] = []
        spawn_effect_progress: dict[int, float] = {}
        for e in blue_spawn_effects:
            elapsed = now_ms_draw - e["start_ms"]
            duration = max(1.0, e["duration_ms"])
            if elapsed < 0 or elapsed > duration:
                continue
            alive_spawn_effects.append(e)
            spawn_effect_progress[int(e["token_i"])] = float(elapsed / duration)
        blue_spawn_effects = alive_spawn_effects
        summoning_active = bool(spawn_effect_progress)

        for i, idx in enumerate(blue_tokens):
            is_stunned_visual = _is_blue_stunned_visual(i)
            base_x, base_y = inner_path[idx]
            if blue_active_pos is not None and i == blue_active_token_i:
                bx, by = blue_active_pos
                draw_size = blue_size
            else:
                bx, by, draw_size = blue_layout.get(i, (base_x, base_y, blue_size))

            remove_p = remove_effect_progress.get(i)
            if remove_p is not None:
                shake_x = math.sin((now_ms_draw * 0.06) + (i * 1.7)) * (8.0 * (1.0 - remove_p))
                bx += shake_x

            # 플레이어와 조우한 적은 MeetPopup 동안 크게 점프한다(칸을 벗어나는 연출 허용).
            if (meet_greeting_active or meet_popup_active) and (i in meet_popup_enemy_ids) and (remove_p is None):
                jump_cycle_ms = 820.0
                jump_t = ((now_ms_draw + (i * 130.0)) % jump_cycle_ms) / jump_cycle_ms
                # 0~1에서 포물선(4t(1-t))을 만들어 최고점이 분명히 보이게 한다.
                jump_arc = 4.0 * jump_t * (1.0 - jump_t)
                jump_h = max(58.0, draw_size * 1.35) * jump_arc
                by -= jump_h

            blue_draw_centers[i] = (bx, by)
            unit_kind = blue_token_types[i] if 0 <= i < len(blue_token_types) else _random_enemy_unit_type()
            unit_img = get_unit_image(unit_kind, draw_size)
            spawn_p = spawn_effect_progress.get(i)
            token_rect = pg.Rect(0, 0, draw_size, draw_size)
            token_rect.center = (int(round(bx)), int(round(by)))
            draw_img = unit_img
            if remove_p is None and spawn_p is not None:
                p = max(0.0, min(1.0, spawn_p))
                eased = ease_out_cubic(p)
                summon_h = max(1, int(round(draw_size * eased)))
                draw_img = pg.transform.smoothscale(unit_img, (draw_size, summon_h))
                token_rect = draw_img.get_rect(
                    midbottom=(int(round(bx)), int(round(by + (draw_size * 0.5))))
                )

            if remove_p is not None:
                rp = max(0.0, min(1.0, remove_p))
                alpha = int(255 * (1.0 - rp))
                tmp = unit_img.copy()
                # 제거 연출 동안 이미지 자체에 붉은 기운을 점점 강하게 얹는다.
                tint_p = 0.30 + (0.70 * rp)
                tint_add = pg.Surface((token_rect.w, token_rect.h), pg.SRCALPHA)
                tint_add.fill((int(92 * tint_p), int(26 * tint_p), int(18 * tint_p), 0))
                tmp.blit(tint_add, (0, 0), special_flags=pg.BLEND_RGBA_ADD)
                tint_sub = pg.Surface((token_rect.w, token_rect.h), pg.SRCALPHA)
                tint_sub.fill((0, int(24 * tint_p), int(40 * tint_p), 0))
                tmp.blit(tint_sub, (0, 0), special_flags=pg.BLEND_RGBA_SUB)
                tmp.set_alpha(alpha)
                screen.blit(tmp, token_rect.topleft)
            else:
                screen.blit(draw_img, token_rect.topleft)
                if is_stunned_visual:
                    stun_img = get_stun_effect_image(max(16, int(draw_size * 0.92)))
                    cycle_ms = STUN_SPIN_CYCLE_MS
                    turns_per_cycle = 2  # 사이클당 정수 바퀴 회전으로 경계 이음새를 없앤다.
                    phase_ms = float((i * 137) % int(cycle_ms))
                    cycle_p = ((now_ms_draw + phase_ms) % cycle_ms) / cycle_ms
                    spin_angle = cycle_p * (360.0 * turns_per_cycle)
                    spin = pg.transform.rotozoom(stun_img, -spin_angle, 1.0)
                    spin.set_alpha(172)
                    screen.blit(spin, spin.get_rect(center=token_rect.center))

        if current_phase in ("BluePreMove", "InnerMove") and blue_active_token_i is not None and (0 <= blue_active_token_i < len(blue_tokens)):
            if current_phase == "InnerMove" and blue_active_pos is not None:
                bx, by = blue_active_pos
                active_size = blue_size
            else:
                bx, by, active_size = blue_layout.get(
                    blue_active_token_i,
                    (inner_path[blue_tokens[blue_active_token_i]][0], inner_path[blue_tokens[blue_active_token_i]][1], blue_size),
                )
            arrow_size = max(14, int(active_size * 0.44))
            arrow_img = get_unit_arrow_image(arrow_size)
            bob = math.sin((now_ms_arrow * 0.0105) + (blue_active_token_i * 0.45)) * 6.0
            arrow_rect = arrow_img.get_rect(
                midbottom=(int(round(bx)), int(round(by - (active_size * 0.56) + bob)))
            )
            screen.blit(arrow_img, arrow_rect.topleft)

        if player_over_blue:
            _draw_player_layer()

        # 이동 예정 칸 번호를 소주병보다 위 레이어에 렌더링한다.
        if preview_steps > 0:
            corner_cells_1b = {1, 7, 13, 19}
            preview_cells = _preview_path_cells(
                token_position,
                preview_steps,
                first_step_of_turn=preview_first_step_of_turn,
            )
            # 본문 숫자는 별도 레이어에 먼저 흰색으로 렌더링한 뒤, 레이어 알파로 반투명 처리한다.
            preview_text_layer = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            preview_corner_text_layer = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            for offset, idx in enumerate(preview_cells, start=1):
                label = label_start + (offset - 1)
                px, py = _player_cell_xy(idx)
                is_corner = (idx + 1) in corner_cells_1b
                label_font = font_path_num_corner if is_corner else font_path_num
                label_text = str(label)
                txt = label_font.render(label_text, True, (255, 255, 255)).convert_alpha()
                txt_rect = txt.get_rect(center=(int(px), int(py)))

                outline = label_font.render(label_text, True, (12, 12, 12)).convert_alpha()
                outline.set_alpha(132 if is_corner else 120)
                target_layer = preview_corner_text_layer if is_corner else preview_text_layer
                for ox, oy in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
                    o_rect = outline.get_rect(center=(int(px + ox), int(py + oy)))
                    target_layer.blit(outline, o_rect)
                target_layer.blit(txt, txt_rect)

            preview_blink_cycle_ms = 2000
            preview_blink_t = (now_ms_draw % preview_blink_cycle_ms) / preview_blink_cycle_ms
            preview_blink_strength = 0.5 + (0.5 * math.sin(preview_blink_t * math.tau))
            preview_text_alpha = int(118 + (82 * preview_blink_strength)) * 1.2
            preview_corner_alpha = int(132 + (68 * preview_blink_strength)) * 1.2
            preview_text_layer.set_alpha(preview_text_alpha)
            preview_corner_text_layer.set_alpha(preview_corner_alpha)
            screen.blit(preview_text_layer, (0, 0))
            screen.blit(preview_corner_text_layer, (0, 0))

        if current_phase == "StunHammer" and stun_hammer_effect is not None:
            picked_cell = int(stun_hammer_effect.get("cell_idx", -1))
            if 0 <= picked_cell < len(inner_path):
                hx, hy = inner_path[picked_cell]
                elapsed = max(0.0, now_ms_draw - float(stun_hammer_effect.get("start_ms", now_ms_draw)))
                impact_width_px = max(76.0, board_rect.w * 0.118)
                if elapsed < float(max(1, stun_hammer_swing_ms)):
                    p = min(1.0, elapsed / float(max(1, stun_hammer_swing_ms)))
                    # 천천히 시작해서 점점 빨라지며 내려치도록 가속 보간을 사용한다.
                    eased = ease_in_cubic(p)
                    # 60도 위에서 시작해 0도로 내려친다.
                    swing_angle = -HAMMER_SWING_START_DEG * (1.0 - eased)
                    blit_hammer_swing(
                        "hitting",
                        (hx, hy),
                        impact_width_px=impact_width_px,
                        angle_deg=swing_angle,
                        alpha=int(208 + (47 * eased)),
                    )
                else:
                    hold_p = min(
                        1.0,
                        (elapsed - float(stun_hammer_swing_ms)) / float(max(1, stun_hammer_hit_hold_ms)),
                    )
                    blit_hammer_swing(
                        "hit",
                        (hx, hy),
                        impact_width_px=impact_width_px,
                        angle_deg=0.0,
                        alpha=255,
                    )
                    shock = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
                    shock_alpha = int(132 * (1.0 - hold_p))
                    if shock_alpha > 0:
                        pg.draw.circle(
                            shock,
                            (255, 246, 216, shock_alpha),
                            (int(hx), int(hy)),
                            max(16, int(board_rect.w * 0.028)),
                            width=2,
                        )
                        screen.blit(shock, (0, 0))

        # Meet 이펙트 렌더링 (캐릭터 기준)
        alive_effects: list[dict[str, float]] = []
        for e in meet_effects:
            elapsed = now_ms_draw - e["start_ms"]
            if elapsed < 0 or elapsed > e["duration_ms"]:
                continue
            blue_i = int(e.get("blue_i", -1))
            if blue_i not in blue_draw_centers:
                continue
            alive_effects.append(e)
            p = max(0.0, min(1.0, elapsed / e["duration_ms"]))
            alpha = int(220 * (1.0 - p))
            ring_r = int(14 + (34 * p))

            px, py = token_x, token_y
            bx, by = blue_draw_centers[blue_i]
            fx = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            line_color = (255, 214, 124, max(30, alpha // 2))
            ring_color = (255, 239, 171, alpha)
            pg.draw.line(fx, line_color, (px, py), (bx, by), width=2)
            pg.draw.circle(fx, ring_color, (int(px), int(py)), ring_r, width=3)
            pg.draw.circle(fx, ring_color, (int(bx), int(by)), ring_r, width=3)
            screen.blit(fx, (0, 0))
        meet_effects = alive_effects

        # Meet 번개 연출 (2초, 0.3초마다 랜덤 지그재그 갱신)
        if current_phase == "MeetLightning" and meet_pending_blue_ids:
            if now_ms_draw >= meet_lightning_next_refresh_ms:
                refreshed_paths: dict[int, list[tuple[list[tuple[float, float]], bool]]] = {}
                start_xy = (token_x, token_y)
                for blue_i in sorted(meet_pending_blue_ids):
                    if blue_i not in blue_draw_centers:
                        continue
                    end_xy = blue_draw_centers[blue_i]
                    dist = max(1.0, math.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1]))
                    segs = max(5, min(11, int(dist / 28.0)))
                    jitter = max(8.0, min(24.0, dist * 0.10))
                    refreshed_paths[blue_i] = _build_lightning_bundle(start_xy, end_xy, segs, jitter)
                meet_lightning_paths = refreshed_paths
                meet_lightning_next_refresh_ms = now_ms_draw + meet_lightning_refresh_ms

            lightning_fx = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            for bolts in meet_lightning_paths.values():
                for pts, is_heavy in bolts:
                    if len(pts) < 2:
                        continue
                    int_pts = [(int(x), int(y)) for x, y in pts]
                    if is_heavy:
                        pg.draw.lines(lightning_fx, (255, 188, 22, 96), False, int_pts, 11)
                        pg.draw.lines(lightning_fx, (255, 222, 96, 208), False, int_pts, 6)
                        pg.draw.lines(lightning_fx, (255, 248, 212, 236), False, int_pts, 3)
                    else:
                        pg.draw.lines(lightning_fx, (255, 194, 38, 84), False, int_pts, 7)
                        pg.draw.lines(lightning_fx, (255, 226, 118, 192), False, int_pts, 4)
                        pg.draw.lines(lightning_fx, (255, 250, 214, 232), False, int_pts, 2)
            screen.blit(lightning_fx, (0, 0))

        # 블루 수면 Z 애니메이션
        if current_phase == "BlueSleep":
            sleep_elapsed = max(0, pg.time.get_ticks() - phase_timer_start_ms)
            sleep_p = min(1.0, sleep_elapsed / float(max(1, blue_sleep_duration_ms)))
            sleep_targets = [ti for ti in blue_sleep_batch_token_ids if 0 <= ti < len(blue_tokens)]
            if (not sleep_targets) and blue_active_token_i is not None and (0 <= blue_active_token_i < len(blue_tokens)):
                sleep_targets = [blue_active_token_i]
            for order, token_i in enumerate(sleep_targets):
                bx, by = inner_path[blue_tokens[token_i]]
                phase_shift = (order % 3) * 0.08
                for i, phase in enumerate((0.0, 0.32, 0.64)):
                    p = sleep_p - phase - phase_shift
                    if p <= 0.0:
                        continue
                    p = min(1.0, p / 0.36)
                    zz_alpha = int(224 * (1.0 - p))
                    zz_size = int(18 + (22 * p))
                    zz_font = load_font(zz_size, "keriskedu_bold")
                    zz_fill = zz_font.render("Z", True, (255, 255, 255)).convert_alpha()
                    zz_outline = zz_font.render("Z", True, (12, 12, 12)).convert_alpha()
                    zz = pg.Surface(
                        (zz_outline.get_width() + 2, zz_outline.get_height() + 2),
                        pg.SRCALPHA,
                    )
                    for ox, oy in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
                        zz.blit(zz_outline, (ox, oy))
                    zz.blit(zz_fill, (1, 1))
                    zz.set_alpha(max(0, zz_alpha))
                    z_y = by - int(blue_size * 0.62) - (34 * p) - (i * 5)
                    z_x = bx + (i * 9) + (6 * p)
                    screen.blit(zz, zz.get_rect(center=(int(z_x), int(z_y))))

        # Gauge
        gauge_visibility = max(0.0, min(1.0, dice_control_ui_progress_now))
        if gauge_visibility > 0.01:
            gauge_vis_eased = ease_out_cubic(gauge_visibility)
            # off 전환 마지막 프레임에서 얇은 갈색 테두리 잔상이 보이지 않게 컷오프한다.
            if gauge_vis_eased >= 0.12:
                gauge_render_rect = gauge_rect.copy()
                if gauge_vis_eased < 0.999:
                    visible_h = max(1, int(round(gauge_rect.h * gauge_vis_eased)))
                    gauge_render_rect.h = min(gauge_rect.h, visible_h)
                    gauge_render_rect.y = gauge_rect.bottom - gauge_render_rect.h

                border_radius = max(2, min(8, gauge_render_rect.h // 2))
                pg.draw.rect(screen, BAR_BG, gauge_render_rect, border_radius=border_radius)
                if dice_control_mode == "premium" and gauge_render_rect.h >= 10:
                    segment_count = 6
                    inner = gauge_render_rect.inflate(-4, -4)
                    if inner.w > 2 and inner.h > 2:
                        ratio = min(max(current_gauge / float(max(1, max_gauge)), 0.0), 1.0)
                        fill_w = int(inner.w * ratio)
                        if fill_w > 0:
                            fill_rect = pg.Rect(inner.x, inner.y, fill_w, inner.h)
                            pg.draw.rect(screen, (228, 182, 96), fill_rect, border_radius=5)

                        # 분할선은 유지하되, 채움은 연속적으로 흐르도록 렌더링한다.
                        for i in range(1, segment_count):
                            sx = inner.x + int(round((inner.w * i) / float(segment_count)))
                            pg.draw.line(screen, (106, 92, 74), (sx, inner.y), (sx, inner.bottom), width=2)

                        selected = _premium_gauge_value() - 1
                        seg_left = inner.x + int(round((inner.w * selected) / float(segment_count)))
                        seg_right = inner.x + int(round((inner.w * (selected + 1)) / float(segment_count)))
                        seg_w = max(1, seg_right - seg_left)
                        selected_rect = pg.Rect(seg_left, inner.y, seg_w, inner.h)
                        pg.draw.rect(screen, (168, 148, 116), selected_rect, width=1, border_radius=5)

                        flash_elapsed = -1
                        if premium_segment_flash_start_ms >= 0:
                            flash_elapsed = max(0, now_ms_draw - premium_segment_flash_start_ms)
                        if (
                            premium_segment_flash_segment >= 0
                            and flash_elapsed >= 0
                            and flash_elapsed <= premium_segment_flash_duration_ms
                        ):
                            flash_t = flash_elapsed / float(max(1, premium_segment_flash_duration_ms))
                            pulse = math.sin(flash_t * math.pi)
                            flash_idx = max(0, min(segment_count - 1, premium_segment_flash_segment))
                            flash_left = inner.x + int(round((inner.w * flash_idx) / float(segment_count)))
                            flash_right = inner.x + int(round((inner.w * (flash_idx + 1)) / float(segment_count)))
                            flash_w = max(1, flash_right - flash_left)
                            flash_rect = pg.Rect(flash_left, inner.y, flash_w, inner.h)

                            glow_pad_x = int(8 * pulse)
                            glow_pad_y = int(4 * pulse)
                            glow_rect = flash_rect.inflate(glow_pad_x * 2, glow_pad_y * 2)
                            glow_fx = pg.Surface((max(1, glow_rect.w), max(1, glow_rect.h)), pg.SRCALPHA)
                            glow_alpha = int(170 * pulse)
                            pg.draw.rect(
                                glow_fx,
                                (255, 242, 194, glow_alpha),
                                glow_fx.get_rect(),
                                border_radius=6,
                            )
                            screen.blit(glow_fx, glow_rect.topleft)
                            pg.draw.rect(screen, (255, 238, 186), flash_rect, width=2, border_radius=5)
                        elif flash_elapsed > premium_segment_flash_duration_ms:
                            premium_segment_flash_start_ms = -1
                            premium_segment_flash_segment = -1
                else:
                    fill_w = int(gauge_render_rect.w * (current_gauge / max_gauge))
                    if fill_w > 0:
                        fill_rect = pg.Rect(
                            gauge_render_rect.x,
                            gauge_render_rect.y,
                            fill_w,
                            gauge_render_rect.h,
                        )
                        pg.draw.rect(screen, BAR_FILL, fill_rect, border_radius=border_radius)
                border_w = 1 if gauge_render_rect.h < 8 else 2
                pg.draw.rect(screen, (186, 154, 104), gauge_render_rect, width=border_w, border_radius=border_radius)

        # Button
        meet_active = (not board_game_over) and (pg.time.get_ticks() <= meet_banner_until_ms)
        saved_drink_banner_active = (not board_game_over) and (pg.time.get_ticks() <= saved_drink_banner_until_ms)
        if board_game_over:
            button_text = board_game_over_text
            button_font = font_button_bold
        elif saved_drink_banner_active:
            button_text = saved_drink_banner_text
            button_font = font_button_bold
        elif meet_active:
            button_text = "!!조우!!"
            button_font = font_button_bold
        elif summoning_active:
            button_text = "소환 중..."
            button_font = font_button_bold
        else:
            active_enemy_name = "술이"
            if blue_active_token_i is not None and 0 <= blue_active_token_i < len(blue_token_names):
                active_enemy_name = str(blue_token_names[blue_active_token_i])
            if current_phase == "Move":
                button_text = "움직임..."
            elif current_phase == "PlayerBarricadeBounce":
                button_text = "막힘!"
            elif current_phase == "PlayerPreMove":
                button_text = "플레이어 준비..."
            elif current_phase == "PlayerPostMove":
                button_text = "플레이어 종료..."
            elif current_phase == "CellInfoPopup":
                button_text = "칸 정보"
            elif current_phase == "DiceItemPopup":
                button_text = "아이템 발견!"
            elif current_phase == "LawInput":
                button_text = "법 입력 중..."
            elif current_phase == "LawInputSubmitDelay":
                button_text = "법 제정 중..."
            elif current_phase == "MeetGreeting":
                button_text = "안녕!"
            elif current_phase == "MeetPopupFollowupDelay":
                button_text = "잠시만..."
            elif current_phase == "LandedInfoPopupDelay":
                button_text = "잠시만..."
            elif current_phase == "MeetPopup":
                button_text = "안뇽!"
            elif current_phase == "MeetLightning":
                button_text = "대치 중..."
            elif current_phase == "TurnEffectNotice":
                button_text = "턴 효과 발동!"
            elif current_phase == "InnerMove":
                button_text = f"{active_enemy_name} 이동 중..."
            elif current_phase == "BlueSleep":
                button_text = "자는 소주들..."
            elif current_phase == "BlueStun":
                button_text = "..."
            elif current_phase == "BlueRemoveEffect":
                button_text = f"{active_enemy_name} 제거 중..."
            elif current_phase == "BluePreMove":
                button_text = f"{active_enemy_name} 준비..."
            elif current_phase == "BluePostMove":
                button_text = f"..."
            elif current_phase == "AbilitySelectStun":
                button_text = "망치 타임!!!"
            elif current_phase == "AbilitySelectRemove":
                button_text = "전부 제거"
            elif current_phase == "AbilitySelectBarricade":
                button_text = "바리케이드 설치"
            elif current_phase == "StunHammer":
                button_text = "내리치기!"
            elif current_phase == "CAHChoicePopup":
                button_text = "불안한 선택"
            elif current_phase == "CAHExplainPopup":
                button_text = "불안한 선택 변명 타임"
            elif current_phase == "RollResultDelay":
                button_text = str(last_total or "")
            elif is_resolving:
                button_text = "굴리는 중..."
            else:
                if is_charging:
                    button_text = "놓기"
                else:
                    button_text = "주사위 굴리기"
            button_font = font_button
        button_text = _system_message_text(button_text)
        draw_button(
            screen,
            button_rect,
            button_text,
            button_font,
            hovered,
            is_charging,
            disabled=board_game_over or is_resolving or current_phase != "Throw" or law_delete_confirm_active,
        )
        mode_disabled = board_game_over or (not mode_toggle_enabled)
        mode_icon_size = int(mode_button_rect.w * (0.96 if mode_button_hovered and (not mode_disabled) else 0.90))
        mode_icon = get_dice_control_icon(dice_control_mode, mode_icon_size)
        if mode_disabled:
            mode_icon = mode_icon.copy()
            mode_icon.set_alpha(130)
        mode_icon_rect = mode_icon.get_rect(center=mode_button_rect.center)
        screen.blit(mode_icon, mode_icon_rect.topleft)

        # 불안한 선택 확률 게이지
        cah_percent = max(0, min(100, int(round(cah_probability * 100.0))))
        cah_bar_rect = cah_gauge_rect.copy()
        pg.draw.rect(screen, (36, 27, 21), cah_bar_rect, border_radius=14)
        inner_cah_rect = cah_bar_rect.inflate(-6, -6)
        if inner_cah_rect.w > 0 and inner_cah_rect.h > 0:
            if cah_probability > 0.0:
                fill_h = max(1, int(round(inner_cah_rect.h * min(1.0, cah_probability))))
                cah_fill_rect = pg.Rect(
                    inner_cah_rect.x,
                    inner_cah_rect.bottom - fill_h,
                    inner_cah_rect.w,
                    fill_h,
                )
                pg.draw.rect(screen, (188, 88, 64), cah_fill_rect, border_radius=11)
                hot_h = max(8, min(cah_fill_rect.h, 26))
                hot_rect = pg.Rect(
                    cah_fill_rect.x,
                    cah_fill_rect.y,
                    cah_fill_rect.w,
                    hot_h,
                )
                pg.draw.rect(screen, (240, 182, 118), hot_rect, border_radius=11)
            for tick_idx in range(1, 10):
                tick_y = inner_cah_rect.bottom - int(round((inner_cah_rect.h * tick_idx) / 10.0))
                pg.draw.line(
                    screen,
                    (92, 72, 58),
                    (inner_cah_rect.x + 4, tick_y),
                    (inner_cah_rect.right - 4, tick_y),
                    width=1,
                )
        pg.draw.rect(screen, (170, 136, 102), cah_bar_rect, width=2, border_radius=14)
        cah_label_top = font_law_hint.render("불안한", True, (76, 46, 34))
        screen.blit(
            cah_label_top,
            cah_label_top.get_rect(center=(cah_bar_rect.centerx, cah_bar_rect.y - 34)),
        )
        cah_label_bottom = font_law_hint.render("선택", True, (76, 46, 34))
        screen.blit(
            cah_label_bottom,
            cah_label_bottom.get_rect(center=(cah_bar_rect.centerx, cah_bar_rect.y - 16)),
        )
        cah_percent_surf = font_deck_button.render(f"{cah_percent}%", True, (92, 56, 40))
        screen.blit(
            cah_percent_surf,
            cah_percent_surf.get_rect(center=(cah_bar_rect.centerx, cah_bar_rect.bottom + 18)),
        )
        for effect_name in turn_effect_names:
            effect_rect = turn_effect_rects[effect_name]
            scale = 1.0
            if hovered_turn_effect == effect_name:
                scale += turn_effect_hover_scale_bonus

            pulse_start_ms = turn_effect_toggle_pulse_start_ms.get(effect_name, -1)
            if pulse_start_ms >= 0:
                pulse_elapsed = max(0, now_ms_draw - pulse_start_ms)
                pulse_duration = max(1, turn_effect_toggle_pulse_duration_ms)
                if pulse_elapsed <= pulse_duration:
                    pulse_t = pulse_elapsed / float(pulse_duration)
                    pulse_strength = 1.0 - abs((pulse_t * 2.0) - 1.0)
                    scale += turn_effect_toggle_scale_peak * max(0.0, pulse_strength)
                else:
                    turn_effect_toggle_pulse_start_ms[effect_name] = -1

            draw_size = max(16, int(round(effect_rect.w * scale)))
            icon = get_turn_effect_icon(
                effect_name,
                turn_effect_states.get(effect_name, False),
                draw_size,
            )
            icon_rect = icon.get_rect(center=effect_rect.center)
            screen.blit(icon, icon_rect.topleft)

        if active_temp_effects:
            active_block_h = (temp_effect_icon_size * len(active_temp_effects)) + (
                temp_effect_gap * max(0, len(active_temp_effects) - 1)
            )
            # 구분선은 상단 기준으로 정렬해 아래로 처져 보이지 않게 한다.
            divider_h = max(turn_effect_grid_h, active_block_h)
            divider_top = turn_effect_grid_y
            pg.draw.line(
                screen,
                (126, 144, 168),
                (top_effect_divider_x, divider_top),
                (top_effect_divider_x, divider_top + divider_h),
                width=2,
            )

        for effect_name in active_temp_effects:
            base_rect = active_temp_effect_rects.get(effect_name)
            if base_rect is None:
                continue
            turns_left = max(0, int(temp_effect_turns.get(effect_name, 0)))
            scale = 1.0
            if hovered_temp_effect == effect_name:
                scale += turn_effect_hover_scale_bonus
            pulse_start_ms = temp_effect_activation_pulse_start_ms.get(effect_name, -1)
            if pulse_start_ms >= 0:
                pulse_elapsed = max(0, now_ms_draw - pulse_start_ms)
                pulse_duration = max(1, temp_effect_activation_pulse_duration_ms)
                if pulse_elapsed <= pulse_duration:
                    pulse_t = pulse_elapsed / float(pulse_duration)
                    pulse_strength = 1.0 - abs((pulse_t * 2.0) - 1.0)
                    scale += 0.14 * max(0.0, pulse_strength)
                else:
                    temp_effect_activation_pulse_start_ms[effect_name] = -1
            draw_size = max(16, int(round(base_rect.w * scale)))
            icon_rect = pg.Rect(0, 0, draw_size, draw_size)
            icon_rect.center = base_rect.center

            cell_idx = temp_effect_cell_map.get(effect_name, 0)
            panel_image = get_cell_panel_image(cell_idx, icon_rect.w, icon_rect.h) if cell_idx > 0 else None
            if panel_image is not None:
                blit_rounded_image(screen, panel_image, icon_rect, radius=10)
            else:
                draw_rounded_panel(screen, icon_rect, (238, 242, 248), (132, 146, 168), radius=10)
                fallback_label = temp_effect_label_map.get(effect_name, effect_name)
                fallback_surf = font_deck_line.render(fallback_label[:2], True, (58, 74, 96))
                screen.blit(fallback_surf, fallback_surf.get_rect(center=icon_rect.center))

            pg.draw.rect(screen, (86, 152, 212), icon_rect, width=2, border_radius=10)

            badge_r = max(10, int(icon_rect.w * 0.18))
            badge_center = (icon_rect.right - badge_r + 1, icon_rect.bottom - badge_r + 1)
            pg.draw.circle(screen, (58, 130, 202), badge_center, badge_r)
            pg.draw.circle(screen, (228, 236, 246), badge_center, badge_r, width=2)
            badge_text = font_temp_effect_counter.render(str(turns_left), True, (246, 250, 255))
            screen.blit(badge_text, badge_text.get_rect(center=badge_center))

        # 법정 입력/표시 패널: 토글/임시효과와 주사위 UI 사이의 컴팩트 한 줄 영역
        draw_rounded_panel(screen, law_panel_rect, (239, 247, 255), (100, 142, 194), radius=10)
        text_left = law_panel_rect.x + 10
        text_right = law_panel_rect.right - 10
        if law_delete_visible:
            text_right = min(text_right, law_delete_rect.left - 8)
        if current_phase == "LawInput":
            pg.draw.rect(screen, (252, 254, 255), law_input_rect, border_radius=10)
            pg.draw.rect(screen, (112, 154, 202), law_input_rect, width=2, border_radius=10)
            typed_law = _sanitize_law_text(law_input_buffer)
            if typed_law:
                typed_line = _ellipsize_single_line(typed_law, font_law_body, law_input_rect.w - 14)
                typed_surf = font_law_body.render(typed_line, True, (36, 62, 94))
                typed_pos = (law_input_rect.x + 8, law_input_rect.centery - (typed_surf.get_height() // 2))
                screen.blit(typed_surf, typed_pos)
                if ((now_ms_draw // 440) % 2) == 0 and typed_line:
                    caret_x = min(law_input_rect.right - 7, typed_pos[0] + typed_surf.get_width() + 2)
                    pg.draw.line(
                        screen,
                        (42, 84, 132),
                        (caret_x, law_input_rect.y + 6),
                        (caret_x, law_input_rect.bottom - 6),
                        width=2,
                    )
            else:
                hint = font_law_hint.render(_system_message_text("법을 한 줄 입력하세요"), True, (112, 132, 156))
                screen.blit(hint, hint.get_rect(midleft=(law_input_rect.x + 8, law_input_rect.centery)))
            draw_button(
                screen,
                law_save_rect,
                "등록",
                font_law_hint,
                law_save_hovered,
                False,
                disabled=False,
            )
        else:
            law_text_line = _sanitize_law_text(active_law_text)
            if law_text_line:
                shown_law = _ellipsize_single_line(law_text_line, font_law_body, max(60, text_right - text_left))
                law_surf = font_law_body.render(shown_law, True, (32, 72, 112))
                law_rect = law_surf.get_rect(
                    x=text_left,
                    centery=law_panel_rect.centery,
                )
                screen.blit(law_surf, law_rect)
            else:
                empty_surf = font_law_hint.render(_system_message_text("등록된 법이 없습니다."), True, (106, 132, 160))
                screen.blit(
                    empty_surf,
                    empty_surf.get_rect(
                        x=text_left,
                        centery=law_panel_rect.centery,
                    ),
                )
            if law_delete_visible:
                delete_fill = (210, 70, 70) if law_delete_hovered else (176, 92, 92)
                pg.draw.rect(screen, delete_fill, law_delete_rect, border_radius=8)
                pg.draw.rect(screen, (246, 228, 228), law_delete_rect, width=1, border_radius=8)
                x_surf = font_law_hint.render("X", True, (255, 245, 245))
                screen.blit(x_surf, x_surf.get_rect(center=law_delete_rect.center))

        # Dice (셔플 중 숫자 변경 타이밍 + 결과 확정 직후 팝)
        dice_scale = 1.0
        if dice_shuffle_pulse_start_ms >= 0:
            shuffle_elapsed = max(0, now_ms_draw - dice_shuffle_pulse_start_ms)
            shuffle_duration = max(1, dice_shuffle_pulse_duration_ms)
            if shuffle_elapsed <= shuffle_duration:
                shuffle_t = shuffle_elapsed / float(shuffle_duration)
                if shuffle_t < 0.5:
                    up_t = shuffle_t / 0.5
                    dice_scale += dice_shuffle_pulse_scale_peak * ease_out_cubic(up_t)
                else:
                    down_t = (shuffle_t - 0.5) / 0.5
                    dice_scale += dice_shuffle_pulse_scale_peak * (1.0 - ease_in_cubic(down_t))
            else:
                dice_shuffle_pulse_start_ms = -1
        if dice_pop_start_ms >= 0:
            dice_elapsed = max(0, now_ms_draw - dice_pop_start_ms)
            dice_duration = max(1, dice_pop_duration_ms)
            if dice_elapsed <= dice_duration:
                dice_t = dice_elapsed / float(dice_duration)
                if dice_t < 0.5:
                    up_t = dice_t / 0.5
                    dice_scale += dice_pop_scale_peak * ease_out_cubic(up_t)
                else:
                    down_t = (dice_t - 0.5) / 0.5
                    dice_scale += dice_pop_scale_peak * (1.0 - ease_in_cubic(down_t))
            else:
                dice_pop_start_ms = -1

        if dice_scale <= 1.001:
            screen.blit(get_dice(dice_value, dice1_rect.w), dice1_rect.topleft)
        else:
            base_dice = get_dice(dice_value, dice1_rect.w)
            pop_w = max(8, int(round(dice1_rect.w * dice_scale)))
            pop_h = max(8, int(round(dice1_rect.h * dice_scale)))
            pop_dice = pg.transform.smoothscale(base_dice, (pop_w, pop_h))
            pop_rect = pop_dice.get_rect(center=dice1_rect.center)
            screen.blit(pop_dice, pop_rect.topleft)

        hovered_effect_name = hovered_turn_effect if hovered_turn_effect is not None else hovered_temp_effect
        if hovered_effect_name is not None and (not turn_effect_notice_active):
            is_temp_effect_hover = hovered_temp_effect is not None and hovered_turn_effect is None
            if is_temp_effect_hover:
                hover_text = temp_effect_hover_messages.get(hovered_effect_name, "")
                hover_title_default = temp_effect_label_map.get(hovered_effect_name, hovered_effect_name)
                anchor_rect = active_temp_effect_rects.get(hovered_effect_name, temp_effect_rects.get(hovered_effect_name))
                hover_fill = (242, 248, 255)
                hover_edge = (92, 152, 204)
                hover_title_color = (30, 62, 96)
                hover_desc_color = (44, 70, 98)
            else:
                hover_text = turn_effect_hover_messages.get(hovered_effect_name, "")
                hover_title_default = turn_effect_display_names.get(hovered_effect_name, hovered_effect_name)
                anchor_rect = turn_effect_rects.get(hovered_effect_name)
                hover_fill = (244, 250, 241)
                hover_edge = (90, 166, 108)
                hover_title_color = (28, 66, 42)
                hover_desc_color = (40, 68, 50)
            if anchor_rect is None:
                anchor_rect = pg.Rect(0, 0, 0, 0)
            if " / " in hover_text:
                hover_title, hover_desc = hover_text.split(" / ", 1)
            else:
                hover_title = hover_title_default
                hover_desc = hover_text
            hover_desc_full = _single_line_text(_system_message_text(hover_desc))
            hover_desc_text_w = font_deck_line.size(hover_desc_full)[0] if hover_desc_full else 0
            hover_w = min(screen_w - 24, max(360, hover_desc_text_w + 24))
            hover_line_h = font_deck_line.get_linesize() + 1
            hover_title_top_pad = 8
            hover_title_desc_gap = 14
            hover_bottom_pad = 10
            hover_h = (
                hover_title_top_pad
                + font_deck_button.get_linesize()
                + hover_title_desc_gap
                + hover_line_h
                + hover_bottom_pad
            )
            hover_rect = pg.Rect(0, 0, hover_w, hover_h)
            hover_rect.centerx = anchor_rect.centerx
            hover_rect.y = anchor_rect.bottom + 10
            if hover_rect.right > screen_w - 12:
                hover_rect.right = screen_w - 12
            if hover_rect.x < 12:
                hover_rect.x = 12
            if hover_rect.bottom > screen_h - 12:
                hover_rect.bottom = anchor_rect.top - 10
            draw_rounded_panel(screen, hover_rect, hover_fill, hover_edge, radius=10)
            hover_title_surf = font_deck_button.render(hover_title, True, hover_title_color)
            hover_title_y = hover_rect.y + hover_title_top_pad
            screen.blit(hover_title_surf, (hover_rect.x + 10, hover_title_y))
            yy = hover_title_y + hover_title_surf.get_height() + hover_title_desc_gap
            hover_desc_line = _ellipsize_single_line(hover_desc_full, font_deck_line, hover_rect.w - 20)
            line_surf = font_deck_line.render(hover_desc_line, True, hover_desc_color)
            screen.blit(line_surf, (hover_rect.x + 10, yy))

        # 칸 정보: hover는 임시 표시, hover가 없으면 마지막 도착 칸 정보를 유지 표시
        active_cell_info_idx = hovered_cell_info_idx if hovered_cell_info_idx is not None else selected_cell_info_idx
        active_cell_info = cell_info_data.get(
            active_cell_info_idx,
            {"title": f"칸 {active_cell_info_idx}", "description": []},
        )
        info_title = _display_cell_title(active_cell_info.get("title", f"칸 {active_cell_info_idx}"), active_cell_info_idx)
        if hovered_cell_info_idx is not None:
            info_description = hovered_cell_info_description
        else:
            info_description = selected_cell_info_description
        hover_enemy_desc: str | None = None
        if hovered_cell_info_idx is not None and 1 <= hovered_cell_info_idx <= len(board_path):
            hover_board_idx = hovered_cell_info_idx - 1
            hover_enemy_ids = [i for i, p in enumerate(blue_tokens) if p == hover_board_idx]
            if hover_enemy_ids:
                enemy_names: list[str] = []
                for enemy_i in hover_enemy_ids:
                    enemy_names.append(
                        blue_token_names[enemy_i] if 0 <= enemy_i < len(blue_token_names) else "술이"
                    )
                lead_enemy_i = hover_enemy_ids[0]
                enemy_state = (
                    blue_token_hover_states[lead_enemy_i]
                    if 0 <= lead_enemy_i < len(blue_token_hover_states)
                    else "놀고 있다"
                )
                if len(enemy_names) == 1:
                    enemy_subject = f"{enemy_names[0]}{_subject_particle(enemy_names[0])}"
                else:
                    last_name = enemy_names[-1]
                    enemy_subject = f"{', '.join(enemy_names[:-1])}, {last_name}{_subject_particle(last_name)}"
                hover_enemy_desc = f"{enemy_subject} {enemy_state}."
        info_fill = (242, 246, 250)
        info_edge = (104, 142, 178)
        draw_rounded_panel(screen, cell_info_rect, info_fill, info_edge, radius=12)
        panel_pad = 12
        panel_gap = 10
        panel_side = max(
            72,
            min(
                140,
                cell_info_rect.h - (panel_pad * 2),
                int(cell_info_rect.w * 0.30),
            ),
        )
        panel_rect = pg.Rect(
            cell_info_rect.right - panel_pad - panel_side,
            cell_info_rect.y + max(0, (cell_info_rect.h - panel_side) // 2),
            panel_side,
            panel_side,
        )
        panel_image = get_cell_panel_image(active_cell_info_idx, panel_rect.w, panel_rect.h)
        text_left_x = cell_info_rect.x + 12
        text_right_x = cell_info_rect.right - 12
        if panel_image is not None:
            blit_rounded_image(screen, panel_image, panel_rect, radius=10)
            pg.draw.rect(screen, (96, 132, 108), panel_rect, width=1, border_radius=10)
            text_right_x = panel_rect.x - panel_gap
        title_text = info_title
        title_surf = font_deck_button.render(title_text, True, (28, 48, 36))
        title_rect = title_surf.get_rect(x=text_left_x, y=cell_info_rect.y + 10)
        screen.blit(title_surf, title_rect)
        desc_text = _system_message_text(info_description if info_description else "설명이 없습니다.")
        desc_wrap_w = max(80, text_right_x - text_left_x)
        desc_lines = _wrap_lines(desc_text, font_deck_line, desc_wrap_w)
        desc_y = title_rect.bottom + 6
        desc_line_h = font_deck_line.get_linesize() + 1
        desc_bottom_limit = cell_info_rect.bottom - 10
        available_h = max(0, desc_bottom_limit - desc_y)

        extra_green_lines: list[str] = []
        if active_cell_info_idx == SAVED_DRINK_PAYOUT_CELL_1B:
            payout_line = _system_message_text(f"{max(0, int(saved_drink_counter))}잔을 받게 되었습니다!")
            extra_green_lines.extend(_wrap_lines(payout_line, font_deck_line, desc_wrap_w))
        if hover_enemy_desc is not None:
            extra_green_lines.extend(_wrap_lines(_system_message_text(hover_enemy_desc), font_deck_line, desc_wrap_w))

        enemy_block_gap_top = 4
        enemy_block_gap_bottom = 6
        enemy_separator_h = 1
        reserved_h = 0
        draw_extra_green_count = 0
        if extra_green_lines:
            draw_extra_green_count = max(1, min(len(extra_green_lines), 2))
            reserved_h = (
                enemy_block_gap_top
                + enemy_separator_h
                + enemy_block_gap_bottom
                + (draw_extra_green_count * desc_line_h)
            )

        if reserved_h > 0:
            max_desc_lines = max(0, (available_h - reserved_h) // desc_line_h)
        else:
            max_desc_lines = max(1, available_h // desc_line_h)

        for line in desc_lines[:max_desc_lines]:
            desc_surf = font_deck_line.render(line, True, (42, 58, 72))
            screen.blit(desc_surf, (text_left_x, desc_y))
            desc_y += desc_line_h

        if extra_green_lines and draw_extra_green_count > 0:
            sep_y = desc_y + enemy_block_gap_top
            if sep_y + enemy_separator_h <= desc_bottom_limit:
                pg.draw.line(
                    screen,
                    (132, 168, 140),
                    (text_left_x, sep_y),
                    (text_right_x, sep_y),
                    width=enemy_separator_h,
                )
                enemy_y = sep_y + enemy_separator_h + enemy_block_gap_bottom
                for line in extra_green_lines[:draw_extra_green_count]:
                    if enemy_y + desc_line_h > desc_bottom_limit:
                        break
                    enemy_surf = font_deck_line.render(line, True, (36, 122, 60))
                    screen.blit(enemy_surf, (text_left_x, enemy_y))
                    enemy_y += desc_line_h

        if deck_panel_open:
            dim = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            dim.fill((10, 10, 14, 165))
            screen.blit(dim, (0, 0))
            draw_rounded_panel(screen, deck_panel_rect, (29, 25, 21), (168, 132, 84), radius=16)

            title = font_deck_title.render("덱 확인", True, (244, 236, 221))
            screen.blit(title, (deck_panel_rect.x + 22, deck_panel_rect.y + 18))

            content_rect = pg.Rect(
                deck_panel_rect.x + 20,
                deck_panel_rect.y + 64,
                deck_panel_rect.w - 40,
                deck_panel_rect.h - 84,
            )
            pg.draw.rect(screen, (22, 19, 16), content_rect, border_radius=10)
            pg.draw.rect(screen, (118, 93, 64), content_rect, width=1, border_radius=10)

            lines = deck_preview_lines or ["덱 정보가 없습니다."]
            yy = content_rect.y + 10
            line_h = font_deck_line.get_linesize() + 2
            truncated = False
            for entry in lines:
                for wrapped in _wrap_lines(_system_message_text(entry), font_deck_line, content_rect.w - 18):
                    if yy + line_h > content_rect.bottom - 8:
                        truncated = True
                        break
                    txt = font_deck_line.render(wrapped, True, (216, 201, 176))
                    screen.blit(txt, (content_rect.x + 9, yy))
                    yy += line_h
                if truncated:
                    break
            if truncated:
                more = font_deck_line.render("...", True, (188, 168, 139))
                screen.blit(more, (content_rect.x + 9, content_rect.bottom - line_h))

        if dice_item_popup_active:
            dim = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            dim.fill((12, 18, 24, 132))
            screen.blit(dim, (0, 0))

            draw_rounded_panel(screen, dice_item_popup_rect, (243, 248, 255), (86, 132, 184), radius=16)
            icon_panel_rect = pg.Rect(
                dice_item_popup_rect.x + 22,
                dice_item_popup_rect.y + 26,
                132,
                132,
            )
            draw_rounded_panel(screen, icon_panel_rect, (232, 239, 247), (136, 164, 192), radius=16)
            item_mode = "premium" if dice_item_popup_mode == "premium" else "on"
            item_icon = get_dice_control_icon(item_mode, int(icon_panel_rect.w * 0.76))
            item_icon_rect = item_icon.get_rect(center=icon_panel_rect.center)
            screen.blit(item_icon, item_icon_rect.topleft)

            text_left = icon_panel_rect.right + 20
            text_width = max(120, dice_item_popup_rect.right - 22 - text_left)
            if dice_item_popup_mode == "premium":
                item_title_text = "주사위컨트롤 프리미엄 발견!"
                item_desc_text = "프리미엄 아이템을 찾았습니다."
            else:
                item_title_text = "주사위컨트롤 발견!"
                item_desc_text = "주사위컨트롤 아이템을 찾았습니다."
            item_title = font_button_bold.render(_system_message_text(item_title_text), True, (28, 62, 96))
            item_title_rect = item_title.get_rect(x=text_left, y=dice_item_popup_rect.y + 36)
            screen.blit(item_title, item_title_rect)

            desc_y = item_title_rect.bottom + 14
            for line in _wrap_lines(_system_message_text(item_desc_text), font_popup_desc, text_width):
                item_desc = font_popup_desc.render(line, True, (46, 64, 84))
                screen.blit(item_desc, (text_left, desc_y))
                desc_y += font_popup_desc.get_linesize() + 2

            draw_button(
                screen,
                dice_item_confirm_rect,
                "확인",
                font_deck_button,
                dice_item_confirm_hovered,
                False,
                disabled=False,
            )

        if landed_info_popup_active:
            popup_elapsed = max(0, now_ms_draw - landed_info_popup_start_ms)
            popup_anim_t = min(1.0, popup_elapsed / float(max(1, landed_info_popup_fade_duration_ms)))
            popup_anim_eased = ease_out_cubic(popup_anim_t)
            popup_alpha = max(0, min(255, int(255 * popup_anim_eased)))
            dim_alpha = max(0, min(132, int(132 * popup_anim_eased)))
            dim = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            dim.fill((12, 18, 24, dim_alpha))
            screen.blit(dim, (0, 0))

            popup_rect = landed_info_popup_rect

            popup_layer = pg.Surface((popup_rect.w, popup_rect.h), pg.SRCALPHA)
            local_rect = popup_layer.get_rect()
            draw_rounded_panel(popup_layer, local_rect, (243, 248, 255), (86, 132, 184), radius=16)
            cell_idx = max(1, int(landed_info_popup_cell_idx))
            info = cell_info_data.get(cell_idx, {"title": f"칸 {cell_idx}", "description": []})
            title_text = (
                landed_info_popup_title_override
                if landed_info_popup_title_override
                else _display_cell_title(info.get("title", f"칸 {cell_idx}"), cell_idx)
            )
            desc_text = _system_message_text(landed_info_popup_description or "설명이 없습니다.")
            content_top = 22
            content_left = 22
            content_right = local_rect.right - 22
            confirm_local_rect = landed_info_confirm_rect.move(-popup_rect.x, -popup_rect.y)
            content_bottom = confirm_local_rect.y - 14
            image_size = max(92, min(136, content_bottom - content_top))
            image_rect = pg.Rect(content_left, content_top, image_size, image_size)
            image_radius = 16
            panel_image = get_cell_panel_image(cell_idx, image_rect.w, image_rect.h)
            if panel_image is not None:
                blit_rounded_image(popup_layer, panel_image, image_rect, radius=image_radius)
            else:
                draw_rounded_panel(popup_layer, image_rect, (232, 239, 247), (136, 164, 192), radius=image_radius)
                fallback_surf = font_deck_line.render(f"칸 {cell_idx}", True, (66, 88, 112))
                popup_layer.blit(fallback_surf, fallback_surf.get_rect(center=image_rect.center))
            pg.draw.rect(popup_layer, (118, 152, 188), image_rect, width=2, border_radius=image_radius)

            text_left = image_rect.right + 18
            text_width = max(120, content_right - text_left)
            title_surf = font_button_bold.render(title_text, True, (28, 62, 96))
            title_rect = title_surf.get_rect(x=text_left, y=content_top + 4)
            popup_layer.blit(title_surf, title_rect)

            desc_y = title_rect.bottom + 14
            desc_bottom = content_bottom - 4
            desc_lines = _wrap_lines(desc_text, font_popup_desc, text_width)
            desc_line_h = font_popup_desc.get_linesize() + 2
            max_desc_lines = max(1, (desc_bottom - desc_y) // max(1, desc_line_h))
            drawn_lines = desc_lines[:max_desc_lines] if desc_lines else [_system_message_text("설명이 없습니다.")]
            if len(desc_lines) > max_desc_lines and drawn_lines:
                drawn_lines[-1] = _ellipsize_single_line(drawn_lines[-1], font_popup_desc, text_width)
            for line in drawn_lines:
                ds = font_popup_desc.render(line or _system_message_text("설명이 없습니다."), True, (46, 64, 84))
                popup_layer.blit(ds, (text_left, desc_y))
                desc_y += desc_line_h

            draw_button(
                popup_layer,
                confirm_local_rect,
                "확인",
                font_deck_button,
                landed_info_confirm_hovered,
                False,
                disabled=False,
            )

            if popup_alpha < 255:
                popup_layer.set_alpha(popup_alpha)
            screen.blit(popup_layer, popup_rect.topleft)

        if cah_popup_active:
            dim = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            dim.fill((16, 12, 10, 156))
            screen.blit(dim, (0, 0))

            draw_rounded_panel(screen, cah_popup_rect, (249, 244, 236), (150, 106, 78), radius=20)
            popup_title_text = "불안한 선택" if cah_popup_stage == "choice" else "불안한 선택 변명 타임"
            popup_title = font_button_bold.render(_system_message_text(popup_title_text), True, (94, 48, 34))
            popup_title_rect = popup_title.get_rect(center=(cah_popup_rect.centerx, cah_popup_rect.y + 38))
            screen.blit(popup_title, popup_title_rect)

            question_rect = pg.Rect(
                cah_popup_rect.x + 22,
                cah_popup_rect.y + 66,
                cah_popup_rect.w - 44,
                72,
            )
            draw_rounded_panel(screen, question_rect, (255, 250, 245), (208, 188, 166), radius=14)
            question_text = _system_message_text(cah_popup_question or "문제가 없다.")
            question_lines = _wrap_lines(question_text, font_popup_desc, question_rect.w - 22)
            question_line_h = font_popup_desc.get_linesize() + 2
            max_question_lines = max(1, (question_rect.h - 18) // max(1, question_line_h))
            draw_question_lines = question_lines[:max_question_lines] if question_lines else ["문제가 없다."]
            if len(question_lines) > max_question_lines and draw_question_lines:
                draw_question_lines[-1] = _ellipsize_single_line(
                    draw_question_lines[-1],
                    font_popup_desc,
                    question_rect.w - 22,
                )
            question_y = question_rect.y + 10
            for line in draw_question_lines:
                q_surf = font_popup_desc.render(line, True, (74, 54, 44))
                screen.blit(q_surf, (question_rect.x + 11, question_y))
                question_y += question_line_h

            if cah_popup_stage == "choice":
                for idx, choice_rect in enumerate(cah_choice_rects[: len(cah_popup_choices)]):
                    hovered_card = idx == cah_choice_hovered_idx
                    fill_color = (255, 252, 247) if hovered_card else (244, 235, 225)
                    edge_color = (176, 108, 76) if hovered_card else (184, 152, 126)
                    draw_rounded_panel(screen, choice_rect, fill_color, edge_color, radius=16)

                    choice_text = cah_popup_choices[idx]
                    choice_lines = _wrap_lines(choice_text, font_law_body, choice_rect.w - 24)
                    choice_line_h = font_law_body.get_linesize() + 2
                    max_choice_lines = max(1, (choice_rect.h - 28) // max(1, choice_line_h))
                    draw_choice_lines = choice_lines[:max_choice_lines] if choice_lines else ["..."]
                    if len(choice_lines) > max_choice_lines and draw_choice_lines:
                        draw_choice_lines[-1] = _ellipsize_single_line(
                            draw_choice_lines[-1],
                            font_law_body,
                            choice_rect.w - 24,
                        )
                    total_choice_h = len(draw_choice_lines) * choice_line_h
                    choice_y = choice_rect.y + max(12, (choice_rect.h - total_choice_h) // 2)
                    for line in draw_choice_lines:
                        choice_surf = font_law_body.render(line, True, (66, 46, 38))
                        choice_rect_line = choice_surf.get_rect(centerx=choice_rect.centerx, y=choice_y)
                        screen.blit(choice_surf, choice_rect_line)
                        choice_y += choice_line_h
            elif cah_popup_stage == "explain":
                selected_rect = pg.Rect(
                    cah_popup_rect.x + 22,
                    question_rect.bottom + 22,
                    cah_popup_rect.w - 44,
                    110,
                )
                draw_rounded_panel(screen, selected_rect, (255, 247, 239), (184, 118, 88), radius=16)
                selected_lines = _wrap_lines(cah_popup_selected_choice or "...", font_law_body, selected_rect.w - 24)
                selected_line_h = font_law_body.get_linesize() + 2
                max_selected_lines = max(1, (selected_rect.h - 24) // max(1, selected_line_h))
                draw_selected_lines = selected_lines[:max_selected_lines] if selected_lines else ["..."]
                if len(selected_lines) > max_selected_lines and draw_selected_lines:
                    draw_selected_lines[-1] = _ellipsize_single_line(
                        draw_selected_lines[-1],
                        font_law_body,
                        selected_rect.w - 24,
                    )
                selected_total_h = len(draw_selected_lines) * selected_line_h
                selected_y = selected_rect.y + max(10, (selected_rect.h - selected_total_h) // 2)
                for line in draw_selected_lines:
                    selected_surf = font_law_body.render(line, True, (84, 46, 34))
                    screen.blit(
                        selected_surf,
                        selected_surf.get_rect(centerx=selected_rect.centerx, y=selected_y),
                    )
                    selected_y += selected_line_h

                explain_rect = pg.Rect(
                    cah_popup_rect.x + 26,
                    selected_rect.bottom + 22,
                    cah_popup_rect.w - 52,
                    max(74, cah_confirm_rect.y - selected_rect.bottom - 40),
                )
                explain_text = _system_message_text(cah_popup_message)
                explain_lines = _wrap_lines(explain_text, font_popup_desc, explain_rect.w - 20)
                explain_line_h = font_popup_desc.get_linesize() + 2
                explain_y = explain_rect.y
                max_explain_lines = max(1, explain_rect.h // max(1, explain_line_h))
                for line in explain_lines[:max_explain_lines]:
                    explain_surf = font_popup_desc.render(line, True, (84, 60, 48))
                    screen.blit(explain_surf, (explain_rect.x + 10, explain_y))
                    explain_y += explain_line_h

                draw_button(
                    screen,
                    cah_confirm_rect,
                    "확인",
                    font_deck_button,
                    cah_confirm_hovered,
                    False,
                    disabled=False,
                )

        if meet_popup_active:
            pulse_elapsed = max(0, pg.time.get_ticks() - meet_popup_start_ms)
            pulse_p = (pulse_elapsed % 820) / 820.0
            ring_r = int(max(24.0, board_rect.w * 0.05) + (max(54.0, board_rect.w * 0.10) * pulse_p))
            ring_alpha = max(26, int(210 * (1.0 - pulse_p)))
            pulse_fx = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            if meet_popup_has_angry:
                ring_color = (232, 104, 104, ring_alpha)
                fill_alpha = max(12, int(74 * (1.0 - pulse_p)))
                fill_color = (255, 150, 150, fill_alpha)
                popup_dim_color = (32, 12, 12, 132)
                popup_fill = (255, 236, 236)
                popup_edge = (182, 76, 76)
                popup_title_color = (142, 32, 32)
                popup_hint_color = (116, 54, 54)
            else:
                ring_color = (72, 218, 112, ring_alpha)
                fill_alpha = max(10, int(62 * (1.0 - pulse_p)))
                fill_color = (112, 248, 146, fill_alpha)
                popup_dim_color = (12, 20, 14, 118)
                popup_fill = (238, 247, 238)
                popup_edge = (72, 156, 90)
                popup_title_color = (28, 88, 44)
                popup_hint_color = (54, 94, 62)
            centers: list[tuple[float, float]] = []
            for token_i in sorted(meet_popup_enemy_ids):
                c = blue_draw_centers.get(token_i)
                if c is not None:
                    centers.append(c)
            for cx, cy in centers:
                pg.draw.circle(pulse_fx, ring_color, (int(round(cx)), int(round(cy))), ring_r, width=4)
                pg.draw.circle(pulse_fx, fill_color, (int(round(cx)), int(round(cy))), max(8, int(ring_r * 0.38)))
            screen.blit(pulse_fx, (0, 0))

            dim = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            dim.fill(popup_dim_color)
            screen.blit(dim, (0, 0))
            draw_rounded_panel(screen, meet_popup_rect, popup_fill, popup_edge, radius=16)
            title = font_button_bold.render(f"{max(0, int(meet_popup_enemy_count))}잔!", True, popup_title_color)
            title_rect = title.get_rect(center=(meet_popup_rect.centerx, meet_popup_rect.y + 58))
            screen.blit(title, title_rect)
            hint = font_deck_line.render(_system_message_text(meet_popup_message or "건배!"), True, popup_hint_color)
            hint_rect = hint.get_rect(center=(meet_popup_rect.centerx, meet_popup_rect.y + 95))
            screen.blit(hint, hint_rect)
            draw_button(
                screen,
                meet_confirm_rect,
                "확인",
                font_deck_button,
                popup_confirm_hovered,
                False,
                disabled=False,
            )

        if turn_effect_notice_active:
            target_rect = turn_effect_rects.get(turn_effect_notice_effect)
            if target_rect is not None:
                dim = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
                dim.fill((0, 0, 0, 176))
                hole_rect = target_rect.inflate(28, 28)
                pg.draw.rect(dim, (0, 0, 0, 0), hole_rect, border_radius=14)
                screen.blit(dim, (0, 0))

                focus_rect = hole_rect.inflate(10, 10)
                pg.draw.rect(screen, (255, 244, 188), focus_rect, width=3, border_radius=16)
                focus_icon = get_turn_effect_icon(
                    turn_effect_notice_effect,
                    turn_effect_states.get(turn_effect_notice_effect, False),
                    target_rect.w,
                )
                focus_icon_rect = focus_icon.get_rect(center=target_rect.center)
                screen.blit(focus_icon, focus_icon_rect.topleft)

            draw_rounded_panel(screen, turn_effect_notice_rect, (242, 250, 240), (88, 162, 104), radius=16)
            notice_title = turn_effect_display_names.get(turn_effect_notice_effect, "턴 효과")
            notice_message = _system_message_text(turn_effect_notice_message or "턴 효과가 적용되었습니다.")
            notice_title_surf = font_button_bold.render(notice_title, True, (24, 76, 42))
            notice_title_rect = notice_title_surf.get_rect(center=(turn_effect_notice_rect.centerx, turn_effect_notice_rect.y + 44))
            screen.blit(notice_title_surf, notice_title_rect)

            notice_line = _ellipsize_single_line(notice_message, font_deck_line, turn_effect_notice_rect.w - 32)
            yy = notice_title_rect.bottom + 14
            ls = font_deck_line.render(notice_line or _system_message_text("턴 효과가 적용되었습니다."), True, (42, 68, 52))
            screen.blit(ls, ls.get_rect(centerx=turn_effect_notice_rect.centerx, y=yy))

            draw_button(
                screen,
                turn_effect_notice_confirm_rect,
                "확인",
                font_deck_button,
                turn_effect_notice_confirm_hovered,
                False,
                disabled=False,
            )

        if law_delete_confirm_active:
            dim = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            dim.fill((8, 14, 20, 126))
            screen.blit(dim, (0, 0))
            draw_rounded_panel(screen, law_delete_popup_rect, (243, 248, 255), (98, 134, 176), radius=16)
            ask = font_button_bold.render(_system_message_text("지우시겠습니까?"), True, (32, 66, 98))
            ask_rect = ask.get_rect(center=(law_delete_popup_rect.centerx, law_delete_popup_rect.y + 52))
            screen.blit(ask, ask_rect)
            cost = font_law_body.render(_system_message_text("비용은 세 잔입니다."), True, (52, 86, 118))
            cost_rect = cost.get_rect(center=(law_delete_popup_rect.centerx, ask_rect.bottom + 26))
            screen.blit(cost, cost_rect)
            draw_button(
                screen,
                law_delete_confirm_rect,
                "지우기",
                font_deck_button,
                law_delete_confirm_hovered,
                False,
                disabled=False,
            )
            draw_button(
                screen,
                law_delete_cancel_rect,
                "취소",
                font_deck_button,
                law_delete_cancel_hovered,
                False,
                disabled=False,
            )

        if turn_effect_toggle_confirm_active:
            effect_name = turn_effect_toggle_confirm_effect
            effect_label = turn_effect_display_names.get(effect_name, effect_name or "턴 효과")
            target_on = bool(turn_effect_toggle_confirm_target_state)
            action_text = "켜겠습니까?" if target_on else "끄겠습니까?"
            toggle_cost = max(2, int(turn_effect_manual_toggle_costs.get(effect_name, 2)))

            dim = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            dim.fill((8, 14, 20, 126))
            screen.blit(dim, (0, 0))
            draw_rounded_panel(screen, turn_effect_toggle_popup_rect, (243, 248, 255), (98, 134, 176), radius=16)
            title = font_button_bold.render(effect_label, True, (32, 66, 98))
            title_rect = title.get_rect(center=(turn_effect_toggle_popup_rect.centerx, turn_effect_toggle_popup_rect.y + 44))
            screen.blit(title, title_rect)

            ask_line = _ellipsize_single_line(_system_message_text(action_text), font_law_body, turn_effect_toggle_popup_rect.w - 32)
            ask = font_law_body.render(ask_line or _system_message_text(action_text), True, (46, 80, 112))
            ask_rect = ask.get_rect(center=(turn_effect_toggle_popup_rect.centerx, title_rect.bottom + 12))
            screen.blit(ask, ask_rect)

            cost_text = _system_message_text(f"{toggle_cost}잔을 마셔야 합니다.")
            cost = font_law_body.render(cost_text, True, (52, 86, 118))
            cost_rect = cost.get_rect(center=(turn_effect_toggle_popup_rect.centerx, ask_rect.bottom + 24))
            screen.blit(cost, cost_rect)

            draw_button(
                screen,
                turn_effect_toggle_confirm_rect,
                "확인",
                font_deck_button,
                turn_effect_toggle_confirm_hovered,
                False,
                disabled=False,
            )
            draw_button(
                screen,
                turn_effect_toggle_cancel_rect,
                "취소",
                font_deck_button,
                turn_effect_toggle_cancel_hovered,
                False,
                disabled=False,
            )

        if board_game_over:
            over = pg.Surface((screen_w, screen_h), pg.SRCALPHA)
            over.fill((6, 8, 12, 150))
            screen.blit(over, (0, 0))
            title = font_button_bold.render("패배", True, (255, 172, 160))
            hint = font_button.render(_system_message_text("창을 닫아 종료"), True, (244, 236, 221))
            title_rect = title.get_rect(center=(screen_w // 2, screen_h // 2 - 28))
            hint_rect = hint.get_rect(center=(screen_w // 2, screen_h // 2 + 22))
            screen.blit(title, title_rect)
            screen.blit(hint, hint_rect)

        _present_frame()
        clock.tick(60)

    _stop_all_loop_sounds()
    _set_law_text_input_enabled(False)
    pg.quit()
    return last_total


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dice Duals board game")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="애니메이션 시간을 거의 0초 수준으로 줄입니다.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(fast=bool(args.fast))
