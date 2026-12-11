from __future__ import annotations

import json
import math
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import pygame

from cards import CardState, EnhancementEngine, Tier, TIERS_NAME, describe_card
from combat import (
    CombatConfig,
    CombatRuntime,
    _build_deck_from_templates,
    _damage_breakdown,
    _deal_damage,
    _draw_n,
)
from upgrade_main import EnhanceGacha
from combat_rules import (
    DEFAULT_UNIT_ARCHETYPES,
    DEFAULT_PLAYER_PROFILE,
    PendingAttack,
    _roll_center_weighted_count,
    BattleRulesMixin,
    EnhancementRulesMixin,
)
from unit import Enemy, Player


BG = (18, 22, 31)
PANEL = (28, 34, 46)
BORDER = (70, 88, 115)
TEXT = (234, 238, 246)
MUTED = (164, 177, 204)
PLAYER_COLOR = (90, 170, 255)
ENEMY_COLOR = (255, 110, 110)
ENEMY_HL = (255, 220, 100)
CARD_ATTACK = (145, 76, 76)
CARD_DEFENSE = (72, 103, 150)
GREEN = (100, 220, 140)
RED = (235, 95, 95)
TEMP_BUFF = (132, 204, 255)
TIER_COLOR_BY_INDEX: Dict[int, Tuple[int, int, int]] = {
    0: (245, 245, 245),   # t0: white
    1: (255, 242, 170),   # t1: light yellow
    2: (184, 238, 170),   # t2: light green
    3: (112, 170, 255),   # t3: blue
    4: (186, 130, 255),   # t4: purple
    5: (255, 104, 104),   # t5: red
    6: (255, 104, 104),   # t6: red
}
ENEMY_REMOVE_EFFECT_MS = 650.0
ENH_CHOICE_INTRO_MS = 320.0
ENH_CHOICE_SELECT_MS = 280.0
DRAG_PROMOTE_UPWARD_PX = 120
DRAG_PREVIEW_MAX_LIFT_PX = 96
DRAG_CANCEL_CLICK_UPWARD_PX = 16
DRAG_ENEMY_OVERLAY_ALPHA = 140
ATTACK_ANIM_MELEE_MS = 260
ATTACK_ANIM_PROJECTILE_MS = 320


def _tier_color(tier_idx: int) -> Tuple[int, int, int]:
    return TIER_COLOR_BY_INDEX.get(int(tier_idx), TEXT)


def _card_tier_index(card: CardState) -> int:
    max_idx = 0
    for tier_name, cnt in (card.enhancement_counts or {}).items():
        if cnt and tier_name in Tier.__members__:
            max_idx = max(max_idx, int(Tier[tier_name].value))
    for rec in (card.enhancement_log or []):
        if not isinstance(rec, dict):
            continue
        tier_name = rec.get("tier") or rec.get("tier_used")
        if isinstance(tier_name, str) and tier_name in Tier.__members__:
            max_idx = max(max_idx, int(Tier[tier_name].value))
    return max_idx


class CombatUI(BattleRulesMixin, EnhancementRulesMixin):
    def __init__(
        self,
        width: int = 1280,
        height: int = 800,
        seed: Optional[int] = None,
        encounter_enemy_count: Optional[int] = None,
        encounter_enemy_types: Optional[List[str]] = None,
        forced_start_enhance_rolls: Optional[int] = None,
        forced_initial_draw: Optional[float] = None,
        forced_min_enhance_tier: Optional[int] = None,
        forced_min_enhance_tier_rolls: Optional[int] = None,
        player_profile: Optional[Dict[str, Any]] = None,
        unit_archetypes: Optional[Dict[str, Dict[str, Any]]] = None,
        initial_template_state: Optional[List[Dict[str, Any]]] = None,
        initial_enhance_gacha_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        pygame.init()
        pygame.display.set_caption("Dice Duals - Combat UI")
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()

        self.font = self._load_font(20, preferred="katuri")
        self.small = self._load_font(16, preferred="katuri")
        self.tiny = self._load_font(14, preferred="katuri")
        self.enh_choice_big = self._load_font(18, preferred="katuri")
        self.enh_choice_mid = self._load_font(17, preferred="katuri")
        self.enh_heading_font = self._load_font(20, preferred="keriskedu_bold")
        self.enh_heading_small = self._load_font(16, preferred="keriskedu_bold")
        self.attack_card_image = self._load_image(os.path.join("images", "card_images", "card_attack.png"))
        self.defense_card_image = self._load_image(os.path.join("images", "card_images", "card_defense.png"))
        raw_archetypes = unit_archetypes or DEFAULT_UNIT_ARCHETYPES
        self.unit_archetypes: Dict[str, Dict[str, Any]] = {}
        for k, spec in raw_archetypes.items():
            key = str(k).strip().lower()
            if not key:
                continue
            self.unit_archetypes[key] = {
                "name": str(spec.get("name", key)),
                "max_hp": float(spec.get("max_hp", 100.0)),
                "attack": float(spec.get("attack", 10.0)),
                "armor": float(spec.get("armor", 0.0)),
                # base: 그림, 사거리, 근접 여부를 빌려 올 기본 유닛 (보스용)
                "base": str(spec.get("base", key)).strip().lower() or key,
                "boss": str(spec.get("boss", "") or ""),
            }
        if not self.unit_archetypes:
            self.unit_archetypes = {k: dict(v) for k, v in DEFAULT_UNIT_ARCHETYPES.items()}
        self.enemy_unit_keys: Tuple[str, ...] = tuple(self.unit_archetypes.keys())

        raw_player_profile: Dict[str, Any] = dict(DEFAULT_PLAYER_PROFILE)
        if player_profile:
            raw_player_profile.update(player_profile)
        self.player_profile: Dict[str, Any] = {
            "unit_id": str(raw_player_profile.get("unit_id", "Player")),
            "unit_key": str(raw_player_profile.get("unit_key", "Player") or "Player"),
            "name": str(raw_player_profile.get("name", "플레이어")),
            "max_hp": float(raw_player_profile.get("max_hp", 500.0)),
            "current_hp": float(raw_player_profile.get("current_hp", raw_player_profile.get("max_hp", 500.0))),
            "attack": float(raw_player_profile.get("attack", 50.0)),
            "armor": float(raw_player_profile.get("armor", 20.0)),
            "shield_power": float(raw_player_profile.get("shield_power", 50.0)),
        }
        self.player_unit_key = str(self.player_profile.get("unit_key", "Player") or "Player")
        unit_image_keys = sorted({self.player_unit_key, *self.enemy_unit_keys})
        self.unit_image_raw: Dict[str, Optional[pygame.Surface]] = {
            key: self._load_image(os.path.join("images", "units", f"{key}.png"))
            for key in unit_image_keys
        }
        self.effect_image_raw: Dict[str, Optional[pygame.Surface]] = {
            "freeze_back": self._load_image(os.path.join("images", "effects", "freeze_back.png")),
            "freeze_front": self._load_image(os.path.join("images", "effects", "freeze_front.png")),
        }
        self.card_surface_cache: Dict[str, pygame.Surface] = {}
        self.card_scaled_cache: Dict[Tuple[str, int, int], pygame.Surface] = {}
        self.unit_scaled_cache: Dict[Tuple[str, int, int], pygame.Surface] = {}
        self.effect_scaled_cache: Dict[Tuple[str, int, int], pygame.Surface] = {}
        self.tier_icon_cache: Dict[int, Optional[pygame.Surface]] = {}

        self.cfg = CombatConfig(seed=seed)
        self.encounter_enemy_count = (
            max(1, int(encounter_enemy_count))
            if encounter_enemy_count is not None
            else None
        )
        self.encounter_enemy_types = [
            ek
            for ek in (str(k).strip().lower() for k in (encounter_enemy_types or []))
            if ek in self.unit_archetypes
        ] or None
        self.forced_start_enhance_rolls = (
            max(0, int(forced_start_enhance_rolls))
            if forced_start_enhance_rolls is not None
            else None
        )
        self.forced_initial_draw = (
            max(0.0, float(forced_initial_draw))
            if forced_initial_draw is not None
            else None
        )
        if self.forced_initial_draw is not None:
            self.cfg.initial_draw = self.forced_initial_draw
        self.forced_min_enhance_tier = (
            max(0, min(int(forced_min_enhance_tier), len(Tier) - 1))
            if forced_min_enhance_tier is not None
            else None
        )
        self.forced_min_enhance_tier_rolls = (
            max(0, int(forced_min_enhance_tier_rolls))
            if forced_min_enhance_tier_rolls is not None
            else 0
        )
        self.rng = random.Random(seed)
        self.initial_template_state = list(initial_template_state or [])
        self.initial_enhance_gacha_state = dict(initial_enhance_gacha_state or {})

        self.running = True
        self.logs: List[str] = []
        self.mode = "enhance"

        self.player: Player
        self.enemy_rows: List[List[Enemy]]
        self.rt: CombatRuntime

        self.turn = 1
        self.actions_left = 0
        self.phase = "Player"
        self.game_over = False
        self.win = False
        self.selected_card_index: Optional[int] = None
        self.selected_unit_key: Optional[Tuple[str, str]] = None
        self.pending_attack: Optional[PendingAttack] = None
        self.drag_card_index: Optional[int] = None
        self.drag_card_anchor: Tuple[int, int] = (0, 0)
        self.drag_card_mouse_pos: Tuple[int, int] = (0, 0)
        self.drag_card_start_pos: Tuple[int, int] = (0, 0)
        self.drag_card_moved = False
        self.drag_card_had_lift = False
        self.end_button_rect = pygame.Rect(self.width - 190, 18, 160, 48)

        self.enh_engine: Optional[EnhancementEngine] = None
        self.enh_templates: List[CardState] = []
        self.enh_gacha: Optional[EnhanceGacha] = None
        self.enh_total_rolls = 0
        self.enh_roll_index = 1
        self.enh_skip_heal_ratio = 0.0
        self.enh_hp_events: List[Tuple[str, float]] = []
        self.enh_choices: List[Dict[str, Any]] = []
        self.enh_choice_intro_start_ms = float(pygame.time.get_ticks())
        self.enh_choice_hover_anim: List[float] = []
        self.enh_choice_select_anim: Optional[Dict[str, Any]] = None
        self.enh_pending_choice_index: Optional[int] = None
        self.enh_auto = False
        self.enh_show_pity = False
        self.enh_logs: List[str] = []
        self.enh_log_expanded = False
        self.enh_log_scroll = 0
        self.enh_log_lines_per_page = 1
        self.battle_log_expanded = False
        self.battle_log_scroll = 0
        self.battle_log_lines_per_page = 1
        self.card_hover_anim: List[float] = []
        self.card_use_anims: List[Dict[str, Any]] = []
        self.enemy_remove_effects: List[Dict[str, Any]] = []
        self.unit_visual_overrides: Dict[str, Dict[str, Any]] = {}
        self._enh_rng_backup: Optional[object] = None

        self.new_game()

    def _now_ms(self) -> float:
        return float(pygame.time.get_ticks())

    def _load_font(self, size: int, preferred: str = "katuri") -> pygame.font.Font:
        katuri_path = os.path.join("fonts", "Katuri.ttf")
        regular_path = os.path.join("fonts", "KERISKEDU_R.ttf")
        bold_path = os.path.join("fonts", "KERISKEDU_B.ttf")
        if preferred == "keriskedu_bold":
            if os.path.exists(bold_path):
                return pygame.font.Font(bold_path, size)
            if os.path.exists(regular_path):
                return pygame.font.Font(regular_path, size)
            if os.path.exists(katuri_path):
                return pygame.font.Font(katuri_path, size)
            return pygame.font.SysFont("malgungothic", size)
        if os.path.exists(katuri_path):
            return pygame.font.Font(katuri_path, size)
        if os.path.exists(regular_path):
            return pygame.font.Font(regular_path, size)
        if os.path.exists(bold_path):
            return pygame.font.Font(bold_path, size)
        return pygame.font.SysFont("malgungothic", size)

    def _load_image(self, path: str) -> Optional[pygame.Surface]:
        if not os.path.exists(path):
            return None
        try:
            return pygame.image.load(path).convert_alpha()
        except Exception:
            return None

    def _scaled_unit_image(self, unit_key: str, size: Tuple[int, int]) -> Optional[pygame.Surface]:
        raw = self.unit_image_raw.get(unit_key)
        if raw is None:
            return None
        w = max(1, int(size[0]))
        h = max(1, int(size[1]))
        cache_key = (unit_key, w, h)
        cached = self.unit_scaled_cache.get(cache_key)
        if cached is not None:
            return cached
        scaled = pygame.transform.smoothscale(raw, (w, h))
        self.unit_scaled_cache[cache_key] = scaled
        return scaled

    def _scaled_effect_image(self, effect_key: str, size: Tuple[int, int]) -> Optional[pygame.Surface]:
        raw = self.effect_image_raw.get(effect_key)
        if raw is None:
            return None
        w = max(1, int(size[0]))
        h = max(1, int(size[1]))
        cache_key = (effect_key, w, h)
        cached = self.effect_scaled_cache.get(cache_key)
        if cached is not None:
            return cached
        scaled = pygame.transform.smoothscale(raw, (w, h)).convert_alpha()
        # 현재 freeze 에셋은 흰 배경이 포함되어 있어 컬러키로 제거한다.
        scaled.set_colorkey((255, 255, 255))
        self.effect_scaled_cache[cache_key] = scaled
        return scaled

    def _draw_freeze_effect_back(self, rect: pygame.Rect) -> None:
        back_w = max(20, int(rect.w * 2.10))
        back_h = max(20, int(rect.h * 1.45))
        back = self._scaled_effect_image("freeze_back", (back_w, back_h))
        if back is None:
            return
        back_draw = back.copy()
        back_draw.set_alpha(210)
        back_rect = back_draw.get_rect(
            midbottom=(rect.centerx, rect.bottom + int(rect.h * 0.18))
        )
        self.screen.blit(back_draw, back_rect.topleft)

    def _draw_freeze_effect_front(self, rect: pygame.Rect) -> None:
        front_w = max(20, int(rect.w * 1.60))
        front_h = max(20, int(rect.h * 1.55))
        front = self._scaled_effect_image("freeze_front", (front_w, front_h))
        if front is None:
            pygame.draw.circle(
                self.screen,
                (98, 188, 255),
                rect.center,
                max(12, int(max(rect.w, rect.h) * 0.52)),
                width=2,
            )
            return
        front_draw = front.copy()
        front_draw.set_alpha(230)
        front_rect = front_draw.get_rect(
            midbottom=(rect.centerx, rect.bottom + int(rect.h * 0.14))
        )
        self.screen.blit(front_draw, front_rect.topleft)


    def _unit_center_for_animation(self, unit: Any) -> Optional[Tuple[float, float]]:
        if unit is self.player:
            (cx, cy), _ = self._player_shape()
            return float(cx), float(cy)
        if isinstance(unit, Enemy):
            rect = self._enemy_rect_for(unit)
            if rect is None:
                return None
            return float(rect.centerx), float(rect.centery)
        return None

    @staticmethod
    def _projectile_color_for_attacker(attacker: Any) -> Tuple[int, int, int]:
        if isinstance(attacker, Enemy):
            kind = attacker.unit_id.split("_", 1)[0].lower()
            if kind == "archer":
                return (255, 206, 124)
            if kind == "mage":
                return (154, 210, 255)
        return (255, 236, 186)

    def _pump_animation_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

    def _play_attack_animation(
        self,
        attacker: Any,
        target: Any,
        melee: bool,
        shield_only_block: bool,
    ) -> None:
        if not self.running:
            return
        attacker_center = self._unit_center_for_animation(attacker)
        target_center = self._unit_center_for_animation(target)
        if attacker_center is None or target_center is None:
            return

        ax, ay = attacker_center
        tx, ty = target_center
        vx = tx - ax
        vy = ty - ay
        dist = max(1.0, math.hypot(vx, vy))
        nx = vx / dist
        ny = vy / dist

        attacker_key = str(getattr(attacker, "unit_id", ""))
        target_key = str(getattr(target, "unit_id", ""))
        if not attacker_key or not target_key:
            return

        duration_ms = ATTACK_ANIM_MELEE_MS if melee else ATTACK_ANIM_PROJECTILE_MS
        impact_t = 0.46 if melee else 0.68
        attacker_lunge = max(16.0, min(52.0, dist * 0.18))
        target_push = max(8.0, min(20.0, dist * 0.10))
        flash_color = (122, 214, 255) if shield_only_block else (255, 92, 92)
        projectile_color = self._projectile_color_for_attacker(attacker)

        start_ms = float(pygame.time.get_ticks())
        while self.running:
            self._pump_animation_events()
            if not self.running:
                break

            now_ms = float(pygame.time.get_ticks())
            t = max(0.0, min(1.0, (now_ms - start_ms) / float(max(1, duration_ms))))
            overrides: Dict[str, Dict[str, Any]] = {}

            if melee:
                if t < impact_t:
                    p = t / impact_t
                    move = attacker_lunge * (1.0 - ((1.0 - p) ** 2))
                else:
                    p = (t - impact_t) / max(1e-6, (1.0 - impact_t))
                    move = attacker_lunge * ((1.0 - p) ** 2)
                overrides[attacker_key] = {"dx": nx * move, "dy": ny * move}

            if t >= impact_t:
                hp = (t - impact_t) / max(1e-6, (1.0 - impact_t))
                hp = max(0.0, min(1.0, hp))
                push = target_push * math.sin(hp * math.pi)
                flash_p = max(0.0, min(1.0, 1.0 - (hp / 0.42)))
                flash_alpha = int(178 * flash_p)
                overrides[target_key] = {
                    "dx": nx * push,
                    "dy": ny * push,
                    "flash_color": flash_color,
                    "flash_alpha": flash_alpha,
                }

            self.unit_visual_overrides = overrides
            self._render()

            if (not melee) and t < impact_t:
                pp = max(0.0, min(1.0, t / impact_t))
                px = ax + (vx * pp)
                py = ay + (vy * pp)
                pygame.draw.circle(self.screen, (*projectile_color, 84), (int(px), int(py)), 13)
                pygame.draw.circle(self.screen, projectile_color, (int(px), int(py)), 9)
                pygame.draw.circle(self.screen, (255, 255, 255), (int(px), int(py)), 4)

            pygame.display.flip()
            self.clock.tick(60)
            if t >= 1.0:
                break

        self.unit_visual_overrides = {}

    def _enemy_attack_with_animation(self, attacker: Enemy, target: Enemy | Player) -> float:
        if not attacker.can_act() or not target.is_alive:
            return 0.0
        raw = attacker.attack.roll_damage()
        breakdown = _damage_breakdown(target, raw, ignore_defense=False)
        melee = self._enemy_kind(attacker) == "wolf"
        self._play_attack_animation(
            attacker=attacker,
            target=target,
            melee=melee,
            shield_only_block=self._is_shield_only_block(breakdown),
        )
        return _deal_damage(target, raw, ignore_defense=False)

    def _begin_enhancement_phase(self) -> None:
        self.mode = "enhance"
        self.enh_gacha = EnhanceGacha()
        self._restore_enhance_gacha_state()
        self.enh_auto = False
        self.enh_show_pity = False
        self.enh_logs = []
        self.enh_log_expanded = False
        self.enh_log_scroll = 0
        self.enh_log_lines_per_page = 1
        self.enh_roll_index = 1
        if self.forced_start_enhance_rolls is not None:
            self.enh_total_rolls = self.forced_start_enhance_rolls
        else:
            self.enh_total_rolls = _roll_center_weighted_count(
                self.cfg.min_start_enhance,
                self.cfg.max_start_enhance,
                self.cfg.center_start_enhance,
                self.rng,
            )

        self._enh_rng_backup = random.getstate()
        random.seed(self.rng.randrange(1 << 30))

        if self.forced_start_enhance_rolls is not None:
            self._enh_log(f"강화 시작: {self.enh_total_rolls}회 (고정)")
        else:
            self._enh_log(
                f"강화 시작: {self.enh_total_rolls}회 "
                f"(범위 {self.cfg.min_start_enhance}~{self.cfg.max_start_enhance}, 중심 {self.cfg.center_start_enhance})"
            )
        if (
            self.forced_min_enhance_tier is not None
            and self.forced_min_enhance_tier > 0
            and self.forced_min_enhance_tier_rolls > 0
        ):
            self._enh_log(
                f"티어 하한 적용: {TIERS_NAME[Tier(self.forced_min_enhance_tier)]} 이상 "
                f"({self.forced_min_enhance_tier_rolls}회)"
            )
        self._enh_log("선택지 카드를 클릭하세요. A: 남은 횟수 자동, T: 천장 보기")
        if self.enh_total_rolls <= 0:
            self._end_enhancement_phase_and_start_battle()
            return
        self._build_enhancement_choices()

    def _end_enhancement_phase_and_start_battle(self) -> None:
        if self._enh_rng_backup is not None:
            random.setstate(self._enh_rng_backup)
            self._enh_rng_backup = None

        deck = _build_deck_from_templates(self.enh_templates, copies_each=5, rng=self.rng)
        self.rt = CombatRuntime(deck=deck)
        _draw_n(self.rt, self.cfg, self.rng, self.cfg.initial_draw)

        self.mode = "battle"
        self.turn = 1
        self.actions_left = self.cfg.cards_per_turn
        self.phase = "Player"
        self.game_over = False
        self.win = False
        self.pending_attack = None
        self.logs.clear()
        self.log("전투 시작")
        self.log("카드를 클릭해서 사용하세요. 스페이스: 턴 종료, R: 재시작")

    def _enh_log(self, text: str) -> None:
        self.enh_logs.append(text)
        if self.enh_log_expanded:
            self._clamp_enh_log_scroll()


    def _commit_enhance_choice(self, choice_index: int, animate: bool = True) -> None:
        if self.enh_gacha is None or self.enh_engine is None:
            return
        if not (0 <= choice_index < len(self.enh_choices)):
            return
        if animate and self.mode == "enhance":
            if self.enh_choice_select_anim is not None or self.enh_pending_choice_index is not None:
                return
            self.enh_pending_choice_index = int(choice_index)
            self.enh_choice_select_anim = {
                "start_ms": float(pygame.time.get_ticks()),
                "duration_ms": float(ENH_CHOICE_SELECT_MS),
                "selected_index": int(choice_index),
            }
            return
        self._apply_enhance_choice(choice_index)


    def _update_enhance_choice_animation(self) -> None:
        if self.mode != "enhance":
            self.enh_choice_select_anim = None
            self.enh_pending_choice_index = None
            return
        if self.enh_choice_select_anim is None or self.enh_pending_choice_index is None:
            return
        now_ms = float(pygame.time.get_ticks())
        start_ms = float(self.enh_choice_select_anim.get("start_ms", now_ms))
        duration_ms = max(1.0, float(self.enh_choice_select_anim.get("duration_ms", ENH_CHOICE_SELECT_MS)))
        if now_ms - start_ms < duration_ms:
            return

        idx = int(self.enh_pending_choice_index)
        self.enh_choice_select_anim = None
        self.enh_pending_choice_index = None
        self._apply_enhance_choice(idx)
        if self.mode == "enhance" and self.enh_auto and self.enh_choice_select_anim is None:
            self._run_auto_enhance()

    def _enh_skip_rect(self) -> pygame.Rect:
        return pygame.Rect(self.width // 2 - 120, self.height - 52, 240, 38)

    def _enh_log_collapsed_rect(self) -> pygame.Rect:
        return pygame.Rect(18, self.height - 46, 118, 30)

    def _enh_log_expanded_rect(self) -> pygame.Rect:
        return pygame.Rect(36, 120, self.width - 72, self.height - 170)

    def _clamp_enh_log_scroll(self) -> None:
        max_start = max(0, len(self.enh_logs) - max(1, self.enh_log_lines_per_page))
        self.enh_log_scroll = max(0, min(self.enh_log_scroll, max_start))

    def _open_enh_log_panel(self) -> None:
        self.enh_log_expanded = True
        self._clamp_enh_log_scroll()
        self.enh_log_scroll = max(0, len(self.enh_logs) - max(1, self.enh_log_lines_per_page))

    def _toggle_enh_log_panel(self) -> None:
        if self.enh_log_expanded:
            self.enh_log_expanded = False
            return
        self._open_enh_log_panel()

    def _scroll_enh_log(self, delta: int) -> None:
        if not self.enh_log_expanded:
            return
        self.enh_log_scroll -= int(delta)
        self._clamp_enh_log_scroll()


    def _battle_log_button_rect(self) -> pygame.Rect:
        return pygame.Rect(18, 96, 110, 34)

    def _battle_log_expanded_rect(self) -> pygame.Rect:
        return pygame.Rect(36, 120, self.width - 72, self.height - 170)

    def _clamp_battle_log_scroll(self) -> None:
        max_start = max(0, len(self.logs) - max(1, self.battle_log_lines_per_page))
        self.battle_log_scroll = max(0, min(self.battle_log_scroll, max_start))

    def _open_battle_log_panel(self) -> None:
        self.battle_log_expanded = True
        self._clamp_battle_log_scroll()
        self.battle_log_scroll = max(0, len(self.logs) - max(1, self.battle_log_lines_per_page))

    def _scroll_battle_log(self, delta: int) -> None:
        if not self.battle_log_expanded:
            return
        self.battle_log_scroll -= int(delta)
        self._clamp_battle_log_scroll()

    def run(
        self,
        quit_on_exit: bool = True,
        stop_on_game_over: bool = False,
        stop_on_enhance_complete: bool = False,
    ) -> Optional[bool]:
        encounter_result: Optional[bool] = None
        while self.running:
            self._handle_events()
            self._render()
            pygame.display.flip()
            self.clock.tick(60)
            if stop_on_enhance_complete and self.mode == "battle":
                self.running = False
                break
            if stop_on_game_over and self.mode == "battle" and self.game_over:
                if self.win and self._has_active_enemy_remove_effects():
                    continue
                encounter_result = bool(self.win)
                self.running = False
                break
        if quit_on_exit:
            pygame.quit()
        return encounter_result

    def _has_active_enemy_remove_effects(self) -> bool:
        if not self.enemy_remove_effects:
            return False
        now_ms = float(pygame.time.get_ticks())
        for fx in self.enemy_remove_effects:
            duration = max(1.0, float(fx.get("duration_ms", ENEMY_REMOVE_EFFECT_MS)))
            elapsed = now_ms - float(fx.get("start_ms", now_ms))
            if 0.0 <= elapsed <= duration:
                return True
        return False

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if self.mode == "enhance":
                        if self.enh_show_pity:
                            self.enh_show_pity = False
                            return
                        if self.enh_log_expanded:
                            self.enh_log_expanded = False
                        return
                    if self.mode == "battle":
                        if self.battle_log_expanded:
                            self.battle_log_expanded = False
                            return
                        if self.drag_card_index is not None:
                            self._clear_card_drag(clear_selection=True)
                            self.log("카드 드래그 취소")
                            return
                        if self.selected_card_index is not None:
                            self.selected_card_index = None
                            self.log("카드 선택 취소")
                            return
                        if self.selected_unit_key is not None:
                            self.selected_unit_key = None
                            self.log("유닛 선택 취소")
                        return
                    return
                if event.key == pygame.K_r:
                    self.new_game()
                    return
                if self.mode == "enhance":
                    key_to_index = {
                        pygame.K_1: 0,
                        pygame.K_KP1: 0,
                        pygame.K_2: 1,
                        pygame.K_KP2: 1,
                        pygame.K_3: 2,
                        pygame.K_KP3: 2,
                    }
                    if event.key in key_to_index:
                        if self.enh_choice_select_anim is not None or self.enh_pending_choice_index is not None:
                            return
                        idx = key_to_index[event.key]
                        if 0 <= idx < len(self.enh_choices):
                            self._commit_enhance_choice(idx)
                            if self.mode == "enhance" and self.enh_auto and self.enh_choice_select_anim is None:
                                self._run_auto_enhance()
                        return
                    if event.key == pygame.K_a:
                        self.enh_auto = True
                        self._enh_log("자동 강화 시작: 남은 횟수를 최고 티어 우선으로 진행")
                        self._run_auto_enhance()
                        return
                    if event.key == pygame.K_t:
                        self.enh_show_pity = not self.enh_show_pity
                        return
                    if event.key == pygame.K_PAGEUP:
                        self._scroll_enh_log(+6)
                        return
                    if event.key == pygame.K_PAGEDOWN:
                        self._scroll_enh_log(-6)
                        return
                    if event.key == pygame.K_HOME:
                        if self.enh_log_expanded:
                            self.enh_log_scroll = 0
                            self._clamp_enh_log_scroll()
                        return
                    if event.key == pygame.K_END:
                        if self.enh_log_expanded:
                            self._clamp_enh_log_scroll()
                            self.enh_log_scroll = max(0, len(self.enh_logs) - max(1, self.enh_log_lines_per_page))
                        return
                if self.mode == "battle":
                    hot_idx = self._battle_card_hotkey_index(event.key)
                    if hot_idx is not None:
                        if self._handle_battle_card_hotkey(hot_idx):
                            return
                    if event.key == pygame.K_PAGEUP:
                        self._scroll_battle_log(+6)
                        return
                    if event.key == pygame.K_PAGEDOWN:
                        self._scroll_battle_log(-6)
                        return
                    if event.key == pygame.K_HOME:
                        if self.battle_log_expanded:
                            self.battle_log_scroll = 0
                            self._clamp_battle_log_scroll()
                        return
                    if event.key == pygame.K_END:
                        if self.battle_log_expanded:
                            self._clamp_battle_log_scroll()
                            self.battle_log_scroll = max(0, len(self.logs) - max(1, self.battle_log_lines_per_page))
                        return
                if event.key == pygame.K_SPACE:
                    if self.mode == "battle" and self.phase == "Player" and self.pending_attack is None and not self.game_over:
                        self._end_player_turn()
                    return
            if event.type == pygame.MOUSEWHEEL:
                if self.mode == "enhance" and self.enh_log_expanded:
                    self._scroll_enh_log(event.y)
                if self.mode == "battle" and self.battle_log_expanded:
                    self._scroll_battle_log(event.y)
                continue
            if event.type == pygame.MOUSEMOTION:
                self._update_card_drag(event.pos)
                continue
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if self.drag_card_index is not None:
                    self._finish_card_drag(event.pos)
                continue
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.mode == "enhance":
                    self._handle_enhance_click(event.pos)
                    continue
                if self._try_begin_card_drag(event.pos):
                    continue
                self._handle_left_click(event.pos)

    @staticmethod
    def _battle_card_hotkey_index(key: int) -> Optional[int]:
        key_map = {
            pygame.K_1: 0,
            pygame.K_KP1: 0,
            pygame.K_2: 1,
            pygame.K_KP2: 1,
            pygame.K_3: 2,
            pygame.K_KP3: 2,
            pygame.K_4: 3,
            pygame.K_KP4: 3,
            pygame.K_5: 4,
            pygame.K_KP5: 4,
            pygame.K_6: 5,
            pygame.K_KP6: 5,
            pygame.K_7: 6,
            pygame.K_KP7: 6,
            pygame.K_8: 7,
            pygame.K_KP8: 7,
            pygame.K_9: 8,
            pygame.K_KP9: 8,
            pygame.K_0: 9,
            pygame.K_KP0: 9,
        }
        return key_map.get(key)

    def _handle_battle_card_hotkey(self, hot_idx: int) -> bool:
        if self.mode != "battle" or self.game_over or self.phase != "Player":
            return False
        if self.pending_attack is not None:
            return False
        if self.actions_left <= 0:
            return True
        if not (0 <= hot_idx < len(self.rt.hand)):
            return False

        if self.selected_card_index == hot_idx:
            card = self.rt.hand[hot_idx]
            if card.type == "attack":
                self.log("공격 카드는 사거리 내 적 클릭으로 사용")
                return True
            self._play_card(hot_idx)
            return True

        self.selected_card_index = hot_idx
        self.log(f"카드 선택: {self.rt.hand[hot_idx].name} (숫자키 재입력 사용 / ESC,X 취소)")
        return True

    def _clear_card_drag(self, clear_selection: bool = False) -> None:
        self.drag_card_index = None
        self.drag_card_anchor = (0, 0)
        self.drag_card_mouse_pos = (0, 0)
        self.drag_card_start_pos = (0, 0)
        self.drag_card_moved = False
        self.drag_card_had_lift = False
        if clear_selection:
            self.selected_card_index = None

    def _try_begin_card_drag(self, pos: Tuple[int, int]) -> bool:
        if self.mode != "battle" or self.game_over or self.phase != "Player":
            return False
        if self.pending_attack is not None or self.battle_log_expanded:
            return False
        if self.actions_left <= 0:
            return False

        card_rects = self._display_card_rects()
        for i, rect in enumerate(card_rects):
            if rect.collidepoint(pos):
                self.drag_card_index = i
                self.drag_card_anchor = (pos[0] - rect.x, pos[1] - rect.y)
                self.drag_card_mouse_pos = pos
                self.drag_card_start_pos = pos
                self.drag_card_moved = False
                self.drag_card_had_lift = False
                return True
        return False

    def _update_card_drag(self, pos: Tuple[int, int]) -> None:
        if self.drag_card_index is None:
            return
        self.drag_card_mouse_pos = pos
        dy = pos[1] - self.drag_card_start_pos[1]
        if (-dy) >= DRAG_CANCEL_CLICK_UPWARD_PX:
            self.drag_card_had_lift = True
        # 위로 임계값 이상이면 드래그 카드 모드 ON,
        # 다시 내려오면 즉시 OFF로 되돌린다.
        self.drag_card_moved = ((-dy) >= DRAG_PROMOTE_UPWARD_PX)

    def _enemy_hit_at_pos(self, pos: Tuple[int, int], valid: Optional[set[Enemy]] = None) -> Optional[Enemy]:
        for enemy, rect, _ in self._enemy_slots():
            if rect.collidepoint(pos) and enemy.is_alive:
                if valid is None or enemy in valid:
                    return enemy
        return None

    def _handle_card_click_index(self, card_index: int) -> None:
        if not (0 <= card_index < len(self.rt.hand)):
            return
        card = self.rt.hand[card_index]
        self.selected_unit_key = None
        if self.selected_card_index == card_index:
            if card.type == "attack":
                self.selected_card_index = None
                self.log("카드 선택 취소")
            else:
                self._play_card(card_index)
        else:
            self.selected_card_index = card_index
            self.log(f"카드 선택: {self.rt.hand[card_index].name} (재클릭 사용 / ESC,X 취소)")

    def _finish_card_drag(self, pos: Tuple[int, int]) -> None:
        drag_index = self.drag_card_index
        moved = bool(self.drag_card_moved)
        had_lift = bool(self.drag_card_had_lift)
        self._clear_card_drag()
        if drag_index is None:
            return
        if self.mode != "battle" or self.game_over or self.phase != "Player":
            return
        if self.pending_attack is not None or self.actions_left <= 0:
            return
        if not (0 <= drag_index < len(self.rt.hand)):
            return

        if not moved:
            if had_lift:
                return
            self._handle_card_click_index(drag_index)
            return

        card = self.rt.hand[drag_index]
        if card.type == "attack":
            attack_range = int(card.stats.get("range", 1) or 1)
            if bool(card.effects.get("max_range", False)):
                attack_range = max(attack_range, 99)
            in_range = set(self._in_range_enemies(attack_range))
            target = self._enemy_hit_at_pos(pos, in_range)
            if target is None:
                self.selected_card_index = drag_index
                self.log("드래그 취소: 사거리 내 적에게 놓아야 사용")
                return
            self.selected_unit_key = None
            self._play_card(drag_index)
            if self.pending_attack is not None and not self._resolve_pending_attack_target(target):
                self._cancel_pending_attack()
            return

        unit_hit = self._unit_at_pos(pos)
        left_zone, right_zone, _ = self._battlefield_bounds()
        field_rect = left_zone.union(right_zone)
        if (unit_hit is not None and unit_hit[0] == "Player") or field_rect.collidepoint(pos):
            self._play_card(drag_index)
            return

        self.selected_card_index = drag_index
        self.log("드래그 취소: 전장으로 드래그하면 사용")

    def _handle_enhance_click(self, pos: Tuple[int, int]) -> None:
        if self.enh_choice_select_anim is not None or self.enh_pending_choice_index is not None:
            return
        collapsed = self._enh_log_collapsed_rect()
        expanded = self._enh_log_expanded_rect()
        close_rect = pygame.Rect(expanded.right - 92, expanded.y + 10, 76, 28)

        if self.enh_log_expanded:
            if close_rect.collidepoint(pos):
                self.enh_log_expanded = False
                return
            if expanded.collidepoint(pos):
                return
            self.enh_log_expanded = False
            return

        if collapsed.collidepoint(pos):
            self._toggle_enh_log_panel()
            return

        if self.enh_choices and self._enh_skip_rect().collidepoint(pos):
            self._skip_enhance_choice()
            return

        rects = self._enhance_choice_rects()
        for i, rect in enumerate(rects):
            if rect.collidepoint(pos):
                self._commit_enhance_choice(i)
                if self.mode == "enhance" and self.enh_auto and self.enh_choice_select_anim is None:
                    self._run_auto_enhance()
                return

    def _handle_left_click(self, pos: Tuple[int, int]) -> None:
        if self.game_over:
            return
        if self.mode != "battle":
            return
        if self.phase != "Player":
            return

        if self.pending_attack is not None:
            if not self._try_target_click(pos):
                self._cancel_pending_attack()
            return

        selected_attack_idx: Optional[int] = None
        if (
            self.selected_card_index is not None
            and 0 <= self.selected_card_index < len(self.rt.hand)
            and self.rt.hand[self.selected_card_index].type == "attack"
        ):
            selected_attack_idx = self.selected_card_index

        unit_hit = self._unit_at_pos(pos)
        if unit_hit is not None:
            kind, unit = unit_hit
            if kind == "enemy" and selected_attack_idx is not None:
                card = self.rt.hand[selected_attack_idx]
                attack_range = int(card.stats.get("range", 1) or 1)
                if bool(card.effects.get("max_range", False)):
                    attack_range = max(attack_range, 99)
                in_range = set(self._in_range_enemies(attack_range))
                if unit in in_range:
                    # 공격 대상 클릭은 유닛 선택과 분리한다.
                    self.selected_unit_key = None
                    self._play_card(selected_attack_idx)
                    if self.pending_attack is not None and not self._resolve_pending_attack_target(unit):
                        self._cancel_pending_attack()
                    return
                # 공격 카드가 선택된 상태에서 다른 유닛을 터치하면 카드 선택을 해제한다.
                self.selected_card_index = None
                self.log("카드 선택 취소")
            elif self.selected_card_index is not None:
                self.selected_card_index = None
                self.log("카드 선택 취소")

            key = (kind, unit.unit_id)
            if self.selected_unit_key == key:
                self.selected_unit_key = None
            else:
                self.selected_unit_key = key
            return
        else:
            # 유닛 외 영역 클릭 시 선택 해제
            self.selected_unit_key = None

        log_button = self._battle_log_button_rect()
        log_panel = self._battle_log_expanded_rect()
        close_log_rect = pygame.Rect(log_panel.right - 92, log_panel.y + 10, 76, 28)
        if self.battle_log_expanded:
            if close_log_rect.collidepoint(pos):
                self.battle_log_expanded = False
                return
            if log_panel.collidepoint(pos):
                return
            self.battle_log_expanded = False
            return
        if log_button.collidepoint(pos):
            if self.selected_card_index is not None:
                self.selected_card_index = None
            self._open_battle_log_panel()
            return

        if self.end_button_rect.collidepoint(pos):
            if self.selected_card_index is not None:
                self.selected_card_index = None
            self._end_player_turn()
            return

        if self.actions_left <= 0:
            return

        card_rects = self._display_card_rects()
        cancel_rect = self._selected_card_cancel_rect(card_rects)
        if cancel_rect is not None and cancel_rect.collidepoint(pos):
            self.selected_card_index = None
            self.log("카드 선택 취소")
            return

        clicked_card = False
        for i, rect in enumerate(card_rects):
            if rect.collidepoint(pos):
                clicked_card = True
                self._handle_card_click_index(i)
                return

        if not clicked_card and self.selected_card_index is not None:
            self.selected_card_index = None
            self.log("카드 선택 취소")

    def _card_rects(self) -> List[pygame.Rect]:
        n = len(self.rt.hand)
        if n <= 0:
            return []
        desired_w = 420
        desired_h = 240
        gap = 18
        margin = 20
        max_fit_w = int((self.width - (margin * 2) - (n - 1) * gap) / n)
        card_w = max(140, min(desired_w, max_fit_w))
        card_h = int(card_w * (desired_h / desired_w))
        total_w = n * card_w + (n - 1) * gap
        x0 = max(margin, (self.width - total_w) // 2)
        y = self.height - card_h - 18
        return [pygame.Rect(x0 + i * (card_w + gap), y, card_w, card_h) for i in range(n)]

    def _display_card_rects(self) -> List[pygame.Rect]:
        rects = [r.copy() for r in self._card_rects()]
        idx = self.selected_card_index
        if idx is not None and 0 <= idx < len(rects):
            rects[idx].move_ip(0, -28)
        return rects

    def _selected_card_cancel_rect(self, rects: Optional[List[pygame.Rect]] = None) -> Optional[pygame.Rect]:
        idx = self.selected_card_index
        if idx is None:
            return None
        rs = rects if rects is not None else self._display_card_rects()
        if not (0 <= idx < len(rs)):
            return None
        r = rs[idx]
        return pygame.Rect(r.right - 30, r.y + 6, 24, 24)

    def _hovered_card_index(self) -> Optional[int]:
        if self.mode != "battle":
            return None
        if self.drag_card_index is not None:
            return None
        mx, my = pygame.mouse.get_pos()
        for i, rect in enumerate(self._display_card_rects()):
            if rect.collidepoint((mx, my)):
                return i
        return None

    def _battlefield_bounds(self) -> Tuple[pygame.Rect, pygame.Rect, int]:
        card_rects = self._card_rects()
        cards_top = card_rects[0].top if card_rects else (self.height - 220)
        field_top = 96
        field_bottom = max(field_top + 220, cards_top - 24)
        field_h = max(220, field_bottom - field_top)
        half_gap = 16
        left = pygame.Rect(24, field_top, max(240, self.width // 2 - 24 - half_gap), field_h)
        right = pygame.Rect(self.width // 2 + half_gap, field_top, max(240, self.width - (self.width // 2 + half_gap) - 24), field_h)
        y_center = field_top + field_h // 2
        return left, right, y_center

    def _player_shape(self) -> Tuple[Tuple[int, int], int]:
        left_zone, _, y_center = self._battlefield_bounds()
        return (left_zone.centerx, y_center), 54


    def _unit_at_pos(self, pos: Tuple[int, int]) -> Optional[Tuple[str, Any]]:
        for enemy, rect, _ in self._enemy_slots():
            if rect.collidepoint(pos):
                return ("enemy", enemy)
        (cx, cy), r = self._player_shape()
        dx = pos[0] - cx
        dy = pos[1] - cy
        if (dx * dx + dy * dy) <= (r * r):
            return ("Player", self.player)
        return None

    def _get_selected_unit(self) -> Optional[Tuple[str, Any]]:
        if self.selected_unit_key is None:
            return None
        k, uid = self.selected_unit_key
        if k == "Player":
            if self.player.is_alive:
                return ("Player", self.player)
            return None
        if k == "enemy":
            for row in self.enemy_rows:
                for e in row:
                    if e.unit_id == uid and e.is_alive:
                        return ("enemy", e)
        return None

    def _unit_info_lines(self, kind: str, unit: Any) -> List[str]:
        lines: List[str] = []
        lines.append(unit.name)
        lines.append(f"HP {unit.hp:.1f}/{unit.max_hp:.1f}")
        if unit.attack.power > 0:
            lines.append(f"ATK {unit.attack.power:.1f}")
        if unit.defense.shield_power > 0:
            lines.append(f"방어력 {unit.defense.shield_power:.1f}")
        if kind == "Player":
            base_armor, bonus_armor = self._player_armor_parts()
            if base_armor > 0 or bonus_armor > 0:
                if bonus_armor > 0:
                    lines.append(f"갑옷 {base_armor:.1f} (+{bonus_armor:.1f})")
                else:
                    lines.append(f"갑옷 {base_armor:.1f}")
        elif unit.defense.armor > 0:
            lines.append(f"갑옷 {unit.defense.armor:.1f}")
        if unit.state.shield > 0:
            lines.append(f"보호막 {unit.state.shield:.1f}")
        if kind == "enemy":
            dist = self._enemy_distance_map().get(unit.unit_id)
            if dist is not None:
                lines.append(f"거리 {dist}")
        intent = self._boss_intent_text(unit) if kind != "Player" else ""
        if intent:
            lines.append(intent)
        if kind == "Player":
            lines.append(f"충전 +{self.rt.resource}")

        bleed_turns = int(max(0, unit.state.tags.get("bleed_turns", 0)))
        bleed_dmg = float(max(0.0, unit.state.tags.get("bleed_damage", 0.0)))
        if bleed_turns > 0 and bleed_dmg > 0:
            lines.append(f"출혈 {bleed_dmg:.1f}/턴 ({bleed_turns}턴)")
        freeze_turns = int(max(0, unit.state.frozen_turns))
        if freeze_turns > 0:
            lines.append(f"빙결 {freeze_turns}")
        return lines

    def _draw_unit_tooltip(self) -> None:
        if self.mode != "battle":
            return
        if self.battle_log_expanded:
            return

        hovered = self._unit_at_pos(pygame.mouse.get_pos())
        selected = self._get_selected_unit()
        selected_panel = pygame.Rect(0, 0, 0, 0)
        if selected is not None:
            sk, su = selected
            selected_panel = self._draw_unit_info_panel(sk, su)

        if hovered is not None:
            hk, hu = hovered
            # 같은 유닛이면 중복 패널을 그리지 않는다.
            if selected is None or not (selected[0] == hk and selected[1] is hu):
                lines = self._unit_info_lines(hk, hu)
                w = 250
                line_h = self.tiny.get_linesize() + 2
                h = 18 + 14 + line_h * len(lines) + 10
                hx, hy = self._selected_tooltip_anchor(hk, hu)
                if hx + w > self.width - 8:
                    hx = self.width - w - 8
                if hy + h > self.height - 8:
                    hy = self.height - h - 8
                if hx < 8:
                    hx = 8
                if hy < 8:
                    hy = 8
                hover_rect = pygame.Rect(hx, hy, w, h)
                if selected_panel.width > 0 and hover_rect.colliderect(selected_panel):
                    # 겹치면 hover 패널만 아래(또는 위)로 재배치
                    self._draw_unit_info_panel_with_anchor(
                        hk,
                        hu,
                        selected_panel.bottom + 8,
                        fallback_top=max(8, selected_panel.y - h - 8),
                    )
                else:
                    self._draw_unit_info_panel(hk, hu)

    def _draw_unit_info_panel_with_anchor(
        self,
        kind: str,
        unit: Any,
        forced_y: int,
        fallback_top: int,
    ) -> pygame.Rect:
        lines = self._unit_info_lines(kind, unit)
        if not lines:
            return pygame.Rect(0, 0, 0, 0)
        w = 250
        line_h = self.tiny.get_linesize() + 2
        h = 14 + line_h * len(lines) + 10
        panel = self._unit_info_panel_rect(kind, unit, w, h, forced_y=forced_y, fallback_top=fallback_top)
        pygame.draw.rect(self.screen, PANEL, panel, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, panel, width=2, border_radius=8)
        yy = panel.y + 8
        for i, line in enumerate(lines):
            color = TEXT if i == 0 else MUTED
            self._draw_info_line(panel.x + 10, yy, line, color)
            yy += line_h
        return panel

    def _draw_unit_info_panel(
        self,
        kind: str,
        unit: Any,
    ) -> pygame.Rect:
        lines = self._unit_info_lines(kind, unit)
        if not lines:
            return pygame.Rect(0, 0, 0, 0)
        w = 250
        line_h = self.tiny.get_linesize() + 2
        h = 14 + line_h * len(lines) + 10
        panel = self._unit_info_panel_rect(kind, unit, w, h)
        pygame.draw.rect(self.screen, PANEL, panel, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, panel, width=2, border_radius=8)
        yy = panel.y + 8
        for i, line in enumerate(lines):
            color = TEXT if i == 0 else MUTED
            self._draw_info_line(panel.x + 10, yy, line, color)
            yy += line_h
        return panel

    def _unit_rect(self, kind: str, unit: Any) -> pygame.Rect:
        if kind == "Player":
            (cx, cy), r = self._player_shape()
            return pygame.Rect(cx - r, cy - r, r * 2, r * 2)
        if kind == "enemy":
            for enemy, rect, _ in self._enemy_slots():
                if enemy is unit:
                    return rect.copy()
        return pygame.Rect(16, 16, 1, 1)

    def _clamp_panel_rect(self, rect: pygame.Rect) -> pygame.Rect:
        x = min(max(8, rect.x), self.width - rect.w - 8)
        y = min(max(8, rect.y), self.height - rect.h - 8)
        return pygame.Rect(x, y, rect.w, rect.h)

    def _unit_info_panel_rect(
        self,
        kind: str,
        unit: Any,
        w: int,
        h: int,
        forced_y: Optional[int] = None,
        fallback_top: Optional[int] = None,
    ) -> pygame.Rect:
        u = self._unit_rect(kind, unit).inflate(10, 10)

        candidates: List[pygame.Rect] = []
        if forced_y is not None:
            candidates.append(pygame.Rect(u.right + 12, forced_y, w, h))
            candidates.append(pygame.Rect(u.left - w - 12, forced_y, w, h))
            if fallback_top is not None:
                candidates.append(pygame.Rect(u.right + 12, fallback_top, w, h))
                candidates.append(pygame.Rect(u.left - w - 12, fallback_top, w, h))
        else:
            candidates.extend(
                [
                    pygame.Rect(u.right + 12, u.y - 4, w, h),
                    pygame.Rect(u.left - w - 12, u.y - 4, w, h),
                    pygame.Rect(u.centerx - (w // 2), u.top - h - 8, w, h),
                    pygame.Rect(u.centerx - (w // 2), u.bottom + 8, w, h),
                ]
            )

        best = None
        best_score = None
        for cand in candidates:
            clamped = self._clamp_panel_rect(cand)
            overlap_area = clamped.clip(u).width * clamped.clip(u).height
            # 상단 패널(헤더)와 겹치지 않도록 약한 페널티
            header_overlap = 1 if clamped.y < 80 else 0
            score = overlap_area * 1000 + header_overlap
            if best is None or score < best_score:
                best = clamped
                best_score = score
            if score == 0:
                break
        return best if best is not None else self._clamp_panel_rect(pygame.Rect(16, 16, w, h))

    def _selected_tooltip_anchor(self, kind: str, unit: Any) -> Tuple[int, int]:
        if kind == "Player":
            (cx, cy), r = self._player_shape()
            return cx + r + 14, cy - r
        if kind == "enemy":
            for enemy, rect, _ in self._enemy_slots():
                if enemy is unit:
                    return rect.right + 12, rect.y - 4
        return 16, 16

    def _enhance_choice_rects(self) -> List[pygame.Rect]:
        n = len(self.enh_choices)
        if n <= 0:
            return []
        top = 108
        bottom = self.height - 64
        h = max(360, min(720, bottom - top))
        gap = 20
        margin_x = 16
        avail_w = self.width - margin_x * 2 - (n - 1) * gap
        w = max(280, int(avail_w / n))
        total_w = n * w + (n - 1) * gap
        x0 = max(margin_x, (self.width - total_w) // 2)
        return [pygame.Rect(x0 + i * (w + gap), top, w, h) for i in range(n)]

    def _mix_color(
        self,
        a: Tuple[int, int, int],
        b: Tuple[int, int, int],
        t: float,
    ) -> Tuple[int, int, int]:
        tt = max(0.0, min(1.0, float(t)))
        return (
            int(a[0] + (b[0] - a[0]) * tt),
            int(a[1] + (b[1] - a[1]) * tt),
            int(a[2] + (b[2] - a[2]) * tt),
        )

    def _blit_text_stroke(
        self,
        surface: pygame.Surface,
        font: pygame.font.Font,
        text: str,
        pos: Tuple[int, int],
        color: Tuple[int, int, int],
        stroke_color: Tuple[int, int, int],
        stroke_px: int = 1,
    ) -> None:
        sx, sy = int(pos[0]), int(pos[1])
        stroke = max(0, int(stroke_px))
        if stroke > 0:
            stroke_surf = font.render(text, True, stroke_color)
            for ox in range(-stroke, stroke + 1):
                for oy in range(-stroke, stroke + 1):
                    if ox == 0 and oy == 0:
                        continue
                    surface.blit(stroke_surf, (sx + ox, sy + oy))
        surface.blit(font.render(text, True, color), (sx, sy))

    def _enhance_hovered_choice_index(self, rects: List[pygame.Rect]) -> Optional[int]:
        if self.enh_log_expanded:
            return None
        if self.enh_choice_select_anim is not None or self.enh_pending_choice_index is not None:
            return None
        mx, my = pygame.mouse.get_pos()
        for i, rect in enumerate(rects):
            if rect.collidepoint((mx, my)):
                return i
        return None

    def _enhance_choice_style(self, tier_idx: int, hover_t: float) -> Dict[str, Tuple[int, int, int]]:
        ht = max(0.0, min(1.0, float(hover_t)))
        tier_col = _tier_color(tier_idx)
        fill = self._mix_color(PANEL, tier_col, 0.16 + (0.13 * ht))
        border = self._mix_color(BORDER, tier_col, 0.56 + (0.28 * ht))
        title = self._mix_color(TEXT, tier_col, 0.28 + (0.30 * ht))
        desc = self._mix_color(MUTED, tier_col, 0.18)
        accent = self._mix_color(tier_col, (255, 255, 255), 0.12 + (0.16 * ht))
        art_border = self._mix_color(BORDER, tier_col, 0.46 + (0.24 * ht))
        stroke = self._mix_color((10, 12, 18), tier_col, 0.16)
        return {
            "fill": fill,
            "border": border,
            "title": title,
            "desc": desc,
            "accent": accent,
            "art_border": art_border,
            "stroke": stroke,
            "tier": tier_col,
        }

    def _draw_enhancement_choice_panel(
        self,
        target: pygame.Surface,
        plan: Dict[str, Any],
        rect: pygame.Rect,
        slot_no: int,
        hover_t: float,
    ) -> None:
        tier_idx = int(plan.get("idx", 0))
        style = self._enhance_choice_style(tier_idx, hover_t)
        pygame.draw.rect(target, style["fill"], rect, border_radius=10)
        if hover_t > 0.001:
            hover_overlay = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            hover_overlay.fill((*self._mix_color(style["fill"], style["tier"], 0.45), int(26 + (58 * hover_t))))
            target.blit(hover_overlay, rect.topleft)
        border_w = 2 + int(round(hover_t))
        pygame.draw.rect(target, style["border"], rect, width=border_w, border_radius=10)

        inner_x = rect.x + 12
        inner_w = rect.w - 24
        reserve_for_text = 172
        art_h = max(180, min(int(rect.h * 0.68), rect.h - reserve_for_text))
        art_rect = pygame.Rect(inner_x, rect.y + 12, inner_w, art_h)
        self._draw_card_visual(plan["card"], art_rect, surface=target)
        pygame.draw.rect(target, style["art_border"], art_rect, width=2, border_radius=8)

        text_x = inner_x
        text_w = inner_w
        text_y = art_rect.bottom + 10
        has_bonus = any(
            bool(plan.get(k, False))
            for k in ("efficiency_proc", "efficiency_double_proc", "same_tier_bonus_proc", "lower_bonus_proc")
        )

        title_text = f"{slot_no}) {plan['card'].name}"
        self._blit_text_stroke(
            target,
            self.enh_choice_big,
            title_text,
            (text_x, text_y),
            style["title"],
            style["stroke"],
            stroke_px=1,
        )

        tier_text = TIERS_NAME[Tier(tier_idx)]
        self._blit_text_stroke(
            target,
            self.enh_choice_big,
            f"티어: {tier_text}",
            (text_x, text_y + 26),
            style["tier"],
            style["stroke"],
            stroke_px=1,
        )
        tier_surf = self.enh_choice_big.render(f"티어: {tier_text}", True, style["tier"])
        tier_icon = self._tier_icon_surface(tier_idx)
        if tier_icon is not None:
            icon_size = 24
            icon_surf = pygame.transform.smoothscale(tier_icon, (icon_size, icon_size))
            icon_x = text_x + tier_surf.get_width() + 4
            icon_y = text_y + 26 + max(0, (tier_surf.get_height() - icon_size) // 2)
            target.blit(icon_surf, (icon_x, icon_y))

        current_desc = describe_card(plan["card"], self.player)
        self._draw_wrapped(
            f"현재: {current_desc}",
            pygame.Rect(text_x, text_y + 56, text_w, 36),
            self.small,
            style["desc"],
            max_lines=2,
            surface=target,
        )
        self._draw_wrapped(
            f"강화: {plan.get('display', '-')}",
            pygame.Rect(text_x, text_y + 98, text_w, 56),
            self.enh_choice_mid,
            style["accent"],
            max_lines=2,
            surface=target,
        )
        cost = plan.get("cost")
        if cost:
            self._draw_wrapped(
                str(cost.get("text", "대가")),
                pygame.Rect(text_x, text_y + 154, text_w, 28),
                self.small,
                (236, 110, 100),
                max_lines=1,
                surface=target,
            )

        if has_bonus:
            items: List[Tuple[str, Any, int, int]] = []
            if bool(plan.get("efficiency_proc", False)):
                items.append(("eff", ("x1.5", (212, 205, 152)), 38, 38))
            if bool(plan.get("efficiency_double_proc", False)):
                items.append(("eff", ("x2", (150, 204, 166)), 38, 38))
            if bool(plan.get("same_tier_bonus_proc", False)):
                iw, ih = self._same_tier_bonus_dims(tier_idx)
                items.append(("gem", tier_idx, iw, ih))
            if bool(plan.get("lower_bonus_proc", False)):
                iw, ih = self._lower_tier_bonus_dims(tier_idx)
                items.append(("lower_gem", tier_idx, iw, ih))

            if items:
                pad_x = 8
                pad_y = 8
                gap = 6
                content_w = sum(it[2] for it in items) + gap * (len(items) - 1)
                content_h = max(it[3] for it in items)
                box_w = content_w + pad_x * 2
                box_h = content_h + pad_y * 2

                bonus_box = pygame.Rect(
                    rect.right - 12 - box_w,
                    rect.bottom - 12 - box_h,
                    box_w,
                    box_h,
                )
                pygame.draw.rect(target, (24, 30, 44), bonus_box, border_radius=8)
                pygame.draw.rect(target, style["border"], bonus_box, width=1, border_radius=8)

                bx = bonus_box.x + pad_x
                for idx, (kind, payload, iw, ih) in enumerate(items):
                    iy = bonus_box.y + pad_y + (content_h - ih) // 2
                    if kind == "eff":
                        label, color = payload
                        self._draw_efficiency_badge((bx + 19, iy + 19), label, color, surface=target)
                    elif kind == "gem":
                        self._draw_same_tier_bonus(bx, iy, int(payload), surface=target)
                    elif kind == "lower_gem":
                        self._draw_lower_tier_bonus(bx, iy, int(payload), surface=target)
                    else:
                        txt = payload
                        target.blit(txt, (bx, iy))
                    if idx < len(items) - 1:
                        sep_x = bx + iw + (gap // 2)
                        pygame.draw.line(
                            target,
                            style["border"],
                            (sep_x, bonus_box.y + 6),
                            (sep_x, bonus_box.bottom - 6),
                            1,
                        )
                    bx += iw + gap

    def _draw_wrapped(
        self,
        text: str,
        rect: pygame.Rect,
        font: pygame.font.Font,
        color: Tuple[int, int, int],
        max_lines: int,
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        dst = self.screen if surface is None else surface
        words = (text or "").split()
        if not words:
            return
        lines: List[str] = []
        current = words[0]
        for w in words[1:]:
            candidate = f"{current} {w}"
            if font.size(candidate)[0] <= rect.w:
                current = candidate
            else:
                lines.append(current)
                current = w
                if len(lines) >= max_lines:
                    break
        if len(lines) < max_lines:
            lines.append(current)
        for i, line in enumerate(lines[:max_lines]):
            dst.blit(font.render(line, True, color), (rect.x, rect.y + i * (font.get_linesize() + 1)))

    def _draw_inline_segments(
        self,
        x: int,
        y: int,
        segments: List[Tuple[str, Tuple[int, int, int]]],
        font: pygame.font.Font,
    ) -> int:
        cx = x
        for text, color in segments:
            if not text:
                continue
            surf = font.render(text, True, color)
            self.screen.blit(surf, (cx, y))
            cx += surf.get_width()
        return cx

    def _player_armor_parts(self) -> Tuple[float, float]:
        bonus = max(0.0, float(self.rt.temp_armor_bonus))
        if bonus <= 0:
            return max(0.0, float(self.player.defense.armor)), 0.0
        # 적 턴 중에는 armor가 임시 보너스 포함값일 수 있어 기본값을 역산한다.
        if self.phase == "enemy":
            base = max(0.0, float(self.player.defense.armor) - bonus)
        else:
            base = max(0.0, float(self.player.defense.armor))
        return base, bonus

    def _draw_armor_line(
        self,
        x: int,
        y: int,
        base_armor: float,
        bonus_armor: float,
        font: pygame.font.Font,
        base_color: Tuple[int, int, int],
    ) -> None:
        if bonus_armor > 0:
            self._draw_inline_segments(
                x,
                y,
                [
                    (f"갑옷 {base_armor:.1f} ", base_color),
                    (f"(+{bonus_armor:.1f})", TEMP_BUFF),
                ],
                font,
            )
        else:
            self.screen.blit(font.render(f"갑옷 {base_armor:.1f}", True, base_color), (x, y))

    def _draw_info_line(self, x: int, y: int, line: str, color: Tuple[int, int, int]) -> None:
        if line.startswith("갑옷 ") and "(+" in line and line.endswith(")"):
            try:
                pivot = line.index(" (+")
                left = line[:pivot + 1]  # trailing space 유지
                right = line[pivot + 1:]  # "(+12.0)"
                self._draw_inline_segments(x, y, [(left, color), (right, TEMP_BUFF)], self.tiny)
                return
            except Exception:
                pass
        self.screen.blit(self.tiny.render(line, True, color), (x, y))

    def _draw_card_background(
        self,
        rect: pygame.Rect,
        card_type: str,
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        dst = self.screen if surface is None else surface
        img = self.attack_card_image if card_type == "attack" else self.defense_card_image
        if img is None:
            fill = CARD_ATTACK if card_type == "attack" else CARD_DEFENSE
            pygame.draw.rect(dst, fill, rect, border_radius=8)
            return
        scaled = pygame.transform.smoothscale(img, (rect.w, rect.h))
        dst.blit(scaled, rect.topleft)

    def _tier_icon_surface(self, tier_idx: int) -> Optional[pygame.Surface]:
        ti = int(tier_idx)
        if ti in self.tier_icon_cache:
            return self.tier_icon_cache[ti]
        path = os.path.join("images", "tier_icons", f"t{ti}.png")
        surf: Optional[pygame.Surface]
        if os.path.exists(path):
            try:
                surf = pygame.image.load(path).convert_alpha()
            except Exception:
                surf = None
        else:
            surf = None
        self.tier_icon_cache[ti] = surf
        return surf

    def _draw_efficiency_badge(
        self,
        center: Tuple[int, int],
        text: str,
        border_color: Tuple[int, int, int],
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        dst = self.screen if surface is None else surface
        radius = 19
        pygame.draw.circle(dst, (24, 30, 44), center, radius)
        pygame.draw.circle(dst, border_color, center, radius, width=3)
        txt = self.tiny.render(text, True, (255, 255, 255))
        tr = txt.get_rect(center=(center[0] - 2, center[1]))
        dst.blit(txt, tr.topleft)

    def _same_tier_bonus_dims(self, tier_idx: int) -> Tuple[int, int]:
        icon = self._tier_icon_surface(tier_idx)
        if icon is not None:
            return 38, 38
        return 20, 20

    def _lower_tier_bonus_dims(self, tier_idx: int) -> Tuple[int, int]:
        lower_idx = max(0, int(tier_idx) - 1)
        icon = self._tier_icon_surface(lower_idx)
        if icon is not None:
            return 38, 38
        return 20, 20

    def _draw_same_tier_bonus(
        self,
        x: int,
        y: int,
        tier_idx: int,
        surface: Optional[pygame.Surface] = None,
    ) -> Tuple[int, int]:
        dst = self.screen if surface is None else surface
        icon = self._tier_icon_surface(tier_idx)
        if icon is not None:
            iw, ih = 38, 38
            icon_s = pygame.transform.smoothscale(icon, (iw, ih))
            dst.blit(icon_s, (x, y))
            return iw, ih
        pygame.draw.circle(dst, _tier_color(tier_idx), (x + 10, y + 10), 10)
        return 20, 20

    def _draw_lower_tier_bonus(
        self,
        x: int,
        y: int,
        tier_idx: int,
        surface: Optional[pygame.Surface] = None,
    ) -> Tuple[int, int]:
        dst = self.screen if surface is None else surface
        lower_idx = max(0, int(tier_idx) - 1)
        icon = self._tier_icon_surface(lower_idx)
        if icon is not None:
            iw, ih = 38, 38
            icon_s = pygame.transform.smoothscale(icon, (iw, ih))
            dst.blit(icon_s, (x, y))
            return iw, ih
        pygame.draw.circle(dst, _tier_color(lower_idx), (x + 10, y + 10), 10)
        return 20, 20

    def _card_cache_key(self, card: CardState) -> str:
        try:
            return json.dumps(card.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except Exception:
            return f"{card.id}|{card.name}|{card.type}|{id(card)}"

    def _card_surface(self, card: CardState) -> Optional[pygame.Surface]:
        key = self._card_cache_key(card)
        cached = self.card_surface_cache.get(key)
        if cached is not None:
            return cached
        if self.enh_engine is None:
            return None
        try:
            pil_img = card.render_visual(self.enh_engine)
            if pil_img.mode != "RGBA":
                pil_img = pil_img.convert("RGBA")
            surface = pygame.image.fromstring(pil_img.tobytes(), pil_img.size, pil_img.mode).convert_alpha()
            self.card_surface_cache[key] = surface
            return surface
        except Exception:
            return None

    def _draw_card_visual(
        self,
        card: CardState,
        rect: pygame.Rect,
        draw_bg: bool = True,
        alpha: int = 255,
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        dst = self.screen if surface is None else surface
        surf = self._card_surface(card)
        if surf is None:
            self._draw_card_background(rect, card.type, surface=dst)
            return

        key = self._card_cache_key(card)
        skey = (key, rect.w, rect.h)
        scaled = self.card_scaled_cache.get(skey)
        if scaled is None:
            sw, sh = surf.get_size()
            if sw <= 0 or sh <= 0:
                self._draw_card_background(rect, card.type, surface=dst)
                return
            scale = min(rect.w / sw, rect.h / sh)
            tw = max(1, int(sw * scale))
            th = max(1, int(sh * scale))
            scaled = pygame.transform.smoothscale(surf, (tw, th))
            self.card_scaled_cache[skey] = scaled

        a = max(0, min(255, int(alpha)))
        if draw_bg:
            bg = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            bg_alpha = int(140 * (a / 255.0)) if a < 255 else 140
            bg.fill((10, 12, 18, bg_alpha))
            dst.blit(bg, rect.topleft)
        draw_rect = scaled.get_rect(center=rect.center)
        if a >= 255:
            dst.blit(scaled, draw_rect.topleft)
        elif a > 0:
            draw_surf = scaled.copy()
            draw_surf.set_alpha(a)
            dst.blit(draw_surf, draw_rect.topleft)

    def _draw_card_visual_alpha(
        self,
        card: CardState,
        rect: pygame.Rect,
        alpha: int,
        surface: Optional[pygame.Surface] = None,
    ) -> None:
        dst = self.screen if surface is None else surface
        a = max(0, min(255, int(alpha)))
        if a <= 0:
            return
        surf = self._card_surface(card)
        if surf is None:
            bg = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            bg.fill((80, 90, 110, int(90 * (a / 255.0))))
            dst.blit(bg, rect.topleft)
            return

        key = self._card_cache_key(card)
        skey = (key, rect.w, rect.h)
        scaled = self.card_scaled_cache.get(skey)
        if scaled is None:
            sw, sh = surf.get_size()
            if sw <= 0 or sh <= 0:
                return
            scale = min(rect.w / sw, rect.h / sh)
            tw = max(1, int(sw * scale))
            th = max(1, int(sh * scale))
            scaled = pygame.transform.smoothscale(surf, (tw, th))
            self.card_scaled_cache[skey] = scaled

        bg = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        bg.fill((10, 12, 18, int(140 * (a / 255.0))))
        dst.blit(bg, rect.topleft)

        draw_surf = scaled.copy()
        draw_surf.set_alpha(a)
        draw_rect = draw_surf.get_rect(center=rect.center)
        dst.blit(draw_surf, draw_rect.topleft)

    def _spawn_card_use_animation(self, card: CardState, rect: pygame.Rect) -> None:
        self.card_use_anims.append(
            {
                "card": card,
                "rect": rect.copy(),
                "t": 0.0,
            }
        )

    def _enemy_slots(self) -> List[Tuple[Enemy, pygame.Rect, int]]:
        slots: List[Tuple[Enemy, pygame.Rect, int]] = []
        _, right_zone, y_center = self._battlefield_bounds()
        alive_rows: List[List[Enemy]] = []
        for row in self.enemy_rows:
            alive_row = [e for e in row if e.is_alive]
            if alive_row:
                alive_rows.append(alive_row)

        if not alive_rows:
            return slots

        row_count = len(alive_rows)
        for pos, alive_row in enumerate(alive_rows):
            x = int(right_zone.x + ((pos + 0.5) * right_zone.w / row_count))
            spacing = 160
            if len(alive_row) > 1:
                spacing = min(220, max(160, int((right_zone.h - 120) / len(alive_row))))
            y0 = y_center - spacing * (len(alive_row) - 1) // 2
            for j, e in enumerate(alive_row):
                y = y0 + j * spacing
                rect = pygame.Rect(x - 44, y - 44, 88, 88)
                # 세 번째 값은 "현재 압축된 거리(열)"이다.
                slots.append((e, rect, pos + 1))
        return slots

    def _enemy_rect_for(self, target: Enemy) -> Optional[pygame.Rect]:
        for enemy, rect, _ in self._enemy_slots():
            if enemy is target:
                return rect.copy()
        return None

    def _spawn_enemy_remove_effect(self, target: Enemy, rect: Optional[pygame.Rect]) -> None:
        if rect is None:
            return
        self.enemy_remove_effects.append(
            {
                "start_ms": float(pygame.time.get_ticks()),
                "duration_ms": float(ENEMY_REMOVE_EFFECT_MS),
                "cx": float(rect.centerx),
                "cy": float(rect.centery),
                "size": float(max(rect.w, rect.h)),
                "kind": self._enemy_kind(target),
                "phase": float(self.rng.random() * 6.283185307),
            }
        )

    def _draw_triangle(self, center: Tuple[int, int], size: int, color: Tuple[int, int, int]) -> None:
        cx, cy = center
        pts = [(cx, cy - size), (cx - size, cy + size), (cx + size, cy + size)]
        pygame.draw.polygon(self.screen, color, pts)

    def _draw_rect_x(self, rect: pygame.Rect, color: Tuple[int, int, int]) -> None:
        cx, cy = rect.center
        bar_len = 12
        bar_th = 3
        base = pygame.Surface((bar_len, bar_th), pygame.SRCALPHA)
        pygame.draw.rect(base, color, (0, 0, bar_len, bar_th), border_radius=1)
        for ang in (45, -45):
            rot = pygame.transform.rotate(base, ang)
            rr = rot.get_rect(center=(cx, cy))
            self.screen.blit(rot, rr.topleft)


    def _prepare_attack(self, card: CardState) -> None:
        eff = card.effects
        attack_range = int(card.stats.get("range", 1) or 1)
        if bool(eff.get("max_range", False)):
            attack_range = max(attack_range, 99)
        aoe = bool(eff.get("aoe_all_enemies", False))
        ignore_defense = bool(eff.get("ignore_defense", False))
        splash_other_ratio = max(0.0, float(eff.get("splash_other_ratio", 0.0) or 0.0))
        hit_count = 2 if bool(eff.get("double_hit", False)) else 1

        attack_power = self.player.attack.power * (1.0 + self.rt.frenzy_ratio)
        if self.rt.next_attack_bonus_ratio > 0:
            before = card.compute_attack_damage(attack_power)
            attack_power *= 1.0 + self.rt.next_attack_bonus_ratio
            after = card.compute_attack_damage(attack_power)
            self.log(
                f"다음 공격 보너스 +{self.rt.next_attack_bonus_ratio*100:.1f}% "
                f"({before:.1f} -> {after:.1f})"
            )
            self.rt.next_attack_bonus_ratio = 0.0

        per_hit = card.compute_attack_damage(attack_power)
        if per_hit <= 0:
            self.log(f"{card.name}: 피해량이 0입니다.")
            self._finish_card_action(card)
            return

        if aoe:
            for hit in range(1, hit_count + 1):
                in_range = self._in_range_enemies(attack_range)
                if not in_range:
                    break
                for target in list(in_range):
                    self._apply_attack_hit(
                        card=card,
                        target=target,
                        per_hit=per_hit,
                        hit_idx=hit,
                        hit_count=hit_count,
                        ignore_defense=ignore_defense,
                        splash_other_ratio=0.0,
                    )
                if self._check_end():
                    return
            self._finish_card_action(card)
            return

        in_range = self._in_range_enemies(attack_range)
        if not in_range:
            self.log(f"{card.name}: 사정거리({attack_range}) 안에 적이 없습니다.")
            self._finish_card_action(card)
            return

        self.pending_attack = PendingAttack(
            card=card,
            hit_count=hit_count,
            hit_index=1,
            per_hit=per_hit,
            attack_range=attack_range,
            ignore_defense=ignore_defense,
            splash_other_ratio=splash_other_ratio,
        )
        self.log(f"대상 선택: {card.name} ({self.pending_attack.hit_index}/{self.pending_attack.hit_count})")


    def _resolve_pending_attack_target(self, target: Enemy) -> bool:
        if self.pending_attack is None:
            return False
        p = self.pending_attack
        self._apply_attack_hit(
            card=p.card,
            target=target,
            per_hit=p.per_hit,
            hit_idx=p.hit_index,
            hit_count=p.hit_count,
            ignore_defense=p.ignore_defense,
            splash_other_ratio=p.splash_other_ratio,
        )
        if self._check_end():
            return True

        p.hit_index += 1
        if p.hit_index > p.hit_count:
            finished_card = p.card
            self.pending_attack = None
            self._finish_card_action(finished_card)
            return True

        if not self._in_range_enemies(p.attack_range):
            self.log("사정거리 안에 대상이 없어 연타가 종료되었습니다.")
            finished_card = p.card
            self.pending_attack = None
            self._finish_card_action(finished_card)
            return True

        self.log(f"대상 선택: {p.card.name} ({p.hit_index}/{p.hit_count})")
        return True

    def _try_target_click(self, pos: Tuple[int, int]) -> bool:
        if self.pending_attack is None:
            return False
        valid = set(self._in_range_enemies(self.pending_attack.attack_range))
        clicked_enemy: Optional[Enemy] = None
        for enemy, rect, _ in self._enemy_slots():
            if enemy in valid and rect.collidepoint(pos):
                clicked_enemy = enemy
                break
        if clicked_enemy is None:
            return False
        return self._resolve_pending_attack_target(clicked_enemy)

    def _cancel_pending_attack(self) -> None:
        if self.pending_attack is None:
            return
        card = self.pending_attack.card
        self.pending_attack = None
        self.rt.hand.append(card)
        self.selected_card_index = None
        self.log("카드 선택 취소")


    def _finish_card_action(self, card: CardState) -> None:
        self.rt.discard.append(card)
        self.actions_left -= 1
        if self.actions_left <= 0 and self.phase == "Player":
            self._end_player_turn()


    def _render(self) -> None:
        self.screen.fill(BG)
        if self.mode == "enhance":
            self._update_enhance_choice_animation()
            if self.mode == "enhance":
                self._draw_enhancement_screen()
                return
        self._draw_top_panel()
        self._draw_units()
        self._draw_cards()
        self._draw_logs()
        self._draw_overlay()

    def _draw_enhancement_screen(self) -> None:
        pygame.draw.rect(self.screen, PANEL, (0, 0, self.width, 92))
        pygame.draw.line(self.screen, BORDER, (0, 92), (self.width, 92), 2)

        title_base = f"[{self.enh_roll_index}/{self.enh_total_rolls}] 강화 선택"
        title_surface = self.enh_heading_font.render(title_base, True, TEXT)
        self.screen.blit(title_surface, (18, 18))
        forced_idx = self._enh_forced_tier_index()
        if forced_idx is not None:
            forced_text = f" - {TIERS_NAME[Tier(forced_idx)]} 확정"
            self.screen.blit(
                self.enh_heading_font.render(forced_text, True, _tier_color(forced_idx)),
                (18 + title_surface.get_width(), 18),
            )
        self.screen.blit(
            self.enh_heading_small.render("카드를 클릭해서 선택 | A: 남은 횟수 자동 | T: 천장 패널 | 강화 로그 버튼", True, MUTED),
            (18, 52),
        )

        choice_rects = self._enhance_choice_rects()
        if len(self.enh_choice_hover_anim) != len(choice_rects):
            old = self.enh_choice_hover_anim[:]
            self.enh_choice_hover_anim = [old[i] if i < len(old) else 0.0 for i in range(len(choice_rects))]
        hovered_idx = self._enhance_hovered_choice_index(choice_rects)
        for i in range(len(choice_rects)):
            target = 1.0 if hovered_idx == i else 0.0
            self.enh_choice_hover_anim[i] += (target - self.enh_choice_hover_anim[i]) * 0.24
            if abs(target - self.enh_choice_hover_anim[i]) < 0.002:
                self.enh_choice_hover_anim[i] = target

        now_ms = float(pygame.time.get_ticks())
        intro_elapsed = max(0.0, now_ms - float(self.enh_choice_intro_start_ms))
        intro_t = max(0.0, min(1.0, intro_elapsed / ENH_CHOICE_INTRO_MS))
        intro_ease = 1.0 - ((1.0 - intro_t) ** 3)

        selected_idx: Optional[int] = None
        select_ease = 0.0
        if self.enh_choice_select_anim is not None:
            selected_idx = int(self.enh_choice_select_anim.get("selected_index", -1))
            sel_start = float(self.enh_choice_select_anim.get("start_ms", now_ms))
            sel_dur = max(1.0, float(self.enh_choice_select_anim.get("duration_ms", ENH_CHOICE_SELECT_MS)))
            sel_t = max(0.0, min(1.0, (now_ms - sel_start) / sel_dur))
            select_ease = 1.0 - ((1.0 - sel_t) ** 3)

        for i, (plan, rect) in enumerate(zip(self.enh_choices, choice_rects), start=1):
            hover_t = max(0.0, min(1.0, self.enh_choice_hover_anim[i - 1] if i - 1 < len(self.enh_choice_hover_anim) else 0.0))
            panel_alpha = int(255 * intro_ease)
            y_offset = int((1.0 - intro_ease) * 58)
            if selected_idx is not None:
                if (i - 1) == selected_idx:
                    y_offset -= int(86 * select_ease)
                    panel_alpha = 255
                    hover_t = max(hover_t, 0.55)
                else:
                    panel_alpha = int(panel_alpha * (1.0 - select_ease))

            if panel_alpha <= 0:
                continue

            tile = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            local_rect = tile.get_rect()
            self._draw_enhancement_choice_panel(tile, plan, local_rect, i, hover_t)
            if panel_alpha < 255:
                tile.set_alpha(panel_alpha)
            draw_rect = rect.move(0, y_offset)
            self.screen.blit(tile, draw_rect.topleft)

        if self.enh_choices and selected_idx is None:
            skip_rect = self._enh_skip_rect()
            hov = skip_rect.collidepoint(pygame.mouse.get_pos())
            pygame.draw.rect(self.screen, (70, 92, 74) if hov else (48, 62, 52), skip_rect, border_radius=8)
            pygame.draw.rect(self.screen, (150, 200, 160), skip_rect, 2, border_radius=8)
            skip_txt = self.font.render("넘기기 (HP 15% 회복)", True, (225, 240, 228))
            self.screen.blit(skip_txt, skip_txt.get_rect(center=skip_rect.center))

        log_panel = self._enh_log_collapsed_rect()
        pygame.draw.rect(self.screen, PANEL, log_panel, border_radius=10)
        pygame.draw.rect(self.screen, BORDER, log_panel, width=2, border_radius=10)
        self.screen.blit(self.tiny.render("강화 로그", True, TEXT), (log_panel.x + 20, log_panel.y + 8))

        if self.enh_log_expanded:
            overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            overlay.fill((8, 10, 14, 170))
            self.screen.blit(overlay, (0, 0))

            panel = self._enh_log_expanded_rect()
            pygame.draw.rect(self.screen, PANEL, panel, border_radius=12)
            pygame.draw.rect(self.screen, BORDER, panel, width=2, border_radius=12)
            self.screen.blit(self.font.render("강화 로그 전체", True, TEXT), (panel.x + 14, panel.y + 10))

            close_rect = pygame.Rect(panel.right - 92, panel.y + 10, 76, 28)
            pygame.draw.rect(self.screen, (56, 64, 84), close_rect, border_radius=8)
            pygame.draw.rect(self.screen, BORDER, close_rect, width=1, border_radius=8)
            self.screen.blit(self.tiny.render("닫기", True, TEXT), (close_rect.x + 26, close_rect.y + 7))

            content = pygame.Rect(panel.x + 14, panel.y + 66, panel.w - 28, panel.h - 80)
            pygame.draw.rect(self.screen, (22, 28, 39), content, border_radius=8)
            pygame.draw.rect(self.screen, BORDER, content, width=1, border_radius=8)
            line_h = self.tiny.get_linesize() + 4
            self.enh_log_lines_per_page = max(1, content.h // line_h)
            self._clamp_enh_log_scroll()
            start = self.enh_log_scroll
            end = min(len(self.enh_logs), start + self.enh_log_lines_per_page)

            yy = content.y
            for line in self.enh_logs[start:end]:
                self.screen.blit(self.tiny.render(line, True, MUTED), (content.x, yy))
                yy += line_h

            if len(self.enh_logs) > self.enh_log_lines_per_page:
                pos_txt = f"{start + 1}-{end} / {len(self.enh_logs)}"
                self.screen.blit(self.tiny.render(pos_txt, True, MUTED), (panel.right - 150, panel.bottom - 22))

        if self.enh_show_pity and self.enh_gacha is not None:
            pity_w = 328
            pity_h = 198
            pity = pygame.Rect(self.width - pity_w - 24, 104, pity_w, pity_h)
            pygame.draw.rect(self.screen, PANEL, pity, border_radius=10)
            pygame.draw.rect(self.screen, BORDER, pity, width=2, border_radius=10)
            self.screen.blit(self.small.render("티어별 남은 천장", True, TEXT), (pity.x + 10, pity.y + 8))
            probs = self.enh_gacha._adjusted_probs()
            py = pity.y + 36
            for idx in range(len(Tier) - 1, 0, -1):
                cap = int(self.enh_gacha.caps[idx]) if idx < len(self.enh_gacha.caps) else 0
                fail = int(self.enh_gacha.fail_counts[idx]) if idx < len(self.enh_gacha.fail_counts) else 0
                if cap <= 0:
                    remain_text = "천장 없음"
                else:
                    remain = max(0, cap - fail)
                    remain_text = "확정 상태" if remain == 0 else f"{remain}회 남음"
                prob_text = f"{(probs[idx] * 100.0):.3f}%"
                txt = f"{TIERS_NAME[Tier(idx)]}: {remain_text} | {prob_text}"
                self.screen.blit(self.tiny.render(txt, True, _tier_color(idx)), (pity.x + 10, py))
                py += 24

    def _draw_top_panel(self) -> None:
        pygame.draw.rect(self.screen, PANEL, (0, 0, self.width, 78))
        pygame.draw.line(self.screen, BORDER, (0, 78), (self.width, 78), 2)

        head = (
            f"턴 {self.turn} | 단계: {'플레이어' if self.phase == 'player' else ('적' if self.phase == 'enemy' else '종료')} "
            f"| 남은 행동 {self.actions_left}"
        )
        self.screen.blit(self.font.render(head, True, TEXT), (18, 18))

        base_armor, bonus_armor = self._player_armor_parts()
        status_segments: List[Tuple[str, Tuple[int, int, int]]] = [
            (f"HP {self.player.hp:.1f}/{self.player.max_hp:.1f}", MUTED),
            (" | ", MUTED),
            (f"갑옷 {base_armor:.1f}", MUTED),
        ]
        if bonus_armor > 0:
            status_segments.append((f" (+{bonus_armor:.1f})", TEMP_BUFF))
        status_segments.extend(
            [
                (" | ", MUTED),
                (f"보호막 {self.player.state.shield:.1f}", MUTED),
                (" | ", MUTED),
                (f"덱 {len(self.rt.deck)} / 버림 {len(self.rt.discard)} / 손패 {len(self.rt.hand)}", MUTED),
            ]
        )
        self._draw_inline_segments(18, 46, status_segments, self.small)

        btn_color = (56, 86, 126) if self.phase == "Player" and not self.game_over else (76, 76, 86)
        pygame.draw.rect(self.screen, btn_color, self.end_button_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, self.end_button_rect, width=2, border_radius=8)
        self.screen.blit(self.small.render("턴 종료 (Space)", True, TEXT), (self.end_button_rect.x + 15, self.end_button_rect.y + 14))

    def _draw_units(self) -> None:
        left_zone, right_zone, y_center = self._battlefield_bounds()
        player_center = (left_zone.centerx, y_center)
        player_override = self.unit_visual_overrides.get(str(self.player.unit_id), {})
        selected = self._get_selected_unit()
        selected_kind = selected[0] if selected is not None else None
        selected_unit = selected[1] if selected is not None else None
        if selected_kind == "Player" and selected_unit is self.player and self.player.is_alive:
            pygame.draw.circle(self.screen, (255, 224, 120), player_center, 68, width=5)
        player_rect = pygame.Rect(0, 0, 108, 108)
        player_rect.center = player_center
        player_rect.move_ip(
            int(round(float(player_override.get("dx", 0.0) or 0.0))),
            int(round(float(player_override.get("dy", 0.0) or 0.0))),
        )
        player_frozen_turns = int(max(0, self.player.state.frozen_turns))
        if player_frozen_turns > 0:
            self._draw_freeze_effect_back(player_rect)
        player_img = self._scaled_unit_image(self.player_unit_key, (player_rect.w, player_rect.h))
        if player_img is not None:
            self.screen.blit(player_img, player_rect.topleft)
        else:
            pygame.draw.circle(self.screen, PLAYER_COLOR, player_rect.center, 54)
        if player_frozen_turns > 0:
            self._draw_freeze_effect_front(player_rect)
        if float(player_override.get("flash_alpha", 0.0) or 0.0) > 0.0:
            fr, fg, fb = player_override.get("flash_color", (255, 92, 92))
            fa = int(max(0.0, min(255.0, float(player_override.get("flash_alpha", 0.0) or 0.0))))
            flash = pygame.Surface((player_rect.w, player_rect.h), pygame.SRCALPHA)
            flash.fill((int(fr), int(fg), int(fb), fa))
            self.screen.blit(flash, player_rect.topleft, special_flags=pygame.BLEND_RGBA_ADD)
        self.screen.blit(self.small.render("플레이어", True, TEXT), (player_center[0] - 34, player_center[1] + 70))

        hp_ratio = max(0.0, min(1.0, self.player.hp / self.player.max_hp))
        hp_w = 220
        hp_rect = pygame.Rect(player_center[0] - hp_w // 2, player_center[1] + 96, hp_w, 18)
        pygame.draw.rect(self.screen, (70, 36, 42), hp_rect, border_radius=6)
        pygame.draw.rect(self.screen, GREEN, (hp_rect.x, hp_rect.y, int(hp_w * hp_ratio), hp_rect.h), border_radius=6)
        hp_text = f"{self.player.hp:.1f}/{self.player.max_hp:.1f}"
        hp_text_surf = self.tiny.render(hp_text, True, (255, 255, 255))
        hp_text_rect = hp_text_surf.get_rect(center=hp_rect.center)
        self.screen.blit(hp_text_surf, hp_text_rect.topleft)

        player_shield = max(0.0, float(self.player.state.shield))
        if player_shield > 0.0:
            shield_ratio = max(0.0, min(1.0, player_shield / max(1.0, self.player.max_hp)))
            shield_rect = pygame.Rect(hp_rect.x, hp_rect.bottom + 8, hp_rect.w, 12)
            pygame.draw.rect(self.screen, (70, 74, 84), shield_rect, border_radius=6)
            pygame.draw.rect(
                self.screen,
                (126, 132, 146),
                (shield_rect.x, shield_rect.y, int(shield_rect.w * shield_ratio), shield_rect.h),
                border_radius=6,
            )
            shield_text = f"보호막 {player_shield:.1f}"
            shield_text_surf = self.tiny.render(shield_text, True, (255, 255, 255))
            shield_text_rect = shield_text_surf.get_rect(center=shield_rect.center)
            self.screen.blit(shield_text_surf, shield_text_rect.topleft)

        pending_targets = set()
        if self.pending_attack is not None:
            pending_targets = set(self._in_range_enemies(self.pending_attack.attack_range))
        elif (
            self.selected_card_index is not None
            and 0 <= self.selected_card_index < len(self.rt.hand)
            and self.rt.hand[self.selected_card_index].type == "attack"
        ):
            selected_card = self.rt.hand[self.selected_card_index]
            attack_range = int(selected_card.stats.get("range", 1) or 1)
            if bool(selected_card.effects.get("max_range", False)):
                attack_range = max(attack_range, 99)
            pending_targets = set(self._in_range_enemies(attack_range))

        enemy_slots = self._enemy_slots()
        row_rects: Dict[int, List[pygame.Rect]] = {}
        for _, rect, row_idx in enemy_slots:
            row_rects.setdefault(row_idx, []).append(rect)

        row_label_y = right_zone.y + 8
        for row_idx, rects in row_rects.items():
            center_x = int(sum(r.centerx for r in rects) / len(rects))
            row_text = f"열 {row_idx}"
            txt = self.tiny.render(row_text, True, MUTED)
            self.screen.blit(txt, (center_x - txt.get_width() // 2, row_label_y))

        for enemy, rect, _row_idx in enemy_slots:
            ov = self.unit_visual_overrides.get(str(enemy.unit_id), {})
            if ov:
                rect = rect.copy()
                rect.move_ip(
                    int(round(float(ov.get("dx", 0.0) or 0.0))),
                    int(round(float(ov.get("dy", 0.0) or 0.0))),
                )
            frozen_turns = int(max(0, enemy.state.frozen_turns))
            enemy_kind = self._enemy_kind(enemy)
            if frozen_turns > 0:
                self._draw_freeze_effect_back(rect)
            enemy_img = self._scaled_unit_image(enemy_kind, (rect.w, rect.h))
            if enemy_img is not None:
                self.screen.blit(enemy_img, rect.topleft)
            else:
                base_color = (120, 210, 255) if frozen_turns > 0 else ENEMY_COLOR
                self._draw_triangle(rect.center, 34, base_color)
            if frozen_turns > 0:
                self._draw_freeze_effect_front(rect)
            if float(ov.get("flash_alpha", 0.0) or 0.0) > 0.0:
                fr, fg, fb = ov.get("flash_color", (255, 92, 92))
                fa = int(max(0.0, min(255.0, float(ov.get("flash_alpha", 0.0) or 0.0))))
                flash = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                flash.fill((int(fr), int(fg), int(fb), fa))
                self.screen.blit(flash, rect.topleft, special_flags=pygame.BLEND_RGBA_ADD)
            pygame.draw.rect(self.screen, BORDER, rect, width=2, border_radius=6)
            intent = self._boss_intent_text(enemy)
            if intent:
                itxt = self.font.render(intent, True, (255, 120, 96))
                self.screen.blit(itxt, itxt.get_rect(midbottom=(rect.centerx, rect.top - 4)))
            if selected_kind == "enemy" and selected_unit is enemy:
                sel = rect.inflate(14, 14)
                pygame.draw.rect(self.screen, (255, 224, 120), sel, width=4, border_radius=9)
            if enemy in pending_targets:
                hl = rect.inflate(10, 10)
                pygame.draw.rect(self.screen, ENEMY_HL, hl, width=3, border_radius=8)

            name_y = rect.bottom + 6
            name_surf = self.tiny.render(enemy.name, True, TEXT)
            self.screen.blit(name_surf, (rect.centerx - name_surf.get_width() // 2, name_y))

            e_hp_ratio = max(0.0, min(1.0, enemy.hp / enemy.max_hp))
            e_bar = pygame.Rect(rect.x - 4, name_y + 20, 96, 8)
            pygame.draw.rect(self.screen, (70, 36, 42), e_bar, border_radius=4)
            hp_w = int(e_bar.w * e_hp_ratio)
            pygame.draw.rect(self.screen, RED, (e_bar.x, e_bar.y, hp_w, e_bar.h), border_radius=4)

            bleed_turns = int(max(0, enemy.state.tags.get("bleed_turns", 0)))
            bleed_dmg = float(max(0.0, enemy.state.tags.get("bleed_damage", 0.0)))
            if bleed_turns > 0 and bleed_dmg > 0 and hp_w > 0:
                # 다음 턴 종료 시 출혈로 잃을 예상 체력을 현재 체력바 위에 별도 색으로 표시
                bleed_loss = max(0.0, min(enemy.hp, bleed_dmg))
                loss_w = int(e_bar.w * (bleed_loss / max(1.0, enemy.max_hp)))
                if loss_w > 0:
                    loss_w = min(loss_w, hp_w)
                    loss_x = e_bar.x + hp_w - loss_w
                    pygame.draw.rect(
                        self.screen,
                        (182, 82, 112),
                        (loss_x, e_bar.y, loss_w, e_bar.h),
                        border_radius=4,
                    )

            hp_num = f"{enemy.hp:.0f}/{enemy.max_hp:.0f}"
            hp_num_surf = self.tiny.render(hp_num, True, TEXT)
            self.screen.blit(hp_num_surf, (rect.centerx - hp_num_surf.get_width() // 2, e_bar.bottom + 2))

            status_y = e_bar.bottom + 20

            shield_now = max(0.0, float(enemy.state.shield))
            if shield_now > 0.0:
                s_ratio = max(0.0, min(1.0, shield_now / max(1.0, enemy.max_hp)))
                s_bar = pygame.Rect(e_bar.x, status_y, e_bar.w, 7)
                pygame.draw.rect(self.screen, (24, 44, 66), s_bar, border_radius=4)
                pygame.draw.rect(self.screen, (122, 214, 255), (s_bar.x, s_bar.y, int(s_bar.w * s_ratio), s_bar.h), border_radius=4)
                self.screen.blit(self.tiny.render(f"보호막 {shield_now:.1f}", True, MUTED), (s_bar.x, s_bar.y + 9))
                status_y += 24

            chip_x = e_bar.x
            if bleed_turns > 0:
                bcx = chip_x + 7
                bcy = status_y + 8
                pygame.draw.circle(self.screen, (220, 72, 72), (bcx, bcy), 8)
                bleed_num = self.tiny.render(str(bleed_turns), True, (255, 255, 255))
                bleed_num_rect = bleed_num.get_rect(center=(bcx, bcy))
                self.screen.blit(bleed_num, bleed_num_rect.topleft)
                chip_x += 22

            if frozen_turns > 0:
                freeze_txt = f"{frozen_turns}"
                freeze_w = max(56, self.tiny.size(freeze_txt)[0] + 10)
                freeze_rect = pygame.Rect(chip_x, status_y, freeze_w, 16)
                pygame.draw.rect(self.screen, (98, 188, 255), freeze_rect, border_radius=5)
                self.screen.blit(self.tiny.render(freeze_txt, True, (255, 255, 255)), (freeze_rect.x + 5, freeze_rect.y + 1))

        # 19번 칸 제거 연출과 동일한 톤: 좌우 흔들림 + 페이드 + 붉은 틴트
        now_ms = float(pygame.time.get_ticks())
        alive_remove_fx: List[Dict[str, Any]] = []
        for fx in self.enemy_remove_effects:
            duration = max(1.0, float(fx.get("duration_ms", ENEMY_REMOVE_EFFECT_MS)))
            elapsed = now_ms - float(fx.get("start_ms", now_ms))
            if elapsed < 0.0 or elapsed > duration:
                continue
            alive_remove_fx.append(fx)

            p = max(0.0, min(1.0, elapsed / duration))
            alpha = int(255 * (1.0 - p))
            size = max(24, int(float(fx.get("size", 88.0))))
            cx = float(fx.get("cx", 0.0))
            cy = float(fx.get("cy", 0.0))
            phase = float(fx.get("phase", 0.0))
            shake_x = math.sin((now_ms * 0.06) + phase) * (8.0 * (1.0 - p))

            draw_rect = pygame.Rect(0, 0, size, size)
            draw_rect.center = (int(round(cx + shake_x)), int(round(cy)))

            enemy_kind = str(fx.get("kind", "Wolf"))
            enemy_img = self._scaled_unit_image(enemy_kind, (draw_rect.w, draw_rect.h))
            if enemy_img is not None:
                tmp = enemy_img.copy()
                # 이미지에 붉은 기운을 얹어 "처치" 느낌을 만든다.
                tint_p = 0.30 + (0.70 * p)
                add = pygame.Surface((draw_rect.w, draw_rect.h), pygame.SRCALPHA)
                add.fill((int(92 * tint_p), int(26 * tint_p), int(18 * tint_p), 0))
                tmp.blit(add, (0, 0), special_flags=pygame.BLEND_RGBA_ADD)
                sub = pygame.Surface((draw_rect.w, draw_rect.h), pygame.SRCALPHA)
                sub.fill((0, int(28 * tint_p), int(46 * tint_p), 0))
                tmp.blit(sub, (0, 0), special_flags=pygame.BLEND_RGBA_SUB)
                tmp.set_alpha(alpha)
                self.screen.blit(tmp, draw_rect.topleft)
            else:
                ghost = pygame.Surface((draw_rect.w, draw_rect.h), pygame.SRCALPHA)
                pygame.draw.rect(ghost, (255, 122, 122, alpha), ghost.get_rect(), border_radius=8)
                self.screen.blit(ghost, draw_rect.topleft)

        self.enemy_remove_effects = alive_remove_fx

    def _draw_cards(self) -> None:
        base_rects = self._display_card_rects()
        n = len(base_rects)
        if len(self.card_hover_anim) != n:
            old = self.card_hover_anim[:]
            self.card_hover_anim = [old[i] if i < len(old) else 0.0 for i in range(n)]

        hovered_idx = self._hovered_card_index()
        for i in range(n):
            target = 1.0 if hovered_idx == i else 0.0
            # ease-out: 초반 빠르게, 후반 천천히 수렴
            self.card_hover_anim[i] += (target - self.card_hover_anim[i]) * 0.28
            if abs(target - self.card_hover_anim[i]) < 0.002:
                self.card_hover_anim[i] = target

        rects: List[pygame.Rect] = []
        for i, r in enumerate(base_rects):
            t = max(0.0, min(1.0, self.card_hover_anim[i]))
            scale = 1.0 + 0.12 * t
            w = max(1, int(r.w * scale))
            h = max(1, int(r.h * scale))
            ar = pygame.Rect(0, 0, w, h)
            ar.center = r.center
            ar.y -= int(10 * t)
            rects.append(ar)

        selected_idx = self.selected_card_index
        drag_idx = self.drag_card_index if self.drag_card_index is not None and 0 <= self.drag_card_index < len(rects) else None
        drag_promoted_idx = drag_idx if (drag_idx is not None and self.drag_card_moved) else None
        cancel_rect = self._selected_card_cancel_rect(rects)
        draw_order = [i for i in range(len(rects)) if i != hovered_idx and i != drag_idx]
        if hovered_idx is not None and hovered_idx != drag_idx and 0 <= hovered_idx < len(rects):
            draw_order.append(hovered_idx)

        for i in draw_order:
            rect = rects[i]
            card = self.rt.hand[i]
            if selected_idx == i:
                glow = rect.inflate(14, 14)
                pygame.draw.rect(self.screen, (255, 225, 120), glow, width=3, border_radius=14)
            self._draw_card_visual(card, rect)
            pygame.draw.rect(self.screen, BORDER, rect, width=2, border_radius=10)

            badge = pygame.Rect(rect.x + 8, rect.y + 8, 30, 22)
            pygame.draw.rect(self.screen, (12, 16, 24), badge, border_radius=6)
            pygame.draw.rect(self.screen, BORDER, badge, width=1, border_radius=6)
            self.screen.blit(self.tiny.render(str(i + 1), True, TEXT), (badge.x + 10, badge.y + 4))

        drag_rect: Optional[pygame.Rect] = None
        preview_rect: Optional[pygame.Rect] = None
        if drag_idx is not None and (not self.drag_card_moved) and 0 <= drag_idx < len(self.rt.hand):
            card = self.rt.hand[drag_idx]
            preview_rect = rects[drag_idx].copy()
            up_shift = max(0, self.drag_card_start_pos[1] - self.drag_card_mouse_pos[1])
            preview_rect.y -= min(DRAG_PREVIEW_MAX_LIFT_PX, int(up_shift))
            # 드래그 승격 전에는 원래 카드 형태로 위로만 따라오게 한다.
            self._draw_card_visual(card, preview_rect)
            pygame.draw.rect(self.screen, BORDER, preview_rect, width=2, border_radius=10)
            badge = pygame.Rect(preview_rect.x + 8, preview_rect.y + 8, 30, 22)
            pygame.draw.rect(self.screen, (12, 16, 24), badge, border_radius=6)
            pygame.draw.rect(self.screen, BORDER, badge, width=1, border_radius=6)
            self.screen.blit(self.tiny.render(str(drag_idx + 1), True, TEXT), (badge.x + 10, badge.y + 4))

        if drag_promoted_idx is not None and 0 <= drag_promoted_idx < len(self.rt.hand):
            base_drag_rect = rects[drag_promoted_idx]
            card = self.rt.hand[drag_promoted_idx]
            base_w = max(1, base_drag_rect.w)
            base_h = max(1, base_drag_rect.h)
            target_h = max(base_h, int(self.height * 0.5))
            aspect = base_w / float(base_h)
            target_w = int(round(target_h * aspect))
            max_w = max(120, self.width - 40)
            if target_w > max_w:
                target_w = max_w
                target_h = int(round(target_w / max(1e-6, aspect)))
            target_h = max(80, min(target_h, self.height - 80))
            target_w = max(60, target_w)

            drag_rect = pygame.Rect(0, 0, target_w, target_h)
            drag_rect.center = self.drag_card_mouse_pos

            drag_alpha = 255
            if card.type == "attack" and self.phase == "Player" and self.pending_attack is None:
                attack_range = int(card.stats.get("range", 1) or 1)
                if bool(card.effects.get("max_range", False)):
                    attack_range = max(attack_range, 99)
                valid_targets = set(self._in_range_enemies(attack_range))
                hovered_enemy = self._enemy_hit_at_pos(self.drag_card_mouse_pos, valid_targets)
                if hovered_enemy is not None:
                    drag_alpha = 168
                for enemy, rect, _ in self._enemy_slots():
                    if enemy not in valid_targets:
                        continue
                    guide = rect.inflate(18, 18)
                    pygame.draw.rect(self.screen, ENEMY_HL, guide, width=4, border_radius=10)
                    pygame.draw.circle(self.screen, (255, 247, 186), rect.center, 5)
            # 드래그 카드 모드는 기본 불투명, 타겟 호버 시에만 반투명.
            self._draw_card_visual(card, drag_rect, draw_bg=False, alpha=drag_alpha)
            # 드래그 중에는 적을 카드 위 레이어에 다시 그려 위치 확인을 쉽게 한다.
            if card.type == "attack" and self.phase == "Player" and self.pending_attack is None:
                hovered_enemy = self._enemy_hit_at_pos(self.drag_card_mouse_pos, None)
                for enemy, rect, _ in self._enemy_slots():
                    if not enemy.is_alive:
                        continue
                    ov = self.unit_visual_overrides.get(str(enemy.unit_id), {})
                    draw_rect = rect.copy()
                    draw_rect.move_ip(
                        int(round(float(ov.get("dx", 0.0) or 0.0))),
                        int(round(float(ov.get("dy", 0.0) or 0.0))),
                    )
                    enemy_kind = self._enemy_kind(enemy)
                    enemy_img = self._scaled_unit_image(enemy_kind, (draw_rect.w, draw_rect.h))
                    enemy_alpha = 255 if enemy is hovered_enemy else DRAG_ENEMY_OVERLAY_ALPHA
                    if enemy_img is not None:
                        enemy_draw = enemy_img.copy()
                        enemy_draw.set_alpha(enemy_alpha)
                        self.screen.blit(enemy_draw, draw_rect.topleft)
                    else:
                        ghost = pygame.Surface((draw_rect.w, draw_rect.h), pygame.SRCALPHA)
                        base_color = (120, 210, 255) if int(max(0, enemy.state.frozen_turns)) > 0 else ENEMY_COLOR
                        gcx, gcy = draw_rect.w // 2, draw_rect.h // 2
                        gsize = 34
                        gpts = [(gcx, gcy - gsize), (gcx - gsize, gcy + gsize), (gcx + gsize, gcy + gsize)]
                        pygame.draw.polygon(ghost, base_color, gpts)
                        ghost.set_alpha(enemy_alpha)
                        self.screen.blit(ghost, draw_rect.topleft)
                    # 테두리는 항상 완전 불투명.
                    pygame.draw.rect(self.screen, BORDER, draw_rect, width=2, border_radius=6)
        info_idx: Optional[int] = None
        info_rect: Optional[pygame.Rect] = None
        if drag_promoted_idx is not None and drag_rect is not None and 0 <= drag_promoted_idx < len(self.rt.hand):
            info_idx = drag_promoted_idx
            info_rect = drag_rect
        elif drag_idx is not None and preview_rect is not None and 0 <= drag_idx < len(self.rt.hand):
            info_idx = drag_idx
            info_rect = preview_rect
        elif hovered_idx is not None and 0 <= hovered_idx < len(self.rt.hand):
            info_idx = hovered_idx
            info_rect = rects[hovered_idx]
        elif selected_idx is not None and 0 <= selected_idx < len(self.rt.hand):
            info_idx = selected_idx
            info_rect = rects[selected_idx]

        if cancel_rect is not None and drag_promoted_idx is None:
            pygame.draw.rect(self.screen, (70, 32, 32), cancel_rect, border_radius=6)
            pygame.draw.rect(self.screen, (230, 130, 130), cancel_rect, width=1, border_radius=6)
            self._draw_rect_x(cancel_rect, (255, 255, 255))

        if info_idx is not None and info_rect is not None:
            self._draw_card_tooltip_above(self.rt.hand[info_idx], info_rect)

        # 카드 사용 시: 위로 올라가며 사라지는 애니메이션
        next_anims: List[Dict[str, Any]] = []
        for anim in self.card_use_anims:
            t = float(anim.get("t", 0.0))
            t += 0.10
            if t >= 1.0:
                continue
            p = max(0.0, min(1.0, t))
            ease = 1.0 - ((1.0 - p) * (1.0 - p))  # ease-out
            base: pygame.Rect = anim["rect"]
            scale = 1.0 + 0.10 * ease
            w = max(1, int(base.w * scale))
            h = max(1, int(base.h * scale))
            r = pygame.Rect(0, 0, w, h)
            r.centerx = base.centerx
            r.centery = base.centery - int(120 * ease)
            alpha = int(255 * (1.0 - p))
            self._draw_card_visual_alpha(anim["card"], r, alpha)
            anim["t"] = t
            next_anims.append(anim)
        self.card_use_anims = next_anims

    def _draw_card_tooltip_above(self, card: CardState, anchor_rect: pygame.Rect) -> None:
        detail_parts = [p.strip() for p in describe_card(card, self.player).split(" / ") if p.strip()]
        if not detail_parts:
            detail_parts = [describe_card(card, self.player)]

        lines = detail_parts[:4]
        line_h = 18
        title_h = 18
        content_h = max(1, len(lines)) * line_h
        panel_h = 8 + title_h + 6 + content_h + 8

        max_panel_w = min(620, self.width - 16)
        min_panel_w = 240
        text_w = self.tiny.size(card.name)[0]
        for part in lines:
            text_w = max(text_w, self.tiny.size(part)[0])
        panel_w = max(min_panel_w, min(max_panel_w, text_w + 24))

        panel_x = int(anchor_rect.centerx - (panel_w // 2))
        panel_x = max(8, min(self.width - panel_w - 8, panel_x))
        panel_y = int(anchor_rect.y - panel_h - 10)
        top_limit = 84
        if panel_y < top_limit:
            panel_y = min(self.height - panel_h - 8, anchor_rect.bottom + 10)
        panel = pygame.Rect(panel_x, panel_y, panel_w, panel_h)

        pygame.draw.rect(self.screen, PANEL, panel, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, panel, width=2, border_radius=8)
        self.screen.blit(
            self.tiny.render(card.name, True, _tier_color(_card_tier_index(card))),
            (panel.x + 10, panel.y + 8),
        )

        yy = panel.y + 8 + title_h + 6
        for part in lines:
            self._draw_wrapped(
                part,
                pygame.Rect(panel.x + 10, yy, panel.w - 18, 18),
                self.tiny,
                MUTED,
                max_lines=1,
            )
            yy += 18

    def _draw_logs(self) -> None:
        button = self._battle_log_button_rect()
        pygame.draw.rect(self.screen, PANEL, button, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, button, width=2, border_radius=8)
        self.screen.blit(self.tiny.render("전투 로그", True, TEXT), (button.x + 18, button.y + 9))

        if not self.battle_log_expanded:
            return

        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((8, 10, 14, 170))
        self.screen.blit(overlay, (0, 0))

        panel = self._battle_log_expanded_rect()
        pygame.draw.rect(self.screen, PANEL, panel, border_radius=12)
        pygame.draw.rect(self.screen, BORDER, panel, width=2, border_radius=12)
        self.screen.blit(self.font.render("전투 로그 전체", True, TEXT), (panel.x + 14, panel.y + 10))

        close_rect = pygame.Rect(panel.right - 92, panel.y + 10, 76, 28)
        pygame.draw.rect(self.screen, (56, 64, 84), close_rect, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, close_rect, width=1, border_radius=8)
        self.screen.blit(self.tiny.render("닫기", True, TEXT), (close_rect.x + 26, close_rect.y + 7))

        content = pygame.Rect(panel.x + 14, panel.y + 48, panel.w - 28, panel.h - 62)
        pygame.draw.rect(self.screen, (22, 28, 39), content, border_radius=8)
        pygame.draw.rect(self.screen, BORDER, content, width=1, border_radius=8)
        line_h = self.tiny.get_linesize() + 4
        self.battle_log_lines_per_page = max(1, content.h // line_h)
        self._clamp_battle_log_scroll()
        start = self.battle_log_scroll
        end = min(len(self.logs), start + self.battle_log_lines_per_page)

        yy = content.y
        for line in self.logs[start:end]:
            self.screen.blit(self.tiny.render(line, True, MUTED), (content.x, yy))
            yy += line_h

        if len(self.logs) > self.battle_log_lines_per_page:
            pos_txt = f"{start + 1}-{end} / {len(self.logs)}"
            self.screen.blit(self.tiny.render(pos_txt, True, MUTED), (panel.right - 160, panel.bottom - 22))

    def _draw_overlay(self) -> None:
        if self.pending_attack is not None:
            msg = f"공격 대상 선택: {self.pending_attack.card.name} ({self.pending_attack.hit_index}/{self.pending_attack.hit_count})"
            left_zone, right_zone, y_center = self._battlefield_bounds()
            mid_x = (left_zone.right + right_zone.left) // 2
            msg_surf = self.small.render(msg, True, ENEMY_HL)
            bg = pygame.Rect(0, 0, msg_surf.get_width() + 18, msg_surf.get_height() + 10)
            bg.center = (mid_x, y_center - 120)
            pygame.draw.rect(self.screen, (24, 30, 44), bg, border_radius=8)
            pygame.draw.rect(self.screen, BORDER, bg, width=1, border_radius=8)
            self.screen.blit(msg_surf, (bg.x + 9, bg.y + 5))

        self._draw_unit_tooltip()

        if self.game_over:
            if self.win and self._has_active_enemy_remove_effects():
                return
            box_w, box_h = 188, 56
            box = pygame.Rect(0, 0, box_w, box_h)
            box.center = (self.width // 2, self.height // 2 - 8)
            pygame.draw.rect(self.screen, (24, 30, 44), box, border_radius=10)
            pygame.draw.rect(self.screen, BORDER, box, width=2, border_radius=10)
            msg = self.small.render("전투 종료!", True, TEXT)
            self.screen.blit(msg, msg.get_rect(center=box.center))


def main() -> None:
    ui = CombatUI()
    ui.run()


def run_meet_combat(
    enemy_count: int,
    enemy_types: Optional[List[str]] = None,
    seed: Optional[int] = None,
    start_enhance_rolls: int = 10,
    initial_draw: float = 4.0,
    min_enhance_tier: int = 0,
    min_enhance_tier_rolls: int = 0,
    width: int = 1280,
    height: int = 800,
    player_profile: Optional[Dict[str, Any]] = None,
    unit_archetypes: Optional[Dict[str, Dict[str, Any]]] = None,
    template_state: Optional[List[Dict[str, Any]]] = None,
    template_state_out: Optional[List[Dict[str, Any]]] = None,
    player_state_out: Optional[Dict[str, Any]] = None,
    enhance_gacha_state: Optional[Dict[str, Any]] = None,
    enhance_gacha_state_out: Optional[Dict[str, Any]] = None,
) -> Optional[bool]:
    """Meet 전투를 1회 실행하고 결과를 반환한다.

    Returns:
        True: 플레이어 승리
        False: 플레이어 패배
        None: 전투 화면이 닫혀 결과가 확정되지 않음
    """
    ui = CombatUI(
        width=width,
        height=height,
        seed=seed,
        encounter_enemy_count=max(1, int(enemy_count)),
        encounter_enemy_types=list(enemy_types or []),
        forced_start_enhance_rolls=max(0, int(start_enhance_rolls)),
        forced_initial_draw=max(0.0, float(initial_draw)),
        forced_min_enhance_tier=max(0, int(min_enhance_tier)),
        forced_min_enhance_tier_rolls=max(0, int(min_enhance_tier_rolls)),
        player_profile=player_profile,
        unit_archetypes=unit_archetypes,
        initial_template_state=template_state,
        initial_enhance_gacha_state=enhance_gacha_state,
    )
    result = ui.run(quit_on_exit=False, stop_on_game_over=True)
    if template_state_out is not None:
        template_state_out.clear()
        template_state_out.extend(ui.export_template_state())
    if player_state_out is not None:
        player_state_out.clear()
        player_state_out.update(ui.export_player_state())
    if enhance_gacha_state_out is not None:
        enhance_gacha_state_out.clear()
        enhance_gacha_state_out.update(ui.export_enhance_gacha_state())
    return result


def run_enhancement_choices(
    enhance_rolls: int,
    min_enhance_tier: int = 0,
    min_enhance_tier_rolls: int = 0,
    seed: Optional[int] = None,
    width: int = 1280,
    height: int = 800,
    player_profile: Optional[Dict[str, Any]] = None,
    unit_archetypes: Optional[Dict[str, Dict[str, Any]]] = None,
    template_state: Optional[List[Dict[str, Any]]] = None,
    template_state_out: Optional[List[Dict[str, Any]]] = None,
    enhance_gacha_state: Optional[Dict[str, Any]] = None,
    enhance_gacha_state_out: Optional[Dict[str, Any]] = None,
    result_out: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """강화 선택 페이즈만 실행하고, 덱 요약 라인을 반환한다.
    result_out에는 넘기기 회복과 선택지 대가를 순서대로(hp_events) 담는다."""
    ui = CombatUI(
        width=width,
        height=height,
        seed=seed,
        encounter_enemy_count=1,
        forced_start_enhance_rolls=max(0, int(enhance_rolls)),
        forced_min_enhance_tier=max(0, int(min_enhance_tier)),
        forced_min_enhance_tier_rolls=max(0, int(min_enhance_tier_rolls)),
        player_profile=player_profile,
        unit_archetypes=unit_archetypes,
        initial_template_state=template_state,
        initial_enhance_gacha_state=enhance_gacha_state,
    )
    ui.run(quit_on_exit=False, stop_on_enhance_complete=True)
    if result_out is not None:
        result_out["skip_heal_ratio"] = float(ui.enh_skip_heal_ratio)
        result_out["hp_events"] = list(ui.enh_hp_events)
    if template_state_out is not None:
        template_state_out.clear()
        template_state_out.extend(ui.export_template_state())
    if enhance_gacha_state_out is not None:
        enhance_gacha_state_out.clear()
        enhance_gacha_state_out.update(ui.export_enhance_gacha_state())
    lines: List[str] = []
    if ui.enh_templates:
        lines.append(f"총 {len(ui.enh_templates) * 5}장")
        for card in ui.enh_templates:
            lines.append(f"{card.name} x5 | {describe_card(card, ui.player)}")
    return lines


if __name__ == "__main__":
    main()
