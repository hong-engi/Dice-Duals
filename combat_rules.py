"""전투 규칙 코드.

화면(pygame) 코드는 combat_ui.py에 있고, 여기에는 전투 진행과 강화 선택 규칙을 둔다.
CombatUI가 아래 두 믹스인을 상속해서 같은 self 상태를 쓴다.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from cards import CardState, EnhancementEngine, Tier, TIERS_NAME
from combat import (
    CombatRuntime,
    _alive_enemies,
    _apply_armor_down,
    _apply_bleed,
    _apply_freeze,
    _build_starting_card_templates,
    _chance_count,
    _damage_breakdown,
    _deal_damage,
    _draw_n,
    _tick_bleed,
)
from upgrade_main import format_extra_effects
from unit import AttackProfile, DefenseProfile, Enemy, Player


DEFAULT_UNIT_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "Wolf": {"name": "늑대", "max_hp": 300.0, "attack": 30.0, "armor": 20.0},
    "Archer": {"name": "궁수", "max_hp": 200.0, "attack": 60.0, "armor": 0.0},
    "Mage": {"name": "마법사", "max_hp": 50.0, "attack": 150.0, "armor": 0.0},
}

# 스테이지 끝 보스. base 유닛의 그림과 사거리를 쓰고, boss 값으로 패턴을 고른다.
BOSS_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "WolfAlpha": {
        "name": "늑대 우두머리",
        "max_hp": 1000.0,
        "attack": 80.0,
        "armor": 40.0,
        "base": "wolf",
        "boss": "wolf_alpha",
    },
}

# 보드에 섞여 나오는 정예. 이기면 영웅 이상 강화 1회를 더 준다.
ELITE_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "WolfElite": {
        "name": "정예 늑대",
        "max_hp": 500.0,
        "attack": 100.0,
        "armor": 70.0,
        "base": "wolf",
    },
}


DEFAULT_PLAYER_PROFILE: Dict[str, Any] = {
    "unit_id": "Player",
    "unit_key": "Player",
    "name": "플레이어",
    "max_hp": 500.0,
    "attack": 50.0,
    "armor": 20.0,
    "shield_power": 50.0,
}


ENEMY_MAX_ROWS = 4


ENEMY_MAX_PER_ROW = 2


ENEMY_MAX_IN_ENCOUNTER = ENEMY_MAX_ROWS * ENEMY_MAX_PER_ROW


ENEMY_FRONTLINE_PRIORITY: Dict[str, int] = {
    "wolf": 1,
    "archer": 2,
    "mage": 3,
}


ENEMY_ATTACK_RANGE: Dict[str, int] = {
    "wolf": 1,
    "archer": 3,
    "mage": 4,
}


@dataclass
class PendingAttack:
    card: CardState
    hit_count: int
    hit_index: int
    per_hit: float
    attack_range: int
    ignore_defense: bool
    splash_other_ratio: float


def _roll_center_weighted_count(min_count: int, max_count: int, center: int, rng: random.Random) -> int:
    lo = int(min_count)
    hi = int(max_count)
    if lo > hi:
        lo, hi = hi, lo
    c = max(lo, min(int(center), hi))
    values = list(range(lo, hi + 1))
    max_dist = max(abs(c - lo), abs(hi - c))
    if max_dist == 0:
        return c
    weights: List[float] = []
    for v in values:
        dist = abs(v - c)
        w = float(max_dist + 2 * (max_dist - dist))
        weights.append(max(1e-9, w))
    return rng.choices(values, weights=weights, k=1)[0]


def _format_applied_option(result: Dict[str, Any]) -> str:
    parts: List[str] = []
    base = str(result.get("display_applied", result.get("display", "")) or "").strip()
    if base:
        parts.append(base)
    lower = result.get("lower_bonus_result")
    if isinstance(lower, dict):
        lower_text = str(lower.get("display_applied", lower.get("display", "")) or "").strip()
        if lower_text:
            parts.append(lower_text)
    same = result.get("same_tier_bonus_result")
    if isinstance(same, dict):
        same_text = str(same.get("display_applied", same.get("display", "")) or "").strip()
        if same_text:
            parts.append(same_text)
    return " + ".join(parts) if parts else "-"



# 강화 선택지 칸: 첫 칸 공격 카드, 둘째 칸 방어 카드, 나머지는 자유
CHOICE_SLOT_CARD_TYPES: Tuple[Optional[str], ...] = ("attack", "defense")
ENH_SKIP_HEAL_RATIO = 0.15
# 자유 칸이 "대가 있는 선택지"가 될 확률. 등급이 한 단계 높고 HP 대가가 붙는다 (docs 4.2).
COSTED_CHOICE_CHANCE = 0.25
COSTED_CHOICE_COSTS: Tuple[Dict[str, Any], ...] = (
    {"kind": "max_hp", "ratio": 0.10, "text": "대가: 최대 HP -10%"},
    {"kind": "lose_hp", "ratio": 0.25, "text": "대가: HP 25% 잃음"},
)


def _choice_family(card: Any, opt: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    fam = str((opt or {}).get("family") or (opt or {}).get("id") or "")
    if fam == "unique":
        fam = str((opt or {}).get("id") or "")
    return (str(getattr(card, "type", "")), fam)


WOLF_SUMMON_TURNS = 3
WOLF_ATTACK_RATIO = 0.4

# 보스 "늑대 우두머리" 패턴
BOSS_WOLF_CALL_EVERY = 2      # 적 턴 2번마다 늑대 1마리 부름
BOSS_WOLF_CALL_MAX = 2        # 부른 늑대는 동시에 최대 2마리
BOSS_SMASH_EVERY = 3          # 적 턴 3번마다 강타 예고
BOSS_SMASH_MULTIPLIER = 2.5   # 예고 다음 적 턴 공격 배율


class BattleRulesMixin:
    """턴 진행, 공격/방어 판정, 적 턴, 승패 판정."""

    def _enemy_kind(self, enemy: Enemy) -> str:
        prefix = enemy.unit_id.split("_", 1)[0].lower()
        if prefix in self.unit_archetypes:
            return str(self.unit_archetypes[prefix].get("base", prefix) or prefix)
        return self.enemy_unit_keys[0] if self.enemy_unit_keys else "Wolf"

    def new_game(self) -> None:
        if self._enh_rng_backup is not None:
            random.setstate(self._enh_rng_backup)
            self._enh_rng_backup = None

        self.card_surface_cache.clear()
        self.card_scaled_cache.clear()
        self.unit_scaled_cache.clear()
        self.effect_scaled_cache.clear()
        self.rt = CombatRuntime(deck=[])

        max_hp = max(1.0, float(self.player_profile["max_hp"]))
        start_hp = max(0.0, min(max_hp, float(self.player_profile.get("current_hp", max_hp))))
        self.player = Player(
            unit_id=str(self.player_profile["unit_id"]),
            name=str(self.player_profile["name"]),
            max_hp=max_hp,
            hp=start_hp,
            cards=[],
            attack=AttackProfile(power=max(0.0, float(self.player_profile["attack"]))),
            defense=DefenseProfile(
                armor=max(0.0, float(self.player_profile["armor"])),
                shield_power=max(0.0, float(self.player_profile["shield_power"])),
            ),
        )
        self.enemy_rows = self._build_enemy_rows_unique(
            enemy_count=self.encounter_enemy_count,
            enemy_types=self.encounter_enemy_types,
        )

        self.logs.clear()
        self.battle_log_expanded = False
        self.battle_log_scroll = 0
        self.battle_log_lines_per_page = 1
        self.card_hover_anim = []
        self.card_use_anims = []
        self.enemy_remove_effects = []
        self.unit_visual_overrides = {}
        self.selected_card_index = None
        self.selected_unit_key = None
        self.pending_attack = None
        self.drag_card_index = None
        self.drag_card_anchor = (0, 0)
        self.drag_card_mouse_pos = (0, 0)
        self.drag_card_start_pos = (0, 0)
        self.drag_card_moved = False
        self.drag_card_had_lift = False
        self.phase = "Player"
        self.game_over = False
        self.win = False
        self.turn = 1
        self.actions_left = self.cfg.cards_per_turn

        self.enh_engine = EnhancementEngine.load("card_definitions.json")
        if self.initial_template_state:
            self.enh_templates = [CardState.from_dict(d) for d in self.initial_template_state]
        else:
            self.enh_templates = _build_starting_card_templates(self.enh_engine)
        self._begin_enhancement_phase()

    def export_template_state(self) -> List[Dict[str, Any]]:
        return [c.to_dict() for c in self.enh_templates]

    def export_player_state(self) -> Dict[str, float]:
        return {
            "hp": float(max(0.0, self.player.hp)),
            "max_hp": float(max(1.0, self.player.max_hp)),
            "shield": float(max(0.0, self.player.state.shield)),
            # 전투에서 모은 자원은 보드의 충전 포인트가 된다.
            "board_charge": int(max(0, self.rt.resource)),
        }

    def export_enhance_gacha_state(self) -> Dict[str, Any]:
        if self.enh_gacha is None:
            return {"fail_counts": []}
        return {"fail_counts": [int(max(0, x)) for x in self.enh_gacha.fail_counts]}

    def _restore_enhance_gacha_state(self) -> None:
        if self.enh_gacha is None:
            return
        raw = self.initial_enhance_gacha_state.get("fail_counts")
        if not isinstance(raw, (list, tuple)):
            return
        restored = [0 for _ in self.enh_gacha.fail_counts]
        limit = min(len(restored), len(raw))
        for i in range(limit):
            try:
                restored[i] = max(0, int(raw[i]))
            except Exception:
                restored[i] = 0
        self.enh_gacha.fail_counts = restored

    def _build_enemy_rows_unique(
        self,
        enemy_count: Optional[int] = None,
        enemy_types: Optional[List[str]] = None,
    ) -> List[List[Enemy]]:
        # 지정 타입이 없으면 wolf/archer/mage를 랜덤 소환한다.
        planned_types = [k for k in (enemy_types or []) if k in self.unit_archetypes]
        default_count = 5
        target_count = (
            max(1, int(enemy_count))
            if enemy_count is not None
            else (len(planned_types) if planned_types else default_count)
        )
        target_count = min(ENEMY_MAX_IN_ENCOUNTER, target_count)
        if len(planned_types) < target_count:
            while len(planned_types) < target_count:
                if self.enemy_unit_keys:
                    planned_types.append(self.rng.choice(self.enemy_unit_keys))
                else:
                    break
        else:
            if len(planned_types) > target_count:
                planned_types = self.rng.sample(planned_types, target_count)
            else:
                planned_types = planned_types[:target_count]

        # 선두 수치가 작을수록 앞 열에 선다.
        # wolf(1) -> archer(2) -> mage(3), 그 외 타입은 뒤로 보낸다.
        planned_types = [
            unit_key
            for _, unit_key in sorted(
                enumerate(planned_types),
                key=lambda it: (ENEMY_FRONTLINE_PRIORITY.get(str(it[1]).lower(), 99), it[0]),
            )
        ]

        all_enemies: List[Enemy] = []
        for idx, unit_key in enumerate(planned_types, start=1):
            bp = self.unit_archetypes[unit_key]
            all_enemies.append(
                Enemy(
                    unit_id=f"{unit_key}_{idx}",
                    name=f"{bp['name']}",
                    max_hp=float(bp["max_hp"]),
                    hp=float(bp["max_hp"]),
                    attack=AttackProfile(power=float(bp["attack"])),
                    defense=DefenseProfile(armor=float(bp["armor"]), shield_power=0.0),
                )
            )

        rows: List[List[Enemy]] = []
        for row_i in range(ENEMY_MAX_ROWS):
            start = row_i * ENEMY_MAX_PER_ROW
            if start >= len(all_enemies):
                break
            rows.append(all_enemies[start:start + ENEMY_MAX_PER_ROW])
        return rows

    def _enemy_attack_range(self, enemy: Enemy) -> int:
        kind = self._enemy_kind(enemy)
        return max(1, int(ENEMY_ATTACK_RANGE.get(kind, 1)))

    @staticmethod
    def _is_shield_only_block(breakdown: Dict[str, float]) -> bool:
        return (
            float(breakdown.get("final_damage", 0.0)) <= 0.0
            and float(breakdown.get("shield_block", 0.0)) > 0.0
        )

    def log(self, text: str) -> None:
        self.logs.append(text)
        if self.battle_log_expanded:
            self._clamp_battle_log_scroll()

    def _enemy_distance_map(self) -> Dict[str, int]:
        dist: Dict[str, int] = {}
        d = 1
        for row in self.enemy_rows:
            alive_row = [e for e in row if e.is_alive]
            if not alive_row:
                continue
            for e in alive_row:
                dist[e.unit_id] = d
            d += 1
        return dist

    def _play_card(self, hand_index: int) -> None:
        if not (0 <= hand_index < len(self.rt.hand)):
            return
        if self.actions_left <= 0:
            return

        src_rects = self._display_card_rects()
        src_rect = src_rects[hand_index].copy() if 0 <= hand_index < len(src_rects) else None
        card = self.rt.hand.pop(hand_index)
        if src_rect is not None:
            self._spawn_card_use_animation(card, src_rect)
        self.selected_card_index = None
        self._gain_resource(card)
        self._apply_summon_effect(card)

        if card.type == "attack":
            self._prepare_attack(card)
        elif card.type == "defense":
            self._play_defense(card)
            self._finish_card_action(card)
        else:
            self.log(f"{card.name}: 미지원 카드 타입")
            self._finish_card_action(card)

    def _gain_resource(self, card: CardState) -> None:
        gain = _chance_count(float(card.stats.get("resource", 0.0) or 0.0), self.rng)
        if gain > 0:
            self.rt.resource += gain
            self.log(f"충전 +{gain} (보드에서 굴림 조절, 현재 {self.rt.resource})")

    def _apply_summon_effect(self, card: CardState) -> None:
        """늑대: 몇 턴 동안 내 턴 끝에 대신 공격. 바리케이드: 다음 적 공격 1회 완전 방어."""
        unit = card.effects.get("summon_unit")
        if unit == "wolf":
            self.rt.wolf_turns = max(int(self.rt.wolf_turns), WOLF_SUMMON_TURNS)
            self.log(f"늑대 소환: {self.rt.wolf_turns}턴 동안 내 턴 끝에 공격")
        elif unit == "barricade":
            self.rt.barricade_blocks = int(self.rt.barricade_blocks) + 1
            self.log(f"바리케이드: 다음 적 공격 {self.rt.barricade_blocks}회 막음")

    def _wolf_phase(self) -> None:
        if int(self.rt.wolf_turns) <= 0:
            return
        alive = _alive_enemies(self.enemy_rows)
        if alive:
            target = self.rng.choice(alive)
            rect_before = self._enemy_rect_for(target)
            raw = max(0.0, float(self.player.attack.power)) * WOLF_ATTACK_RATIO
            dealt = _deal_damage(target, raw, ignore_defense=False)
            self.log(f"늑대 공격 -> {target.name} {dealt:.1f}")
            if not target.is_alive:
                self._spawn_enemy_remove_effect(target, rect_before)
                self.log(f"{target.name} 처치!")
        self.rt.wolf_turns = int(self.rt.wolf_turns) - 1

    def _enemy_hits_player(self, enemy: Enemy) -> float:
        smash = bool(enemy.state.tags.pop("boss_smash_ready", 0))
        if int(self.rt.barricade_blocks) > 0:
            self.rt.barricade_blocks = int(self.rt.barricade_blocks) - 1
            self.log(f"바리케이드가 {enemy.name}의 {'강타' if smash else '공격'}을 막음")
            return 0.0
        if not smash:
            return self._enemy_attack_with_animation(enemy, self.player)
        base_power = enemy.attack.power
        enemy.attack.power = base_power * BOSS_SMASH_MULTIPLIER
        try:
            self.log(f"{enemy.name} 강타!")
            return self._enemy_attack_with_animation(enemy, self.player)
        finally:
            enemy.attack.power = base_power

    def _boss_pattern(self, enemy: Enemy) -> str:
        prefix = enemy.unit_id.split("_", 1)[0].lower()
        return str(self.unit_archetypes.get(prefix, {}).get("boss", "") or "")

    def _boss_intent_text(self, enemy: Enemy) -> str:
        if not enemy.is_alive or not self._boss_pattern(enemy):
            return ""
        if enemy.state.tags.get("boss_smash_ready"):
            return f"강타 예고 x{BOSS_SMASH_MULTIPLIER:g}"
        return ""

    def _boss_after_enemy_phase(self) -> None:
        """적 턴이 끝난 뒤 보스 패턴을 진행한다 (늑대 부르기, 강타 예고)."""
        for boss in _alive_enemies(self.enemy_rows):
            if self._boss_pattern(boss) != "wolf_alpha":
                continue
            tags = boss.state.tags
            tags["boss_turns"] = int(tags.get("boss_turns", 0)) + 1
            n = int(tags["boss_turns"])
            if n % BOSS_WOLF_CALL_EVERY == 0:
                called = [e for e in _alive_enemies(self.enemy_rows) if e.state.tags.get("called_by_boss")]
                if len(called) < BOSS_WOLF_CALL_MAX:
                    self._call_wolf(boss)
            if n % BOSS_SMASH_EVERY == 0:
                tags["boss_smash_ready"] = 1
                self.log(f"{boss.name}이(가) 강타를 준비한다 (다음 공격 x{BOSS_SMASH_MULTIPLIER:g})")

    def _call_wolf(self, boss: Enemy) -> None:
        bp = self.unit_archetypes.get("wolf")
        if bp is None:
            return
        self._called_wolf_seq = int(getattr(self, "_called_wolf_seq", 0)) + 1
        wolf = Enemy(
            unit_id=f"wolf_called{self._called_wolf_seq}",
            name=f"{bp['name']}",
            max_hp=float(bp["max_hp"]),
            hp=float(bp["max_hp"]),
            attack=AttackProfile(power=float(bp["attack"])),
            defense=DefenseProfile(armor=float(bp["armor"]), shield_power=0.0),
        )
        wolf.state.tags["called_by_boss"] = 1
        # 살아 있는 적만 남기고 빈자리(앞 열부터)에 넣는다.
        for row in self.enemy_rows:
            row[:] = [e for e in row if e.is_alive]
        self.enemy_rows = [row for row in self.enemy_rows if row]
        for row in self.enemy_rows:
            if len(row) < ENEMY_MAX_PER_ROW:
                row.insert(0, wolf)
                break
        else:
            if len(self.enemy_rows) >= ENEMY_MAX_ROWS:
                return
            self.enemy_rows.insert(0, [wolf])
        self.log(f"{boss.name}이(가) {wolf.name}를 불렀다")

    def _in_range_enemies(self, attack_range: int) -> List[Enemy]:
        out: List[Enemy] = []
        current_dist = 1
        for row in self.enemy_rows:
            alive_row = [e for e in row if e.is_alive]
            if not alive_row:
                continue
            if current_dist > attack_range:
                break
            out.extend(alive_row)
            current_dist += 1
        return out

    def _apply_attack_hit(
        self,
        card: CardState,
        target: Enemy,
        per_hit: float,
        hit_idx: int,
        hit_count: int,
        ignore_defense: bool,
        splash_other_ratio: float,
    ) -> None:
        target_rect_before = self._enemy_rect_for(target)
        breakdown = _damage_breakdown(target, per_hit, ignore_defense=ignore_defense)
        card_range = int(card.stats.get("range", 1) or 1)
        is_max_range = bool(card.effects.get("max_range", False))
        player_melee = (card_range <= 1) and (not is_max_range)
        self._play_attack_animation(
            attacker=self.player,
            target=target,
            melee=player_melee,
            shield_only_block=self._is_shield_only_block(breakdown),
        )
        dealt = _deal_damage(target, per_hit, ignore_defense=ignore_defense)
        parts = [f"{breakdown['raw']:.1f}"]
        if breakdown["reduction_amount"] > 0:
            parts.append(f"감소 {breakdown['reduction_amount']:.1f}")
        if breakdown["armor_block"] > 0:
            parts.append(f"갑옷 {breakdown['armor_block']:.1f}")
        if breakdown["shield_block"] > 0:
            parts.append(f"보호막 {breakdown['shield_block']:.1f}")
        self.log(
            f"{card.name}({hit_idx}/{hit_count}) -> {target.name}: "
            + " - ".join(parts)
            + f" = {dealt:.1f}"
        )
        if dealt > 0:
            self._apply_attack_side_effects(target, card, dealt)
        if not target.is_alive:
            self._spawn_enemy_remove_effect(target, target_rect_before)
            self.log(f"{target.name} 처치!")

        if splash_other_ratio > 0:
            splash_damage = per_hit * splash_other_ratio
            for other in [e for e in _alive_enemies(self.enemy_rows) if e is not target]:
                other_rect_before = self._enemy_rect_for(other)
                sp_break = _damage_breakdown(other, splash_damage, ignore_defense=ignore_defense)
                sp_dealt = _deal_damage(other, splash_damage, ignore_defense=ignore_defense)
                self.log(
                    f"파급 {other.name}: {sp_break['raw']:.1f}"
                    + (f" - 갑옷 {sp_break['armor_block']:.1f}" if sp_break["armor_block"] > 0 else "")
                    + (f" - 보호막 {sp_break['shield_block']:.1f}" if sp_break["shield_block"] > 0 else "")
                    + f" = {sp_dealt:.1f}"
                )
                if not other.is_alive:
                    self._spawn_enemy_remove_effect(other, other_rect_before)
                    self.log(f"{other.name} 처치!")

    def _apply_attack_side_effects(self, target: Enemy, card: CardState, dealt: float) -> None:
        eff = card.effects

        shield_ratio = max(0.0, float(eff.get("shield_ratio", 0.0) or 0.0))
        if dealt > 0 and shield_ratio > 0:
            gain = self.player.add_shield(dealt * shield_ratio)
            self.log(f"보호막 +{gain:.1f}")

        freeze_turns = _chance_count(float(eff.get("freeze_turns", 0.0) or 0.0), self.rng)
        if _apply_freeze(target, freeze_turns):
            self.log(f"{target.name} 빙결 {freeze_turns}턴")

        bleed_ratio = max(0.0, float(eff.get("bleed_ratio", 0.0) or 0.0))
        bleed_turns = _chance_count(float(eff.get("bleed_turns", 0.0) or 0.0), self.rng)
        if bleed_ratio > 0 and bleed_turns > 0:
            bleed_damage = max(0.0, self.player.attack.power * (1.0 + self.rt.frenzy_ratio)) * bleed_ratio
            if _apply_bleed(target, bleed_damage, bleed_turns):
                self.log(f"{target.name} 출혈 {bleed_damage:.1f}/턴 ({bleed_turns}턴)")

        armor_down = max(0.0, float(eff.get("armor_down_ratio", 0.0) or 0.0))
        if armor_down > 0:
            _apply_armor_down(target, armor_down)
            self.log(f"{target.name} 방어 감소 {armor_down*100:.1f}%")

        draw_cards = max(0.0, float(eff.get("draw_cards", 0.0) or 0.0))
        if draw_cards > 0:
            drew = _draw_n(self.rt, self.cfg, self.rng, draw_cards)
            self.log(f"드로우 +{drew}장")

    def _play_defense(self, card: CardState) -> None:
        eff = card.effects
        gain = card.compute_shield_amount(self.player.defense.shield_power)
        self.player.add_shield(gain)
        self.log(f"{card.name}: 보호막 +{gain:.1f}")

        temp_armor_ratio = max(
            0.0,
            float(eff.get("temp_armor_ratio", 0.0) or 0.0) + float(eff.get("temp_defense_ratio", 0.0) or 0.0),
        )
        if temp_armor_ratio > 0:
            bonus_armor = max(0.0, self.player.defense.armor * temp_armor_ratio)
            self.rt.temp_armor_bonus += bonus_armor
            self.log(f"이번 적 턴 갑옷 +{bonus_armor:.1f}")

        next_attack = max(0.0, float(eff.get("next_attack_bonus_ratio", 0.0) or 0.0))
        if next_attack > 0:
            self.rt.next_attack_bonus_ratio += next_attack
            self.log(f"다음 공격 +{next_attack*100:.1f}%")

        oh_freeze = max(0.0, float(eff.get("on_hit_freeze_turns", 0.0) or 0.0))
        if oh_freeze > 0:
            self.rt.on_hit_freeze_turns += oh_freeze
            self.log(f"피격 반격 빙결 {self.rt.on_hit_freeze_turns:.2f}턴")

        oh_bleed_ratio = max(0.0, float(eff.get("on_hit_bleed_ratio", 0.0) or 0.0))
        oh_bleed_turns = max(0.0, float(eff.get("on_hit_bleed_turns", 0.0) or 0.0))
        if oh_bleed_ratio > 0 and oh_bleed_turns > 0:
            self.rt.on_hit_bleed_ratio += oh_bleed_ratio
            self.rt.on_hit_bleed_turns += oh_bleed_turns
            self.log(f"피격 반격 출혈 {self.rt.on_hit_bleed_ratio*100:.1f}%/{self.rt.on_hit_bleed_turns:.1f}턴")

        oh_draw = max(0.0, float(eff.get("on_hit_draw_cards", 0.0) or 0.0))
        if oh_draw > 0:
            self.rt.on_hit_draw_cards += oh_draw
            self.log(f"피격 반격 드로우 {self.rt.on_hit_draw_cards:.2f}")

        oh_frenzy = max(0.0, float(eff.get("on_hit_frenzy_ratio", 0.0) or 0.0))
        if oh_frenzy > 0:
            self.rt.on_hit_frenzy_ratio += oh_frenzy
            self.log(f"피격 반격 광란 {self.rt.on_hit_frenzy_ratio*100:.1f}%")

        draw_cards = max(0.0, float(eff.get("draw_cards", 0.0) or 0.0))
        if draw_cards > 0:
            drew = _draw_n(self.rt, self.cfg, self.rng, draw_cards)
            self.log(f"드로우 +{drew}장")

    def _end_player_turn(self) -> None:
        if self.game_over:
            return
        if self.phase != "Player":
            return
        if self.pending_attack is not None:
            return

        self.selected_card_index = None
        self._wolf_phase()
        if self._check_end():
            return
        p_bleed = _tick_bleed(self.player)
        if p_bleed > 0:
            self.log(f"플레이어 출혈 피해 {p_bleed:.1f}")
        self.player.end_turn()
        if self._check_end():
            return

        self.phase = "enemy"
        self._run_enemy_phase()
        if self._check_end():
            return
        self._boss_after_enemy_phase()

        self._expire_turn_shields()
        self.rt.clear_round_buffs()
        self.turn += 1
        self.actions_left = self.cfg.cards_per_turn
        drew = _draw_n(self.rt, self.cfg, self.rng, self.cfg.draw_per_turn)
        self.phase = "Player"
        self.log(f"턴 {self.turn} 시작 (드로우 {drew}장)")

    def _expire_turn_shields(self) -> None:
        player_shield = max(0.0, float(self.player.state.shield))
        if player_shield > 0.0:
            self.player.state.shield = 0.0
            self.log(f"턴 종료: 플레이어 보호막 해제 ({player_shield:.1f})")

        cleared_enemy_count = 0
        cleared_enemy_total = 0.0
        for enemy in _alive_enemies(self.enemy_rows):
            shield = max(0.0, float(enemy.state.shield))
            if shield <= 0.0:
                continue
            enemy.state.shield = 0.0
            cleared_enemy_count += 1
            cleared_enemy_total += shield
        if cleared_enemy_count > 0:
            self.log(
                f"턴 종료: 적 보호막 해제 x{cleared_enemy_count} ({cleared_enemy_total:.1f})"
            )

    def _run_enemy_phase(self) -> None:
        alive = _alive_enemies(self.enemy_rows)
        if not alive:
            return
        self.log("적 턴")
        base_armor = self.player.defense.armor
        self.player.defense.armor = base_armor + self.rt.temp_armor_bonus
        try:
            for e in alive:
                skipped_by_freeze = False
                if e.state.frozen_turns > 0:
                    skipped_by_freeze = True
                    self.log(f"{e.name}: 빙결로 행동 불가")
                elif e.state.stunned:
                    self.log(f"{e.name}: 기절로 행동 불가")
                else:
                    current_dist = int(self._enemy_distance_map().get(e.unit_id, 999))
                    attack_range = self._enemy_attack_range(e)
                    can_hit_player = current_dist <= attack_range
                    frenzy_attacks_left = int(max(0.0, float(e.state.tags.get("frenzy_ally_attacks", 0.0))))
                    if frenzy_attacks_left > 0:
                        e.state.tags["frenzy_ally_attacks"] = float(max(0, frenzy_attacks_left - 1))
                        allies = [other for other in alive if other is not e and other.is_alive]
                        if allies:
                            target = self.rng.choice(allies)
                            dealt = self._enemy_attack_with_animation(e, target)
                            self.log(f"{e.name} 광란 오인공격 -> {target.name} {dealt:.1f}")
                        elif can_hit_player:
                            dealt = self._enemy_hits_player(e)
                            self.log(f"{e.name} 공격 -> 플레이어 {dealt:.1f}")
                            if self.player.is_alive:
                                self._trigger_on_hit_reactions(e)
                        else:
                            self.log(
                                f"{e.name}: 사거리 부족 (거리 {current_dist}, 사거리 {attack_range})"
                            )
                    else:
                        if can_hit_player:
                            dealt = self._enemy_hits_player(e)
                            self.log(f"{e.name} 공격 -> 플레이어 {dealt:.1f}")
                            if self.player.is_alive:
                                self._trigger_on_hit_reactions(e)
                        else:
                            self.log(
                                f"{e.name}: 사거리 부족 (거리 {current_dist}, 사거리 {attack_range})"
                            )

                bleed = _tick_bleed(e)
                if bleed > 0:
                    self.log(f"{e.name} 출혈 피해 {bleed:.1f}")
                if skipped_by_freeze and e.state.frozen_turns > 0:
                    e.state.frozen_turns -= 1
                e.state.stunned = False
                if not self.player.is_alive:
                    break
        finally:
            self.player.defense.armor = base_armor

    def _trigger_on_hit_reactions(self, attacker: Enemy) -> None:
        freeze_turns = _chance_count(self.rt.on_hit_freeze_turns, self.rng)
        if _apply_freeze(attacker, freeze_turns):
            self.log(f"반격 빙결: {attacker.name} {freeze_turns}턴")

        bleed_turns = _chance_count(self.rt.on_hit_bleed_turns, self.rng)
        if self.rt.on_hit_bleed_ratio > 0 and bleed_turns > 0:
            bleed_damage = max(0.0, self.player.attack.power * (1.0 + self.rt.frenzy_ratio)) * self.rt.on_hit_bleed_ratio
            if _apply_bleed(attacker, bleed_damage, bleed_turns):
                self.log(f"반격 출혈: {attacker.name} {bleed_damage:.1f}/턴 ({bleed_turns}턴)")

        if self.rt.on_hit_draw_cards > 0:
            drew = _draw_n(self.rt, self.cfg, self.rng, self.rt.on_hit_draw_cards)
            self.log(f"피격 반응 드로우 {drew}장")

        if self.rt.on_hit_frenzy_ratio > 0:
            self.rt.frenzy_ratio += self.rt.on_hit_frenzy_ratio
            self.log(f"광란 +{self.rt.on_hit_frenzy_ratio*100:.1f}% (총 {self.rt.frenzy_ratio*100:.1f}%)")
            if _chance_count(self.rt.on_hit_frenzy_ratio, self.rng) > 0:
                attacker.state.tags["frenzy_ally_attacks"] = max(
                    1.0,
                    float(attacker.state.tags.get("frenzy_ally_attacks", 0.0)),
                )
                self.log(f"{attacker.name} 광란 부여: 아군 오인공격 준비")

    def _check_end(self) -> bool:
        if not self.player.is_alive:
            self.game_over = True
            self.win = False
            self.phase = "done"
            self.log("패배: 플레이어 사망")
            return True
        if not _alive_enemies(self.enemy_rows):
            self.game_over = True
            self.win = True
            self.phase = "done"
            self.log("승리: 모든 적 처치")
            return True
        return False


class EnhancementRulesMixin:
    """전투 전 카드 강화 선택지 만들기와 적용."""

    def _now_ms(self) -> float:
        """애니메이션 시작 시각. 화면이 없으면 0, CombatUI가 pygame 시계로 덮어쓴다."""
        return 0.0

    def _enh_forced_tier_text(self) -> str:
        forced_idx = self._enh_forced_tier_index()
        if forced_idx is None:
            return ""
        return f" - {TIERS_NAME[Tier(forced_idx)]} 이상"

    def _active_forced_min_tier(self) -> Optional[int]:
        if self.forced_min_enhance_tier is None:
            return None
        if self.forced_min_enhance_tier_rolls <= 0:
            return None
        if self.enh_roll_index > self.forced_min_enhance_tier_rolls:
            return None
        return int(self.forced_min_enhance_tier)

    def _enh_forced_tier_index(self) -> Optional[int]:
        forced_idxs: List[int] = []
        if self.enh_gacha is not None:
            gacha_forced = self.enh_gacha._forced_min_tier()
            if gacha_forced >= 0:
                forced_idxs.append(int(gacha_forced))
        active_floor = self._active_forced_min_tier()
        if active_floor is not None:
            forced_idxs.append(active_floor)
        if not forced_idxs:
            return None
        return max(forced_idxs)

    def _enh_choice_signature(self, plan: Dict[str, Any]) -> Tuple[Any, ...]:
        opt = plan.get("opt")
        if isinstance(opt, dict):
            opt_key = (
                str(opt.get("id", "") or ""),
                str(opt.get("display", "") or ""),
                bool(opt.get("max_range", False)),
            )
        else:
            opt_key = ("", "", False)
        return (
            int(plan.get("card_index", -1)),
            int(plan.get("idx", 0)),
            opt_key,
            bool(plan.get("efficiency_proc", False)),
            bool(plan.get("efficiency_double_proc", False)),
            bool(plan.get("lower_bonus_proc", False)),
            bool(plan.get("same_tier_bonus_proc", False)),
        )

    def _build_enhancement_choices(self) -> None:
        if self.enh_gacha is None or self.enh_engine is None or not self.enh_templates:
            return

        slot_count = max(1, int(self.cfg.start_enhance_choices))
        floor_tier = self._active_forced_min_tier()
        picks = self.enh_gacha.preview_choice_tiers(
            n_choices=slot_count,
            extra_min_tier=(int(floor_tier) if floor_tier is not None else -1),
        )
        self.enh_choices = []
        used_sigs: set[Tuple[Any, ...]] = set()
        used_families: set[Tuple[str, str]] = set()

        for slot, gacha_idx in enumerate(picks):
            idx = gacha_idx
            cost: Optional[Dict[str, Any]] = None
            if (
                slot >= len(CHOICE_SLOT_CARD_TYPES)
                and idx < int(Tier.UNIQUE)
                and random.random() < COSTED_CHOICE_CHANCE
            ):
                idx = gacha_idx + 1
                cost = dict(random.choice(COSTED_CHOICE_COSTS))
            selected_plan: Optional[Dict[str, Any]] = None
            selected_sig: Optional[Tuple[Any, ...]] = None
            for _ in range(24):
                card_index, card, planned_opt = self._pick_choice_option(slot, idx, used_families)
                if planned_opt is None:
                    display = "(옵션 없음)"
                    planned_effects: List[Dict[str, Any]] = []
                else:
                    display = str(planned_opt.get("display", planned_opt.get("id", "")))
                    planned_effects = list(planned_opt.get("effects", []))

                higher_gap_for_choice = max(0, max(picks) - idx) if picks else 0
                eff_rate, lower_rate, eff2_rate, same_tier_rate = self.enh_engine.get_proc_rates(
                    Tier(idx).name,
                    higher_tier_gap=higher_gap_for_choice,
                )
                eff_eligible = bool(planned_opt) and any(
                    self.enh_engine._is_efficiency_eligible(eff) for eff in planned_effects
                )

                efficiency_proc = eff_eligible and (random.random() < eff_rate)
                efficiency_double_proc = eff_eligible and (random.random() < eff2_rate)
                lower_bonus_proc = idx > 0 and (random.random() < lower_rate)
                same_tier_bonus_proc = random.random() < same_tier_rate
                if efficiency_double_proc:
                    efficiency_proc = False
                if same_tier_bonus_proc:
                    lower_bonus_proc = False

                bonus_tags: List[str] = []
                if efficiency_proc:
                    bonus_tags.append("x1.5")
                if efficiency_double_proc:
                    bonus_tags.append("x2")
                if lower_bonus_proc:
                    bonus_tags.append("하위 티어")
                if same_tier_bonus_proc:
                    bonus_tags.append("동일 티어")

                plan = {
                    "idx": idx,
                    "gacha_idx": gacha_idx,
                    "cost": cost,
                    "card": card,
                    "card_index": card_index,
                    "opt": planned_opt,
                    "higher_gap": higher_gap_for_choice,
                    "display": display,
                    "efficiency_proc": efficiency_proc,
                    "efficiency_double_proc": efficiency_double_proc,
                    "lower_bonus_proc": lower_bonus_proc,
                    "same_tier_bonus_proc": same_tier_bonus_proc,
                    "bonus_text": " / ".join(bonus_tags),
                }
                sig = self._enh_choice_signature(plan)
                selected_plan = plan
                selected_sig = sig
                if sig not in used_sigs:
                    break

            if selected_plan is not None and selected_sig is not None:
                used_sigs.add(selected_sig)
                used_families.add(_choice_family(selected_plan["card"], selected_plan.get("opt")))
                self.enh_choices.append(selected_plan)
        self.enh_choice_intro_start_ms = self._now_ms()
        self.enh_choice_hover_anim = [0.0 for _ in self.enh_choices]
        self.enh_choice_select_anim = None
        self.enh_pending_choice_index = None

    def _pick_choice_option(
        self, slot: int, tier_idx: int, used_families: set
    ) -> Tuple[int, CardState, Optional[Dict[str, Any]]]:
        """선택지 한 칸의 카드와 옵션을 고른다 (docs/redesign-boss-run.md 4.2).

        첫 칸은 공격 카드, 둘째 칸은 방어 카드, 나머지는 아무 카드. 이미 나온 유형(family)은 피한다.
        조건을 맞출 수 없으면 조건을 풀어 아무 옵션이나 돌려준다.
        """
        wanted = CHOICE_SLOT_CARD_TYPES[slot] if slot < len(CHOICE_SLOT_CARD_TYPES) else None
        indices = list(range(len(self.enh_templates)))
        random.shuffle(indices)
        if wanted is not None:
            matching = [i for i in indices if str(self.enh_templates[i].type) == wanted]
            indices = matching + [i for i in indices if i not in matching]
        tier_name = Tier(tier_idx).name
        for i in indices:
            card = self.enh_templates[i]
            opts = [
                o for o in self.enh_engine.valid_options_for_tier(card, tier_name)
                if _choice_family(card, o) not in used_families
            ]
            if opts:
                return i, card, random.choice(opts)
        i = indices[0]
        card = self.enh_templates[i]
        return i, card, self.enh_engine.preview_option(card, tier_name, rng=random)

    def _best_enhance_choice_index(self) -> int:
        if not self.enh_choices:
            return 0
        # 자동 강화는 대가 있는 선택지를 고르지 않는다(다른 게 없을 때만).
        pool = [i for i, p in enumerate(self.enh_choices) if not p.get("cost")] or list(range(len(self.enh_choices)))
        best_tier = max(int(self.enh_choices[i].get("idx", 0)) for i in pool)
        best_indices = [i for i in pool if int(self.enh_choices[i].get("idx", 0)) == best_tier]
        return self.rng.choice(best_indices)

    def _apply_enhance_choice(self, choice_index: int) -> None:
        if self.enh_gacha is None or self.enh_engine is None:
            return
        if not (0 <= choice_index < len(self.enh_choices)):
            return

        plan = self.enh_choices[choice_index]
        tier_idx = int(plan["idx"])
        chosen_card = plan["card"]

        self.enh_gacha.commit_choice(int(plan.get("gacha_idx", tier_idx)))
        tier_str = Tier(tier_idx).name
        applied = self.enh_engine.apply_tier(
            chosen_card,
            tier_str,
            rng=random,
            selected_option=plan.get("opt"),
            higher_tier_gap=int(plan.get("higher_gap", 0)),
            forced_efficiency_proc=bool(plan.get("efficiency_proc", False)),
            forced_efficiency_double_proc=bool(plan.get("efficiency_double_proc", False)),
            forced_lower_bonus_proc=bool(plan.get("lower_bonus_proc", False)),
            forced_same_tier_bonus_proc=bool(plan.get("same_tier_bonus_proc", False)),
        )
        rolled_tier = str(applied.get("rolled_tier", tier_str))
        used_tier = str(applied.get("tier_used", tier_str))
        if rolled_tier == used_tier:
            self._enh_log(f"적용: {chosen_card.name} / {TIERS_NAME[Tier[used_tier]]}")
        else:
            self._enh_log(
                f"적용: {chosen_card.name} / {TIERS_NAME[Tier[rolled_tier]]} -> {TIERS_NAME[Tier[used_tier]]}"
            )

        extra = format_extra_effects(applied)
        if extra:
            self._enh_log(f"보너스: {extra}")
        self._enh_log(f"옵션: {_format_applied_option(applied)}")
        if plan.get("cost"):
            self._apply_choice_cost(plan["cost"])

        self.enh_roll_index += 1
        if self.enh_roll_index > self.enh_total_rolls:
            self._end_enhancement_phase_and_start_battle()
            return
        self._build_enhancement_choices()

    def _skip_enhance_choice(self) -> None:
        """강화를 넘기고 HP를 회복한다(보드 쪽은 enh_skip_heal_ratio로 받아 간다)."""
        if self.mode != "enhance" or not self.enh_choices:
            return
        self.enh_skip_heal_ratio = float(getattr(self, "enh_skip_heal_ratio", 0.0)) + ENH_SKIP_HEAL_RATIO
        self.enh_hp_events.append(("heal", ENH_SKIP_HEAL_RATIO))
        player = getattr(self, "player", None)
        if player is not None and getattr(player, "max_hp", 0) > 0:
            player.hp = min(player.max_hp, player.hp + player.max_hp * ENH_SKIP_HEAL_RATIO)
        self._enh_log(f"넘기기: HP {int(ENH_SKIP_HEAL_RATIO * 100)}% 회복")
        self.enh_roll_index += 1
        if self.enh_roll_index > self.enh_total_rolls:
            self._end_enhancement_phase_and_start_battle()
            return
        self._build_enhancement_choices()

    def _apply_choice_cost(self, cost: Dict[str, Any]) -> None:
        """대가 있는 선택지의 HP 대가. 보드 쪽은 enh_hp_events로 받아 간다. 대가로 죽지는 않는다."""
        kind = str(cost.get("kind", ""))
        ratio = float(cost.get("ratio", 0.0))
        self.enh_hp_events.append((kind, ratio))
        self._enh_log(str(cost.get("text", "대가")))
        player = getattr(self, "player", None)
        if player is None or getattr(player, "max_hp", 0) <= 0:
            return
        if kind == "max_hp":
            player.max_hp = max(1.0, player.max_hp * (1.0 - ratio))
            player.hp = min(player.hp, player.max_hp)
        elif kind == "lose_hp":
            player.hp = max(1.0, player.hp - player.max_hp * ratio)

    def _run_auto_enhance(self) -> None:
        if self.enh_choice_select_anim is not None or self.enh_pending_choice_index is not None:
            return
        while self.mode == "enhance" and self.enh_auto and self.enh_roll_index <= self.enh_total_rolls:
            idx = self._best_enhance_choice_index()
            self._commit_enhance_choice(idx, animate=False)
            if self.mode != "enhance":
                break
