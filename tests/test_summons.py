"""늑대 소환, 바리케이드, 충전(자원) 규칙과 MYTHICAL 임시 갑옷 데이터 확인 (화면 없이 실행)."""
import json
import os
import random
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import combat_rules  # noqa: E402
import combat_ui  # noqa: E402
from cards import EnhancementEngine  # noqa: E402
from combat import _alive_enemies  # noqa: E402


def option(card_type, option_id):
    defs = json.loads((ROOT / "card_definitions.json").read_text(encoding="utf-8"))
    for tier in defs[card_type]["tiers"].values():
        for o in tier["options"]:
            if o["id"] == option_id:
                return o
    raise KeyError(option_id)


def apply_option(card, card_type, option_id):
    engine = EnhancementEngine.load("card_definitions.json")
    for eff in option(card_type, option_id)["effects"]:
        engine._apply_effect(card, eff, random.Random(0))


def battle_ui(enemies=2):
    ui = combat_ui.CombatUI(seed=3, encounter_enemy_count=enemies, forced_start_enhance_rolls=0)
    ui.running = False
    if ui.mode == "enhance":
        ui._end_enhancement_phase_and_start_battle()
    return ui


def first_card(ui, card_type):
    for c in ui.rt.hand + ui.rt.deck:
        if c.type == card_type:
            return c
    raise AssertionError(card_type)


class LadderTest(unittest.TestCase):
    """등급은 7단계, 같은 유형의 강화는 붙어 있는 3등급 안에서만 나온다."""

    def test_each_family_spans_at_most_three_adjacent_tiers(self):
        defs = json.loads((ROOT / "card_definitions.json").read_text(encoding="utf-8"))
        order = ["COMMON", "RARE", "SPECIAL", "HEROIC", "LEGENDARY", "MYTHICAL", "UNIQUE"]
        for card_type in ("attack", "defense"):
            self.assertEqual(list(defs[card_type]["tiers"].keys()), order)
            spans = {}
            for i, tier in enumerate(order):
                for o in defs[card_type]["tiers"][tier]["options"]:
                    spans.setdefault(o["family"], []).append(i)
            for fam, idx in spans.items():
                if fam == "unique":
                    continue
                self.assertLessEqual(len(idx), 3, (card_type, fam))
                self.assertEqual(idx, list(range(idx[0], idx[0] + len(idx))), (card_type, fam))

    def test_temp_armor_grows_with_tier(self):
        values = [option("defense", oid)["effects"][0]["value"] for oid in ("def_temp_arm_1", "def_temp_arm_2", "def_temp_arm_3")]
        self.assertEqual(values, sorted(values))


class WolfTest(unittest.TestCase):
    def test_option_sets_wolf_and_wolf_attacks_for_its_turns(self):
        ui = battle_ui()
        card = first_card(ui, "attack")
        apply_option(card, "attack", "summon_wolf")
        self.assertEqual(card.effects.get("summon_unit"), "wolf")
        ui._apply_summon_effect(card)
        self.assertEqual(ui.rt.wolf_turns, combat_rules.WOLF_SUMMON_TURNS)
        for _ in range(combat_rules.WOLF_SUMMON_TURNS):
            before = sum(e.hp for e in _alive_enemies(ui.enemy_rows))
            ui._wolf_phase()
            after = sum(e.hp for e in _alive_enemies(ui.enemy_rows))
            self.assertLessEqual(after, before)
        self.assertEqual(ui.rt.wolf_turns, 0)
        before = sum(e.hp for e in _alive_enemies(ui.enemy_rows))
        ui._wolf_phase()
        self.assertEqual(sum(e.hp for e in _alive_enemies(ui.enemy_rows)), before)

    def test_replaying_wolf_refreshes_instead_of_stacking(self):
        ui = battle_ui()
        card = first_card(ui, "attack")
        card.effects["summon_unit"] = "wolf"
        ui._apply_summon_effect(card)
        ui._apply_summon_effect(card)
        self.assertEqual(ui.rt.wolf_turns, combat_rules.WOLF_SUMMON_TURNS)


class BarricadeTest(unittest.TestCase):
    def test_barricade_blocks_one_enemy_attack(self):
        ui = battle_ui()
        card = first_card(ui, "defense")
        apply_option(card, "defense", "def_summon_barricade")
        self.assertEqual(card.effects.get("summon_unit"), "barricade")
        ui._apply_summon_effect(card)
        enemy = _alive_enemies(ui.enemy_rows)[0]
        enemy.attack.power = 1000.0
        hp = ui.player.hp
        self.assertEqual(ui._enemy_hits_player(enemy), 0.0)
        self.assertEqual(ui.player.hp, hp)
        self.assertEqual(ui.rt.barricade_blocks, 0)
        self.assertGreater(ui._enemy_hits_player(enemy), 0.0)


class ChargeTest(unittest.TestCase):
    def test_resource_becomes_board_charge(self):
        ui = battle_ui()
        card = first_card(ui, "attack")
        apply_option(card, "attack", "resource_plus_1")
        ui._gain_resource(card)
        ui._gain_resource(card)
        self.assertEqual(ui.export_player_state()["board_charge"], 2)


if __name__ == "__main__":
    unittest.main()
