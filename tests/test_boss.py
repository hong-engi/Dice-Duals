"""보스 '늑대 우두머리' 패턴 확인 (화면 없이 실행)."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import combat_rules  # noqa: E402
import combat_ui  # noqa: E402
from combat import _alive_enemies  # noqa: E402


def boss_ui():
    archetypes = {**combat_rules.DEFAULT_UNIT_ARCHETYPES, **combat_rules.BOSS_ARCHETYPES}
    ui = combat_ui.CombatUI(
        seed=5,
        encounter_enemy_count=1,
        encounter_enemy_types=["WolfAlpha"],
        unit_archetypes=archetypes,
        forced_start_enhance_rolls=0,
    )
    ui.running = False
    if ui.mode == "enhance":
        ui._end_enhancement_phase_and_start_battle()
    return ui


class BossTests(unittest.TestCase):
    def test_boss_uses_wolf_kind_and_stats(self):
        ui = boss_ui()
        boss = _alive_enemies(ui.enemy_rows)[0]
        self.assertEqual(ui._enemy_kind(boss), "wolf")
        self.assertEqual(ui._boss_pattern(boss), "wolf_alpha")
        self.assertEqual(boss.max_hp, combat_rules.BOSS_ARCHETYPES["WolfAlpha"]["max_hp"])

    def test_calls_wolves_up_to_limit(self):
        ui = boss_ui()
        for _ in range(combat_rules.BOSS_WOLF_CALL_EVERY * 4):
            ui._boss_after_enemy_phase()
        called = [e for e in _alive_enemies(ui.enemy_rows) if e.state.tags.get("called_by_boss")]
        self.assertEqual(len(called), combat_rules.BOSS_WOLF_CALL_MAX)
        self.assertEqual(ui._enemy_kind(called[0]), "wolf")

    def test_smash_telegraph_then_multiplied_hit(self):
        ui = boss_ui()
        boss = _alive_enemies(ui.enemy_rows)[0]
        for _ in range(combat_rules.BOSS_SMASH_EVERY):
            ui._boss_after_enemy_phase()
        self.assertTrue(ui._boss_intent_text(boss))
        seen = []
        ui._enemy_attack_with_animation = lambda e, p: seen.append(e.attack.power) or 0.0
        ui._enemy_hits_player(boss)
        self.assertAlmostEqual(seen[0], 80.0 * combat_rules.BOSS_SMASH_MULTIPLIER)
        self.assertEqual(boss.attack.power, 80.0)
        self.assertFalse(ui._boss_intent_text(boss))

    def test_barricade_eats_the_smash(self):
        ui = boss_ui()
        boss = _alive_enemies(ui.enemy_rows)[0]
        boss.state.tags["boss_smash_ready"] = 1
        ui.rt.barricade_blocks = 1
        self.assertEqual(ui._enemy_hits_player(boss), 0.0)
        self.assertNotIn("boss_smash_ready", boss.state.tags)


if __name__ == "__main__":
    unittest.main()
