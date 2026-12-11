"""강화 선택지 규칙: 첫 칸 공격, 둘째 칸 방어, 계열 중복 없음, 넘기기 회복."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import combat_rules  # noqa: E402
import combat_ui  # noqa: E402


def enhance_ui(seed, rolls=30):
    ui = combat_ui.CombatUI(seed=seed, encounter_enemy_count=1, forced_start_enhance_rolls=rolls)
    ui.running = False
    return ui


class ChoiceRuleTests(unittest.TestCase):
    def test_slots_and_families(self):
        for seed in range(6):
            ui = enhance_ui(seed)
            for _ in range(20):
                if ui.mode != "enhance" or not ui.enh_choices:
                    break
                plans = ui.enh_choices
                types = [p["card"].type for p in plans]
                if len(plans) >= 2:
                    self.assertEqual(types[0], "attack")
                    self.assertEqual(types[1], "defense")
                fams = [combat_rules._choice_family(p["card"], p.get("opt")) for p in plans]
                for k, fam in enumerate(fams):
                    if fam not in fams[:k]:
                        continue
                    # 같은 계열이 다시 나왔다면, 그 등급에 남은 다른 계열이 없어야 한다.
                    tier_name = combat_rules.Tier(int(plans[k]["idx"])).name
                    left = {
                        combat_rules._choice_family(c, o)
                        for c in ui.enh_templates
                        for o in ui.enh_engine.valid_options_for_tier(c, tier_name)
                    } - set(fams[:k])
                    self.assertFalse(left, (fams, tier_name))
                ui._commit_enhance_choice(0, animate=False)

    def test_skip_counts_heal_and_roll(self):
        ui = enhance_ui(1, rolls=3)
        before = ui.enh_roll_index
        ui._skip_enhance_choice()
        self.assertEqual(ui.enh_roll_index, before + 1)
        self.assertAlmostEqual(ui.enh_skip_heal_ratio, combat_rules.ENH_SKIP_HEAL_RATIO)
        ui._skip_enhance_choice()
        ui._skip_enhance_choice()
        self.assertNotEqual(ui.mode, "enhance")
        self.assertAlmostEqual(ui.enh_skip_heal_ratio, 3 * combat_rules.ENH_SKIP_HEAL_RATIO)


if __name__ == "__main__":
    unittest.main()
