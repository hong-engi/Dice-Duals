"""전투 규칙 테스트 (화면 없이 실행).

피해 계산, 출혈, 빙결, 방어력 감소, 확률 횟수, 강화 확률과 천장(pity)을 확인한다.
수치는 테스트 안에서 직접 만든 유닛으로 계산하므로 게임 밸런스 숫자를 바꿔도 깨지지 않는다.
실행: python -m unittest discover -s tests
"""
import random
import sys
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cards import Tier  # noqa: E402
from combat import (  # noqa: E402
    _apply_armor_down,
    _apply_bleed,
    _apply_freeze,
    _chance_count,
    _damage_breakdown,
    _deal_damage,
    _tick_bleed,
)
from unit import DefenseProfile, Enemy  # noqa: E402
from upgrade_main import EnhanceGacha  # noqa: E402


def make_enemy(hp=100.0, armor=0.0, reduction=0.0, shield=0.0):
    e = Enemy(unit_id="e", name="테스트", max_hp=hp,
              defense=DefenseProfile(armor=armor, reduction_ratio=reduction))
    e.state.shield = shield
    return e


class DamageTest(unittest.TestCase):
    def test_order_is_reduction_then_armor_then_shield(self):
        e = make_enemy(hp=100, armor=10, reduction=0.5, shield=15)
        b = _damage_breakdown(e, 60)
        # 60 * 0.5 = 30, 갑옷 10 -> 20, 보호막 15 -> 5
        self.assertAlmostEqual(b["reduction_amount"], 30)
        self.assertAlmostEqual(b["armor_block"], 10)
        self.assertAlmostEqual(b["shield_block"], 15)
        self.assertAlmostEqual(b["final_damage"], 5)
        self.assertAlmostEqual(_deal_damage(e, 60), 5)
        self.assertAlmostEqual(e.hp, 95)
        self.assertAlmostEqual(e.state.shield, 0)

    def test_breakdown_matches_dealt_damage(self):
        rng = random.Random(7)
        for _ in range(200):
            armor, red, shield = rng.uniform(0, 30), rng.uniform(0, 0.9), rng.uniform(0, 40)
            raw = rng.uniform(0, 150)
            ignore = rng.random() < 0.3
            e = make_enemy(hp=1000, armor=armor, reduction=red, shield=shield)
            expected = _damage_breakdown(e, raw, ignore_defense=ignore)["final_damage"]
            self.assertAlmostEqual(_deal_damage(e, raw, ignore_defense=ignore), expected, places=6)

    def test_reduction_is_capped_at_95_percent(self):
        e = make_enemy(hp=1000, reduction=2.0)
        self.assertAlmostEqual(_damage_breakdown(e, 100)["final_damage"], 5)

    def test_ignore_defense_skips_armor_but_not_shield(self):
        e = make_enemy(hp=100, armor=50, reduction=0.5, shield=10)
        self.assertAlmostEqual(_deal_damage(e, 40, ignore_defense=True), 30)

    def test_armor_never_heals(self):
        e = make_enemy(hp=100, armor=50)
        self.assertEqual(_deal_damage(e, 10), 0.0)
        self.assertEqual(e.hp, 100)

    def test_lethal_damage_kills_and_dead_take_nothing(self):
        e = make_enemy(hp=20)
        _deal_damage(e, 50)
        self.assertEqual(e.hp, 0)
        self.assertFalse(e.is_alive)
        self.assertEqual(_deal_damage(e, 50), 0.0)


class BleedTest(unittest.TestCase):
    def test_bleed_ticks_for_its_turns_then_clears(self):
        e = make_enemy(hp=100, armor=50, shield=50)
        self.assertTrue(_apply_bleed(e, 10, 3))
        dealt = [_tick_bleed(e) for _ in range(4)]
        # 출혈은 갑옷과 보호막을 무시한다
        self.assertEqual(dealt, [10, 10, 10, 0])
        self.assertAlmostEqual(e.hp, 70)
        self.assertNotIn("bleed_turns", e.state.tags)

    def test_bleed_stacks_damage_and_keeps_longer_duration(self):
        e = make_enemy(hp=100)
        _apply_bleed(e, 5, 2)
        _apply_bleed(e, 7, 4)
        self.assertAlmostEqual(e.state.tags["bleed_damage"], 12)
        self.assertEqual(e.state.tags["bleed_turns"], 4)

    def test_invalid_bleed_is_ignored(self):
        e = make_enemy()
        self.assertFalse(_apply_bleed(e, 0, 3))
        self.assertFalse(_apply_bleed(e, 5, 0))
        self.assertEqual(e.state.tags, {})


class FreezeTest(unittest.TestCase):
    def test_freeze_blocks_action_until_turns_pass(self):
        e = make_enemy()
        self.assertTrue(_apply_freeze(e, 2))
        self.assertFalse(e.can_act())
        e.end_turn()
        self.assertFalse(e.can_act())
        e.end_turn()
        self.assertTrue(e.can_act())

    def test_freeze_keeps_longer_duration(self):
        e = make_enemy()
        _apply_freeze(e, 3)
        _apply_freeze(e, 1)
        self.assertEqual(e.state.frozen_turns, 3)

    def test_dead_unit_cannot_be_frozen(self):
        e = make_enemy(hp=1)
        _deal_damage(e, 10)
        self.assertFalse(_apply_freeze(e, 2))


class MiscRulesTest(unittest.TestCase):
    def test_armor_down_scales_all_defense(self):
        e = make_enemy(armor=20, reduction=0.4)
        e.defense.shield_power = 10
        _apply_armor_down(e, 0.25)
        self.assertAlmostEqual(e.defense.armor, 15)
        self.assertAlmostEqual(e.defense.reduction_ratio, 0.3)
        self.assertAlmostEqual(e.defense.shield_power, 7.5)

    def test_chance_count_whole_part_is_guaranteed_and_fraction_is_odds(self):
        rng = random.Random(1)
        self.assertEqual(_chance_count(2.0, rng), 2)
        n = 20000
        avg = sum(_chance_count(1.3, rng) for _ in range(n)) / n
        self.assertAlmostEqual(avg, 1.3, delta=0.02)


class EnhanceOddsTest(unittest.TestCase):
    def test_base_probs_sum_to_one_and_rarer_tiers_are_rarer(self):
        g = EnhanceGacha()
        self.assertEqual(len(g.base_probs), len(Tier))
        self.assertAlmostEqual(sum(g.base_probs), 1.0)
        for a, b in zip(g.base_probs, g.base_probs[1:]):
            self.assertGreater(a, b)

    def test_fresh_adjusted_probs_equal_base_probs(self):
        g = EnhanceGacha()
        for a, b in zip(g._adjusted_probs(), g.base_probs):
            self.assertAlmostEqual(a, b)

    def test_sampled_rates_match_base_probs(self):
        g = EnhanceGacha()
        random.seed(3)
        n = 40000
        counts = [0] * len(Tier)
        for _ in range(n):
            counts[g._sample_index(g.base_probs)] += 1
        for c, p in zip(counts, g.base_probs):
            self.assertAlmostEqual(c / n, p, delta=0.01)

    def test_pity_cap_forces_tier(self):
        g = EnhanceGacha()
        for tier, cap in enumerate(g.caps):
            g.reset_state()
            g.fail_counts[tier] = cap
            probs = g._adjusted_probs()
            self.assertAlmostEqual(sum(probs), 1.0)
            self.assertAlmostEqual(sum(probs[:tier]), 0.0, msg=f"tier {tier}")

    def test_never_exceeds_cap_without_hitting_tier(self):
        g = EnhanceGacha()
        random.seed(11)
        streak = [0] * len(Tier)
        for _ in range(5000):
            idx, _name = g.roll_with_probs(g._adjusted_probs())
            for t in range(len(Tier)):
                streak[t] = 0 if idx >= t else streak[t] + 1
                self.assertLessEqual(streak[t], g.caps[t] + 1, msg=f"tier {t}")

    def test_pity_raises_rare_odds(self):
        g = EnhanceGacha()
        base = g._adjusted_probs()[-1]
        g.fail_counts[-1] = g.caps[-1] - 1
        self.assertGreater(g._adjusted_probs(apply_forced_floor=False)[-1], base)

    def test_sample_index_with_rounding_gap_returns_top_nonzero_tier(self):
        g = EnhanceGacha()
        with mock.patch("upgrade_main.random.random", return_value=0.9999999):
            self.assertEqual(g._sample_index([0.5, 0.4999]), 1)

if __name__ == "__main__":
    unittest.main()
