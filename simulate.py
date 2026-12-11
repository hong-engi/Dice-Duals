"""전투 승률 시뮬레이터 (화면 없이 실행).

실제 전투 규칙(CombatUI + combat_rules)을 그대로 돌리고, 애니메이션만 끈다.
플레이 방식은 단순한 자동 플레이다.
  - 시작 강화: 매번 가장 높은 등급 선택지를 고른다.
  - 전투: 손패 왼쪽 카드부터 내고, 공격은 사거리 안의 첫 번째 적을 노린다.
실제 사람보다 약한 플레이라서, 승률은 "최소한 이 정도"로 보면 된다.

예시:
  python simulate.py                         # 적 1~4마리, 각 50판
  python simulate.py --battles 200 --enemies 2 3 --types Wolf Mage
  python simulate.py --rolls 0 5 10          # 시작 강화 횟수별 비교
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import combat_rules  # noqa: E402
import combat_ui  # noqa: E402


def run_battle(seed: int, enemies: int, types: list[str] | None, rolls: int | None, max_turns: int) -> dict:
    kwargs = dict(seed=seed, encounter_enemy_count=enemies)
    if types:
        kwargs["encounter_enemy_types"] = list(types)
        extra = {**combat_rules.BOSS_ARCHETYPES, **combat_rules.ELITE_ARCHETYPES}
        extra_keys = {k.lower() for k in extra}
        if any(str(t).lower() in extra_keys for t in types):
            kwargs["unit_archetypes"] = {**combat_rules.DEFAULT_UNIT_ARCHETYPES, **extra}
    if rolls is not None:
        kwargs["forced_start_enhance_rolls"] = rolls
    ui = combat_ui.CombatUI(**kwargs)
    ui.running = False  # 애니메이션 건너뛰기
    with contextlib.redirect_stdout(io.StringIO()):
        if ui.mode == "enhance":
            ui.enh_auto = True
            ui._run_auto_enhance()
        while not ui.game_over and ui.turn <= max_turns:
            guard = 0
            while ui.actions_left > 0 and ui.rt.hand and not ui.game_over and guard < 50:
                guard += 1
                ui._play_card(0)
                hits = 0
                # 연타 카드는 맞힐 때마다 다음 타격을 기다리므로 끝날 때까지 대상을 고른다.
                while ui.pending_attack is not None and not ui.game_over and hits < 50:
                    hits += 1
                    targets = ui._in_range_enemies(ui.pending_attack.attack_range)
                    if not targets:
                        ui._cancel_pending_attack()
                        break
                    ui._resolve_pending_attack_target(targets[0])
                    ui._check_end()
                ui._check_end()
            if ui.game_over:
                break
            if ui.pending_attack is not None:
                ui._cancel_pending_attack()
            turn_before = ui.turn
            ui._end_player_turn()
            if ui.turn == turn_before and not ui.game_over:
                raise RuntimeError(f"턴이 넘어가지 않음 (seed {seed}, phase {ui.phase})")
    return {
        "win": bool(ui.game_over and ui.win),
        "timeout": not ui.game_over,
        "turns": int(ui.turn),
        "hp_left": max(0.0, float(ui.player.hp)) / max(1.0, float(ui.player.max_hp)),
    }


def summarize(rows: list[dict]) -> str:
    n = len(rows)
    wins = [r for r in rows if r["win"]]
    timeouts = sum(r["timeout"] for r in rows)
    win_turns = [r["turns"] for r in wins]
    turns_txt = f"{statistics.mean(win_turns):5.1f} (중앙 {statistics.median(win_turns):.0f})" if win_turns else "    -"
    hp_txt = f"{statistics.mean(r['hp_left'] for r in wins) * 100:5.1f}%" if wins else "    -"
    return f"승률 {len(wins) / n * 100:5.1f}%  승리 턴 {turns_txt}  남은 HP {hp_txt}  시간초과 {timeouts}"


def main() -> None:
    p = argparse.ArgumentParser(description="Dice Duals 전투 승률 시뮬레이터")
    p.add_argument("--battles", type=int, default=50, help="조건마다 돌릴 판 수")
    p.add_argument("--enemies", type=int, nargs="+", default=[1, 2, 3, 4], help="적 수 목록")
    p.add_argument("--types", nargs="*", default=None, help="적 종류 고정 (Wolf, Archer, Mage, 보스 WolfAlpha)")
    p.add_argument("--rolls", type=int, nargs="*", default=None, help="시작 강화 횟수 목록 (기본: 40~60회 중 랜덤, CombatConfig 기본값)")
    p.add_argument("--max-turns", type=int, default=60, help="이 턴을 넘기면 시간초과로 센다")
    p.add_argument("--seed", type=int, default=0, help="첫 시드 (판마다 1씩 증가)")
    args = p.parse_args()

    rolls_list = args.rolls if args.rolls else [None]
    print(f"판 수 {args.battles}, 적 종류 {args.types or '랜덤'}, 최대 {args.max_turns}턴")
    for rolls in rolls_list:
        if rolls is not None:
            print(f"\n시작 강화 {rolls}회")
        for enemies in args.enemies:
            t0 = time.time()
            rows = [run_battle(args.seed + i, enemies, args.types, rolls, args.max_turns) for i in range(args.battles)]
            print(f"  적 {enemies}마리: {summarize(rows)}  ({time.time() - t0:.1f}초)")


if __name__ == "__main__":
    main()
