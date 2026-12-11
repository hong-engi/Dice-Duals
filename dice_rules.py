"""주사위 굴리기 규칙 (화면과 무관).

충전 비율로 합계를 가중치 추첨하고, 합계를 주사위 두 개로 나눈다.
"""
import math
import random


def roll_weighted_total(charge_ratio: float, sigma: float = 1.2) -> int:
    """0~1 충전 비율을 0~12로 보고, 0/1은 2로 보정해 합계를 가중치로 뽑는다."""
    faces = list(range(2, 13))
    weights = []
    gauge_level = charge_ratio * 12.0
    if gauge_level < 2.0:
        gauge_level = 2.0

    for x in faces:
        weight = math.exp(-((x - gauge_level) ** 2) / (2 * sigma ** 2))
        weights.append(weight)

    return random.choices(faces, weights=weights)[0]


def _split_total_to_dice(total: int) -> tuple[int, int]:
    pairs: list[tuple[int, int]] = []
    for a in range(1, 7):
        b = total - a
        if 1 <= b <= 6:
            pairs.append((a, b))
    if not pairs:
        return 1, 1
    d1, d2 = random.choice(pairs)
    if random.random() < 0.5:
        return d1, d2
    return d2, d1


def throw_dice(charge_ratio: float, sigma: float = 1.2) -> tuple[int, int, int, bool]:
    """가중치 기반으로 주사위 2개를 굴리고 (주사위1, 주사위2, 합계, 더블여부)를 반환한다."""
    total = roll_weighted_total(charge_ratio, sigma=sigma)
    dice1, dice2 = _split_total_to_dice(total)
    return dice1, dice2, total, (dice1 == dice2)


def throw_dice_forced_total(total_hint: int) -> tuple[int, int, int, bool]:
    """디버그용: 지정 합계(1~12)를 강제로 던진다. 0/1은 2로 보정."""
    total = max(2, min(12, int(total_hint)))
    dice1, dice2 = _split_total_to_dice(total)
    return dice1, dice2, total, (dice1 == dice2)
