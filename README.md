# Dice Duals

주사위를 굴려 보드 위를 움직이고, 카드를 강화하며 적과 싸우는 pygame 게임입니다.

## 실행

```bash
pip install -r requirements.txt
python game.py          # 보드 + 전투
python game.py --fast   # 애니메이션을 거의 없애고 빠르게 확인
```

다른 폴더에서 `python 경로/game.py`로 실행해도 `cards.json`, `card_definitions.json`을 저장소 폴더에서 찾습니다.

## 파일

| 파일 | 내용 |
| --- | --- |
| `game.py` | 메인 진입점. 보드 진행과 전투 연결 |
| `dice_rules.py` | 주사위 합계 추첨 규칙 |
| `board_draw.py` | 보드 화면 색, 글꼴, 패널, 버튼 그리기 |
| `combat_ui.py` | 전투 화면(pygame)과 강화 선택 화면 |
| `combat_rules.py` | 전투 진행과 강화 선택 규칙 (CombatUI가 상속) |
| `combat.py` | 전투 규칙과 콘솔용 전투(`python combat.py`) |
| `cards.py` | 카드 상태, 강화 엔진, 카드 이미지 렌더링 |
| `unit.py` | 플레이어, 적, 동료 유닛 |
| `upgrade_main.py`, `upgrade_gui.py` | 강화 가챠 콘솔/tkinter 도구 |
| `simulate.py` | 전투 승률 시뮬레이터 |
| `visualize_card.py` | 카드 한 장을 이미지로 렌더링해 확인 |
| `image_coord_finder.py` | 이미지 위 좌표를 찾는 tkinter 도구 |
| `cards.json` | 시작 카드 |
| `card_definitions.json` | 카드 강화 단계와 표시 설정 |

## 테스트

```bash
python -m unittest discover -s tests
```

## 승률 시뮬레이터

실제 전투 규칙을 화면 없이 반복해서 적 수별 승률, 승리까지 걸린 턴, 남은 HP를 보여 줍니다.
자동 플레이는 왼쪽 카드부터 내고 가장 가까운 적을 노리는 단순한 방식이라, 승률은 하한선으로 보면 됩니다.

```bash
python simulate.py                                  # 적 1~4마리, 각 50판
python simulate.py --battles 500 --enemies 3 4 5    # 판 수와 적 수 지정
python simulate.py --rolls 0 10 20 --enemies 3      # 시작 강화 횟수별 비교
python simulate.py --types Wolf Mage                # 적 종류 고정
python simulate.py --types WolfAlpha --enemies 1     # 보스(늑대 우두머리) 승률
```
