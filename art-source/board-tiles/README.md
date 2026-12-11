# 보드 타일 생성 (Gemini 웹 일괄)

기획: [docs/board-pixel-redesign.md](../../docs/board-pixel-redesign.md). 칸 18종, 80×80px, 20색 팔레트.

## 폴더

- `manifest.json`: 타일 목록. 상태가 `미제작`인 것만 생성하고, 저장되면 `원본 수령`으로 바뀐다.
- `prompts/<id>.txt`: 칸마다 보내는 프롬프트.
- `attachments/`: 함께 보내는 그림.
  - `palette.png`: 20색 색표.
  - `current-board.png`: 지금 보드 그림 (`images/board/board2.png`를 **수정 없이 그대로** 복사). 지금 있는 칸 5개를 다시 그릴 때만 붙인다.
- `sources/<id>.png`: Gemini가 준 원본. **손대지 않는다.**

## 원칙

- 기준 그림은 원본 그대로 보낸다. 색을 줄이거나 직접 다시 그려서 보내지 않는다. 지저분한 원본은 그대로 붙이고, 깨끗하게 다시 그려 달라고 프롬프트에 적는다.
- 색 맞춤과 80px 축소는 **받은 원본에만** 한다 (`tools/pixelize.py`). 결과는 `images/board_px/tiles/`에 따로 저장되고 원본은 남는다.

## 맥에서 실행

처음 한 번: `npm install --prefix tools/tile-images` (playwright-core 설치)

```
scripts/gemini-tiles.sh --account 1,2
```

- Chrome 프로필은 Tourne-Sabre 것을 그대로 쓴다 (`~/git/Tourne-Sabre/tools/effect-images/.gemini-profile-N`). 경로가 다르면 `TOURNE_DIR=...`을 앞에 붙인다.
- 일부만: `--only tile-rest,tile-trap`, 다시 만들기: `--only tile-rest --overwrite --all`
- 확인만: `node tools/tile-images/gemini-batch.js --check --all`

받은 뒤:

```
python3 tools/pixelize.py --preview
```

팔레트 밖 색이 15%를 넘는 타일은 경고가 뜬다. 그 타일은 다시 생성하는 편이 낫다.
