#!/usr/bin/env node
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {
  parseArgs: parseCommonArgs,
  attachmentPaths,
  sleep,
  askTerminal,
  writeNormalizedPng,
  findVisibleLocator,
  fetchImageInPage,
  runBatch,
} = require('./batch-common');
const { keyOutBackground } = require('./background');

const DEFAULT_PROFILE_DIR = path.join(__dirname, '.chatgpt-profile');
const DEFAULT_URL = 'https://gemini.google.com/app';
const IMAGE_REQUEST = '아래 지시에 맞는 이미지를 한 장 생성해 주세요. 설명 글 없이 이미지만 출력합니다.';
// Leave bottom / bottom-right padding so Gemini's forced sparkle watermark lands on empty background.
// Avoid mentioning "logo" or "watermark" so the model does not draw one itself.
const WATERMARK_MARGIN = '콘텐츠 전체를 캔버스 중앙 위쪽에 배치하고, 하단 15~20%와 우측 하단 모서리는 아무것도 그리지 않은 완전한 빈 여백으로 남겨 주세요.';
// Naming a background colour or a checkerboard here makes Nano Banana 3 paint it, so ask for alpha only.
const DEFAULT_PREFIX = [
  IMAGE_REQUEST,
  '배경은 완전히 투명하게 비운 투명 배경 PNG(알파 채널)로 만들어 주세요.',
  WATERMARK_MARGIN,
].join(' ');
// For models without alpha output.
const MAGENTA_PREFIX = [
  IMAGE_REQUEST,
  '투명 배경은 만들 수 없으니 배경 전체를 순수 마젠타(#FF00FF) 한 가지 색으로 평평하게 칠해 주세요. 체크무늬, 그라데이션, 그림자는 넣지 않습니다.',
  WATERMARK_MARGIN,
].join(' ');

const COMPOSER_SELECTORS = [
  'rich-textarea div.ql-editor[contenteditable="true"]',
  'div.ql-editor[contenteditable="true"]',
  'div[role="textbox"][contenteditable="true"][aria-label*="Gemini"]',
];

const RATE_LIMIT_PATTERNS = [
  /limit/i,
  /try again later/i,
  /something went wrong/i,
  /한도/,
  /나중에 다시/,
  /문제가 발생/,
  /다시 시도/,
];

function printHelp() {
  console.log(`
Dice-Duals 보드 타일 → Gemini 웹 자동화 스크립트

사용법:
  node tools/tile-images/gemini-batch.js --cdp http://127.0.0.1:9222 [옵션]

옵션 (chatgpt-batch.js와 같음):
  --dry-run                실행하지 않고 처리 대상 목록만 출력
  --check                  브라우저 없이 Web UI 등록 필드·파일 검사
  --only <id1,id2,...>     지정한 ID만 처리
  --priority <A,B,C>       우선순위 필터
  --status <상태>          manifest 상태 필터 (기본값: 미제작)
  --all                    상태 필터 무시
  --limit <N>              최대 N개 항목만 처리
  --overwrite              sources/<ID>.png가 이미 있어도 다시 생성
  --delay <초>             항목 간 대기 시간 (기본값: 10)
  --timeout <초>           이미지 생성 완료 대기 최대 시간 (기본값: 240)
  --no-new-chat            항목마다 새 채팅을 열지 않고 현재 채팅에서 계속 진행
  --max-restarts <N>       시간 초과 시 새로고침 후 새 채팅에서 다시 시도할 횟수 (기본값: 2)
  --send-only              프롬프트 전송만 하고 결과 이미지 자동 저장은 생략
  --update-manifest        저장 성공 시 manifest.json의 status를 '원본 수령'으로 갱신
  --url <URL>              새 채팅 주소 (기본값: 연결한 탭의 계정 기준 /u/N/app, 없으면 ${DEFAULT_URL})
  --profile <경로>         --cdp 없이 실행할 때 Chrome 프로필 폴더
  --workers <N>            Chrome(계정)마다 동시에 돌릴 창 수 (기본값: 1, 2 이상은 --cdp 필요)
  --cdp <URL>              이미 실행 중인 Chrome CDP 주소에 연결 (쉼표로 여러 개, 예: http://127.0.0.1:9222)
  --executable-path <경로> Chrome 실행 파일 직접 지정

Gemini 전용 옵션:
  --prefix <문장>          프롬프트 앞에 붙일 이미지 생성 지시 (기본값: "${DEFAULT_PREFIX}")
  --no-prefix              프롬프트 파일 내용만 그대로 전송
  --magenta                투명 배경 대신 마젠타 단색 배경을 요청 (투명 출력이 안 되는 모델용)
  --keep-background        배경을 지우지 않고 받은 그대로 저장 (기본값: 투명하게 오지 않았으면 테두리 배경색을 지우고 원본은 sources/raw/에 보존)
  --bg-tolerance <N>       배경색으로 볼 채널별 최대 차이 (기본값: 48)
  --front                  시작할 때 Gemini 탭을 앞으로 가져옴 (기본값: 창을 건드리지 않음)
  -h, --help               도움말 출력

백그라운드 실행:
  Chrome을 \`npm run chrome:gemini --prefix tools/tile-images\`로 띄우면 창이 다른 데스크톱(Space)에 있거나
  다른 창 뒤에 있어도 동작합니다. Gemini 탭은 그 창에서 선택된 탭이어야 합니다.
`.trim());
}

const GEMINI_ARGS = {
  '--prefix': (opts, next) => {
    opts.prefix = next();
  },
  '--no-prefix': (opts) => {
    opts.prefix = '';
  },
  '--magenta': (opts) => {
    opts.prefix = MAGENTA_PREFIX;
  },
  '--keep-background': (opts) => {
    opts.keyBackground = false;
  },
  '--bg-tolerance': (opts, next) => {
    const n = Number.parseInt(next(), 10);
    if (!Number.isFinite(n) || n < 1 || n > 255) throw new Error('--bg-tolerance 값은 1~255 정수여야 합니다.');
    opts.bgTolerance = n;
  },
  '--workers': (opts, next) => {
    const n = Number(next());
    if (!Number.isInteger(n) || n < 1) throw new Error('--workers 값은 1 이상의 정수여야 합니다.');
    opts.workers = n;
  },
  '--front': (opts) => {
    opts.noFront = false;
  },
};

// Everything below drives the page through DOM calls inside page.evaluate. Playwright's click()/fill()
// wait for requestAnimationFrame stability, which never comes while the Chrome window sits on another
// macOS Space or behind other windows, so they would hang in a background run.

// Gemini sometimes answers with two options and asks which one is more useful. The chat stays blocked
// until one is picked, so pick the first option whose image has loaded; it then becomes the normal reply.
// Buttons are matched by label because the panel's element names are not known to be stable.
async function pickComparisonOption(page, allowWithoutImage) {
  return page.evaluate((allowEmpty) => {
    const label = /(대답|답변|응답)이 더 (유용|좋|마음)|response is (more helpful|more useful|better)|prefer this response/i;
    const matches = Array.from(document.querySelectorAll('button, [role="button"]')).filter((b) => {
      const text = (b.innerText || b.getAttribute('aria-label') || '').trim();
      return text.length <= 60 && label.test(text) && b.getClientRects().length > 0;
    });
    const buttons = matches.filter((b) => !matches.some((other) => other !== b && b.contains(other)));
    if (buttons.length < 2) return { active: false, picked: 0 };

    const hasImage = (btn) => {
      let card = btn;
      while (card.parentElement && !buttons.some((b) => b !== btn && card.parentElement.contains(b))) card = card.parentElement;
      return Array.from(card.querySelectorAll('img')).some((img) => img.complete && img.naturalWidth >= 256 && img.naturalHeight >= 256);
    };
    const enabled = buttons.filter((b) => !b.disabled && b.getAttribute('aria-disabled') !== 'true');
    const choice = enabled.find(hasImage) || (allowEmpty ? enabled[0] : null);
    if (!choice) return { active: true, picked: 0 };
    choice.click();
    return { active: true, picked: buttons.indexOf(choice) + 1 };
  }, allowWithoutImage).catch(() => ({ active: false, picked: 0 }));
}

// The composer is visible before Gemini's paste handler works, so an image pasted during load is lost.
async function waitForPageLoad(page, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const settled = await page.evaluate(() => {
      const nav = performance.getEntriesByType('navigation')[0];
      return document.readyState === 'complete' && (!nav || performance.now() - nav.loadEventEnd > 1500);
    }).catch(() => false);
    if (settled) return;
    await sleep(300);
  }
}

async function ensureReadyForPrompt(page, targetUrl) {
  await waitForPageLoad(page);
  // A comparison left over from an earlier item or run would block the next prompt.
  for (let i = 0; i < 5 && (await pickComparisonOption(page, true)).active; i += 1) await sleep(2000);

  const composer = await findVisibleLocator(page, COMPOSER_SELECTORS, 6000);
  if (composer) return composer;

  console.log('\n[대기] Gemini 입력창이 보이지 않습니다.');
  console.log('       로그인 또는 보안 확인이 필요하면 브라우저 창에서 직접 완료해 주세요.');
  console.log(`       (필요 시 이동 주소: ${targetUrl})`);

  while (true) {
    const ans = await askTerminal('완료되면 Enter를 누르세요 (종료하려면 q 입력): ');
    if (ans.toLowerCase() === 'q') {
      throw new Error('USER_ABORT');
    }
    const found = await findVisibleLocator(page, COMPOSER_SELECTORS, 3000);
    if (found) return found;
    console.log('아직 입력창이 보이지 않습니다. 브라우저 상태를 확인한 뒤 다시 Enter를 눌러 주세요.');
  }
}

async function readAttachmentState(page) {
  return page.evaluate(() => {
    const root = document.querySelector('input-container') || document;
    const previews = Array.from(root.querySelectorAll('uploader-file-preview'));
    const ready = previews.every((p) => {
      if (p.querySelector('mat-progress-spinner, mat-progress-bar, [role="progressbar"]')) return false;
      const img = p.querySelector('img');
      return !img || (img.complete && img.naturalWidth > 0);
    });
    return { count: previews.length, ready };
  }).catch(() => ({ count: 0, ready: false }));
}

async function waitForAttachments(page, expected, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const state = await readAttachmentState(page);
    if (state.count === expected && state.ready) return true;
    await sleep(300);
  }
  return false;
}

async function readComposerText(composer) {
  return composer.evaluate((el) => (el.innerText || '').trim()).catch(() => '');
}

async function clearComposer(page, composer) {
  for (let round = 0; round < 5; round += 1) {
    const removed = await page.evaluate(() => {
      const root = document.querySelector('input-container') || document;
      const btns = Array.from(root.querySelectorAll('uploader-file-preview button[aria-label], button[aria-label="첨부파일 닫기"]'))
        .filter((b) => /닫기|삭제|제거|Remove|Close|Delete/i.test(b.getAttribute('aria-label') || ''));
      btns.forEach((b) => b.click());
      return btns.length;
    }).catch(() => 0);
    if (!removed) break;
    await sleep(500);
  }

  if ((await readComposerText(composer)).length > 0) {
    await composer.evaluate((el) => {
      el.focus();
      document.execCommand('selectAll');
      document.execCommand('delete');
    }).catch(() => {});
  }
}

async function pasteImage(composer, imagePath) {
  const base64 = fs.readFileSync(imagePath).toString('base64');
  await composer.evaluate((el, { b64, name }) => {
    el.focus();
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
    const dt = new DataTransfer();
    dt.items.add(new File([bytes], name, { type: 'image/png' }));
    el.dispatchEvent(new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: dt }));
  }, { b64: base64, name: path.basename(imagePath) });
}

async function dropImage(page, imagePath) {
  const base64 = fs.readFileSync(imagePath).toString('base64');
  await page.evaluate(({ b64, name }) => {
    const target = document.querySelector('input-area-v2') || document.querySelector('input-container');
    if (!target) return;
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
    const dt = new DataTransfer();
    dt.items.add(new File([bytes], name, { type: 'image/png' }));
    for (const type of ['dragenter', 'dragover', 'drop']) {
      target.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: dt }));
    }
  }, { b64: base64, name: path.basename(imagePath) });
}

// 일부 계정의 새 Gemini 화면은 스크립트가 만든 붙여넣기 이벤트를 무시한다.
// 그때는 입력창의 「업로드 및 도구」 메뉴에서 「파일」을 눌러 파일 선택 창으로 올린다.
async function uploadViaMenu(page, imagePath) {
  const menuButton = page.locator(
    'input-area-v2 button[aria-label*="업로드"], input-container button[aria-label*="업로드"], input-area-v2 button[aria-label*="Upload" i]'
  ).first();
  // 배치 창에서는 Playwright의 실제 클릭이 동작 가능 대기에서 시간 초과되는 일이 있어 DOM 클릭을 보낸다.
  let step = '업로드 및 도구 버튼';
  try {
    await menuButton.dispatchEvent('click', {}, { timeout: 5000 });
    step = '파일 메뉴 항목';
    const fileItem = page.locator('[role=menuitem], .cdk-overlay-pane button')
      .filter({ hasText: /파일|Upload files/i })
      .filter({ hasNotText: /Drive/ })
      .first();
    await fileItem.waitFor({ state: 'attached', timeout: 5000 });
    step = '파일 선택 창';
    const [chooser] = await Promise.all([
      page.waitForEvent('filechooser', { timeout: 8000 }),
      fileItem.dispatchEvent('click', {}, { timeout: 5000 }),
    ]);
    await chooser.setFiles(imagePath);
  } catch (err) {
    await page.keyboard.press('Escape').catch(() => {});
    throw new Error(`${step}: ${err.message.split('\n').slice(0, 4).join(' / ')}`);
  }
}

async function attachImages(page, composer, imagePaths) {
  for (let i = 0; i < imagePaths.length; i += 1) {
    let attached = false;
    for (let attempt = 0; attempt < 2 && !attached; attempt += 1) {
      // Paste again only if nothing appeared; a preview that is still uploading just needs time.
      if ((await readAttachmentState(page)).count === i) await pasteImage(composer, imagePaths[i]).catch(() => {});
      attached = await waitForAttachments(page, i + 1, 8000);
    }
    if (attached) continue;
    if ((await readAttachmentState(page)).count === i) {
      console.log('   붙여넣기 첨부가 안 되어 업로드 메뉴로 올립니다.');
      await uploadViaMenu(page, imagePaths[i]).catch((err) => console.warn(`   [주의] 업로드 메뉴 실패: ${err.message.split('\n')[0]}`));
    }
    if (await waitForAttachments(page, i + 1, 30000)) continue;
    if ((await readAttachmentState(page)).count === i) {
      await dropImage(page, imagePaths[i]).catch(() => {});
    }
    if (await waitForAttachments(page, i + 1, 30000)) continue;
    await clearComposer(page, composer);
    throw new Error(`이미지 ${i + 1}/${imagePaths.length}개 첨부가 확인되지 않아 전송을 중단했습니다.`);
  }
}

async function fillPrompt(page, composer, promptText) {
  const minLen = Math.min(20, promptText.trim().length);
  const filled = async () => (await readComposerText(composer)).length >= minLen;

  await composer.evaluate((el, text) => {
    el.focus();
    const sel = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(el);
    range.collapse(false);
    sel.removeAllRanges();
    sel.addRange(range);
    document.execCommand('insertText', false, text);
  }, promptText).catch(() => {});
  if (await filled()) return;

  await composer.evaluate((el) => el.focus()).catch(() => {});
  await page.keyboard.insertText(promptText);
  if (await filled()) return;

  throw new Error('프롬프트를 입력창에 넣지 못했습니다.');
}

async function snapshotConversation(page) {
  return page.evaluate(() => ({
    ids: Array.from(document.querySelectorAll('.conversation-container')).map((c) => c.id).filter(Boolean),
    responseCount: document.querySelectorAll('model-response').length,
    imgSrcs: Array.from(document.querySelectorAll('model-response img')).map((img) => img.currentSrc || img.src).filter(Boolean),
  }));
}

async function clickSend(page, composer, baseline, timeoutMs = 60000) {
  const isSent = () => page.evaluate((base) => {
    const ids = Array.from(document.querySelectorAll('.conversation-container')).map((c) => c.id);
    return ids.some((id) => id && !base.ids.includes(id))
      || document.querySelectorAll('model-response').length > base.responseCount;
  }, baseline).catch(() => false);

  const deadline = Date.now() + timeoutMs;
  let attempts = 0;
  while (Date.now() < deadline) {
    const clicked = await page.evaluate(() => {
      const root = document.querySelector('input-container') || document;
      const btn = Array.from(root.querySelectorAll('button[aria-label]')).find((b) => {
        const label = b.getAttribute('aria-label') || '';
        return /메시지 보내기|Send message|^보내기$|^Send$/i.test(label) && b.getClientRects().length > 0;
      });
      if (!btn || btn.disabled || btn.getAttribute('aria-disabled') === 'true') return false;
      btn.click();
      return true;
    }).catch(() => false);

    if (clicked) {
      attempts += 1;
      const confirmDeadline = Date.now() + 10000;
      while (Date.now() < confirmDeadline) {
        if (await isSent()) return;
        await sleep(400);
      }
      if (attempts >= 3) break;
    }
    await sleep(500);
  }
  if (await isSent()) return;
  if ((await readComposerText(composer)).length === 0 && (await readAttachmentState(page)).count === 0) return;
  throw new Error('전송 버튼이 활성화되지 않았거나 전송이 확인되지 않았습니다 (첨부 업로드가 끝나지 않았을 수 있습니다).');
}

async function inspectLatestResponse(page, baseline) {
  return page.evaluate((base) => {
    const baseIds = new Set(base.ids);
    const baseSrcs = new Set(base.imgSrcs);
    const containers = Array.from(document.querySelectorAll('.conversation-container'));
    const fresh = containers.filter((c) => c.id && !baseIds.has(c.id));
    const responses = Array.from(document.querySelectorAll('model-response'));
    let resp = null;
    if (fresh.length > 0) resp = fresh[fresh.length - 1].querySelector('model-response');
    if (!resp && responses.length > base.responseCount) resp = responses[responses.length - 1];

    const root = document.querySelector('input-container') || document;
    const streaming = Array.from(root.querySelectorAll('button[aria-label]')).some((b) => {
      const label = b.getAttribute('aria-label') || '';
      return /중지|Stop/i.test(label) && b.getClientRects().length > 0;
    });

    if (!resp) return { hasResponse: false, streaming, finished: false, pendingImage: false, images: [], text: '' };

    const images = [];
    for (const img of resp.querySelectorAll('generated-image img, single-image img')) {
      const src = img.currentSrc || img.src || '';
      if (!src || baseSrcs.has(src) || src.startsWith('data:image/svg')) continue;
      if (!img.complete || img.naturalWidth < 256 || img.naturalHeight < 256) continue;
      images.push({ src, alt: img.alt || '', width: img.naturalWidth, height: img.naturalHeight });
    }
    const pendingImage = images.length === 0 && Boolean(resp.querySelector('generated-image, single-image'));
    const finished = Boolean(resp.querySelector(
      'thumb-up-button, button[aria-label*="마음에 들어요"], button[aria-label*="Good response"]'
    ));
    return {
      hasResponse: true,
      streaming,
      finished,
      pendingImage,
      images,
      text: (resp.innerText || '').trim().slice(0, 400),
    };
  }, baseline);
}

async function waitForGeneratedImage(page, baseline, timeoutSec) {
  let deadline = Date.now() + timeoutSec * 1000;
  let comparisonPicked = false;
  let stablePolls = 0;
  let noImagePolls = 0;
  let lastImg = null;
  let polls = 0;

  while (Date.now() < deadline) {
    polls += 1;
    const comparison = await pickComparisonOption(page, false);
    if (comparison.active) {
      if (comparison.picked && !comparisonPicked) {
        comparisonPicked = true;
        console.log(`   두 응답 비교 화면이 떠서 옵션 ${comparison.picked === 1 ? 'A' : 'B'}를 선택했습니다.`);
        // The chosen reply is rendered again, so leave time for it even near the limit.
        deadline = Math.max(deadline, Date.now() + 60000);
      }
      stablePolls = 0;
      noImagePolls = 0;
      lastImg = null;
      await sleep(2000);
      continue;
    }

    const state = await inspectLatestResponse(page, baseline).catch(() => null);

    if (state && state.images.length > 0) {
      const candidate = state.images[state.images.length - 1];
      if (!state.streaming && lastImg && lastImg.src === candidate.src) {
        stablePolls += 1;
      } else {
        stablePolls = state.streaming ? 0 : 1;
      }
      lastImg = candidate;
      if (stablePolls >= 2) return { status: 'ok', image: candidate };
    } else if (state && state.finished && !state.streaming && !state.pendingImage) {
      noImagePolls += 1;
      // The image element can mount a moment after the reply's action buttons.
      if (noImagePolls >= 4) {
        const limited = RATE_LIMIT_PATTERNS.some((re) => re.test(state.text));
        return {
          status: 'noimage',
          message: `${limited ? '한도·오류로 보이는 응답' : '이미지 없이 끝난 응답'}: ${state.text.replace(/\s+/g, ' ').slice(0, 200)}`,
        };
      }
    }

    if (polls % 15 === 0 && state) {
      console.log(`   [상태] 응답=${state.hasResponse}, streaming=${state.streaming}, 완료=${state.finished}, 이미지=${state.images.length}개`);
    }
    await sleep(2000);
  }

  if (lastImg) return { status: 'ok', image: lastImg };
  return { status: 'timeout', message: `${timeoutSec}초 내에 생성된 이미지를 찾지 못했습니다.` };
}

// Gemini revokes the generated image's blob: URL right after the <img> decodes it, so fetch() fails;
// the decoded pixels are still on the element and copy out losslessly through a same-origin canvas.
// The script is sent as a string because a serialized function cannot reference keyOutBackground.
async function readImagePixels(page, src, keyOptions) {
  const result = await page.evaluate(`(async () => {
    ${keyOutBackground.toString()}
    const imgSrc = ${JSON.stringify(src)};
    const keyOptions = ${JSON.stringify(keyOptions || null)};
    let img = Array.from(document.querySelectorAll('model-response img'))
      .find((el) => (el.currentSrc || el.src) === imgSrc);
    if (!img && imgSrc.startsWith('data:')) {
      img = new Image();
      img.src = imgSrc;
      await img.decode();
    }
    if (!img || !img.complete || !img.naturalWidth) throw new Error('생성 이미지 요소를 찾지 못했습니다.');
    const canvas = document.createElement('canvas');
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    const strip = (url) => url.slice(url.indexOf(',') + 1);
    const raw = strip(canvas.toDataURL('image/png'));
    if (!keyOptions) return { raw, keyed: null, key: null };
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const key = keyOutBackground(imageData.data, canvas.width, canvas.height, keyOptions);
    ctx.putImageData(imageData, 0, 0);
    return { raw, keyed: strip(canvas.toDataURL('image/png')), key };
  })()`);
  return {
    raw: Buffer.from(result.raw, 'base64'),
    keyed: result.keyed ? Buffer.from(result.keyed, 'base64') : null,
    key: result.key,
  };
}

async function captureGeneratedImage(page, src, keyOptions) {
  try {
    return await readImagePixels(page, src, keyOptions);
  } catch (err) {
    if (src.startsWith('blob:')) throw err;
    const fetched = await fetchImageInPage(page, src);
    return readImagePixels(page, `data:image/png;base64,${fetched.toString('base64')}`, keyOptions);
  }
}

function saveCapture(capture, outputPath) {
  if (!capture.keyed) return writeNormalizedPng(capture.raw, outputPath);
  writeNormalizedPng(capture.raw, path.join(path.dirname(outputPath), 'raw', path.basename(outputPath)));
  return writeNormalizedPng(capture.keyed, outputPath);
}

function describeKey(key) {
  if (!key) return '';
  if (key.skipped === 'already-transparent') return `투명 배경으로 받음 (옅은 찌꺼기 ${key.removed}px 정리), 원본은 sources/raw/`;
  if (key.skipped) return `배경 제거 생략 (${key.skipped})`;
  const colours = key.palette.map((c) => `rgb(${c.join(',')})`).join(' ');
  return `불투명 배경으로 받아 ${key.removed}px 투명 처리 (${colours}), 원본은 sources/raw/`;
}

async function restartInNewChat(page, opts) {
  await page.reload({ waitUntil: 'domcontentloaded', timeout: 60000 }).catch(() => {});
  await page.goto(opts.url, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await ensureReadyForPrompt(page, opts.url);
}

async function runItem(page, entry, opts) {
  const { refPath, outputPath } = entry;
  const fileText = fs.readFileSync(entry.promptPath, 'utf8').trim();
  const promptText = opts.prefix ? `${opts.prefix}\n\n${fileText}` : fileText;

  if (opts.newChat) {
    await page.goto(opts.url, { waitUntil: 'domcontentloaded' });
  }

  const composer = await ensureReadyForPrompt(page, opts.url);
  await clearComposer(page, composer);
  const baseline = await snapshotConversation(page);

  const images = attachmentPaths(entry);
  try {
    await attachImages(page, composer, images);
  } catch (err) {
    // 오래 열린 탭에서는 업로드 메뉴가 빈 채로 열리는 일이 있어, 재시도 전에 새로고침한다.
    await restartInNewChat(page, opts).catch(() => {});
    throw err;
  }
  await fillPrompt(page, composer, promptText);
  if (!(await waitForAttachments(page, images.length, 30000))) {
    await clearComposer(page, composer);
    throw new Error(`프롬프트 입력 후 첨부 ${images.length}장이 확인되지 않아 전송을 중단했습니다.`);
  }
  await clickSend(page, composer, baseline);

  if (opts.sendOnly) {
    return { outcome: 'sent' };
  }

  console.log('   생성 대기 중...');
  const result = await waitForGeneratedImage(page, baseline, opts.timeoutSec);

  if (result.status === 'timeout' && (entry.autoRestarts || 0) < opts.maxRestarts) {
    entry.autoRestarts = (entry.autoRestarts || 0) + 1;
    console.warn(`   [주의] ${result.message}`);
    console.warn(`   Gemini를 새로고침하고 새 채팅에서 다시 시작합니다 (${entry.autoRestarts}/${opts.maxRestarts}).`);
    await restartInNewChat(page, opts);
    return { outcome: 'retry' };
  }

  if (result.status !== 'ok') {
    console.warn(`   [주의] ${result.message}`);
    const autoRetry = (entry.autoRestarts || 0) < opts.maxRestarts;
    if (autoRetry && !process.stdin.isTTY) entry.autoRestarts = (entry.autoRestarts || 0) + 1;
    const ans = await askTerminal(
      '   브라우저에서 직접 확인 후 선택하세요 [r: 재시도 / d: 수동 저장 완료로 계속 / s: 건너뛰기 / q: 종료]: ',
      autoRetry ? 'r' : 's'
    );
    const key = ans.toLowerCase();
    if (key === 'q') throw new Error('USER_ABORT');
    if (key === 'r') {
      if (result.status === 'noimage' && !opts.newChat) await restartInNewChat(page, opts);
      return { outcome: 'retry' };
    }
    if (key === 'd' && fs.existsSync(outputPath)) {
      return { outcome: 'saved', info: { bytes: fs.statSync(outputPath).size, format: 'manual', converted: false } };
    }
    return { outcome: 'skipped' };
  }

  let image = result.image;
  for (let attempt = 1; ; attempt += 1) {
    try {
      const capture = await captureGeneratedImage(page, image.src, opts.keyBackground ? { tolerance: opts.bgTolerance } : null);
      if (capture.raw.length < 1024) throw new Error(`다운로드한 이미지 크기가 너무 작습니다 (${capture.raw.length} bytes).`);
      const info = saveCapture(capture, outputPath);
      const note = describeKey(capture.key);
      if (note) console.log(`   ${note}`);
      return { outcome: 'saved', info, image };
    } catch (err) {
      if (attempt >= 3) throw err;
      console.warn(`   [재시도] 이미지 저장 실패 (${err.message}), 다시 찾는 중...`);
      await sleep(1500);
      const state = await inspectLatestResponse(page, baseline).catch(() => null);
      if (state && state.images.length > 0) image = state.images[state.images.length - 1];
    }
  }
}

async function main() {
  const opts = parseCommonArgs(
    process.argv.slice(2),
    { url: DEFAULT_URL, profileDir: DEFAULT_PROFILE_DIR, extra: { prefix: DEFAULT_PREFIX, noFront: true, keyBackground: true, bgTolerance: 48 } },
    GEMINI_ARGS
  );
  if (opts.help) {
    printHelp();
    return;
  }
  await runBatch(opts, {
    origin: 'https://gemini.google.com',
    prepare(page, runOpts) {
      if (runOpts.urlExplicit) return;
      const m = page.url().match(/^https:\/\/gemini\.google\.com(\/u\/\d+)?\//);
      if (m) runOpts.url = `https://gemini.google.com${m[1] || ''}/app`;
    },
    ensureReadyForPrompt,
    runItem,
  });
}

if (require.main === module) {
  main().catch((err) => {
    console.error(err.message || err);
    process.exit(1);
  });
}

module.exports = { captureGeneratedImage, readImagePixels, saveCapture, ensureReadyForPrompt, clearComposer, attachImages, fillPrompt, readAttachmentState, readComposerText };
