'use strict';

const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const { AsyncLocalStorage } = require('node:async_hooks');
const { execFileSync } = require('node:child_process');
const { originalPath, attachmentPath } = require('./originals');

const REPO_ROOT = path.resolve(__dirname, '..', '..');
const PLAN_DIR = path.join(REPO_ROOT, 'art-source', 'board-tiles');
const MANIFEST_PATH = path.join(PLAN_DIR, 'manifest.json');
const SOURCES_DIR = path.join(PLAN_DIR, 'sources');
const CLAIMS_DIR = path.join(__dirname, '.batch-claims');
const IDLE_POLL_MS = 3000;
const SAFE_ID = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

function parseArgs(argv, defaults, extraOptions = {}) {
  const opts = {
    dryRun: false,
    check: false,
    only: [],
    priorities: [],
    status: '미제작',
    statusExplicit: false,
    all: false,
    limit: Infinity,
    overwrite: false,
    delaySec: 10,
    timeoutSec: 240,
    newChat: true,
    maxRestarts: 2,
    sendOnly: false,
    workers: 1,
    updateManifest: false,
    url: defaults.url,
    urlExplicit: false,
    profileDir: defaults.profileDir,
    cdpUrl: '',
    executablePath: '',
    help: false,
    ...defaults.extra,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) {
        throw new Error(`${arg} 옵션에 값이 필요합니다.`);
      }
      i += 1;
      return argv[i];
    };

    if (extraOptions[arg]) {
      extraOptions[arg](opts, next);
      continue;
    }

    switch (arg) {
      case '-h':
      case '--help':
        opts.help = true;
        break;
      case '--dry-run':
        opts.dryRun = true;
        break;
      case '--check':
        opts.check = true;
        break;
      case '--only':
        opts.only.push(...next().split(',').map((s) => s.trim()).filter(Boolean));
        break;
      case '--priority':
        opts.priorities.push(...next().split(',').map((s) => s.trim().toUpperCase()).filter(Boolean));
        break;
      case '--status':
        opts.status = next();
        opts.statusExplicit = true;
        break;
      case '--all':
        opts.all = true;
        break;
      case '--limit': {
        const n = Number.parseInt(next(), 10);
        if (!Number.isFinite(n) || n <= 0) {
          throw new Error('--limit 값은 1 이상의 정수여야 합니다.');
        }
        opts.limit = n;
        break;
      }
      case '--overwrite':
        opts.overwrite = true;
        break;
      case '--delay': {
        const n = Number.parseFloat(next());
        if (!Number.isFinite(n) || n < 0) {
          throw new Error('--delay 값은 0 이상의 숫자여야 합니다.');
        }
        opts.delaySec = n;
        break;
      }
      case '--timeout': {
        const n = Number.parseFloat(next());
        if (!Number.isFinite(n) || n < 10) {
          throw new Error('--timeout 값은 10 이상의 숫자여야 합니다.');
        }
        opts.timeoutSec = n;
        break;
      }
      case '--no-new-chat':
        opts.newChat = false;
        break;
      case '--max-restarts': {
        const n = Number.parseInt(next(), 10);
        if (!Number.isFinite(n) || n < 0) {
          throw new Error('--max-restarts 값은 0 이상의 정수여야 합니다.');
        }
        opts.maxRestarts = n;
        break;
      }
      case '--send-only':
        opts.sendOnly = true;
        break;
      case '--update-manifest':
        opts.updateManifest = true;
        break;
      case '--url':
        opts.url = next();
        opts.urlExplicit = true;
        break;
      case '--profile':
        opts.profileDir = path.resolve(next());
        break;
      case '--cdp':
        opts.cdpUrl = next();
        break;
      case '--executable-path':
        opts.executablePath = path.resolve(next());
        break;
      default:
        throw new Error(`알 수 없는 옵션: ${arg}`);
    }
  }

  return opts;
}

function loadManifest() {
  const raw = fs.readFileSync(MANIFEST_PATH, 'utf8');
  const data = JSON.parse(raw);
  if (!Array.isArray(data)) {
    throw new Error('manifest.json 형식이 배열이 아닙니다.');
  }
  return data;
}

function claimOwnerAlive(claimPath) {
  let pid;
  try {
    pid = Number.parseInt(fs.readFileSync(claimPath, 'utf8'), 10);
  } catch (error) {
    if (error.code === 'ENOENT') return false;
    throw error;
  }
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error.code === 'EPERM';
  }
}

// 동시에 도는 배치끼리 같은 항목을 잡지 않게 한다. 성공하면 해제 함수를, 다른 배치가 잡고 있으면 null을 돌려준다.
function tryClaim(name) {
  fs.mkdirSync(CLAIMS_DIR, { recursive: true });
  const claimPath = path.join(CLAIMS_DIR, `${name}.lock`);
  const staged = `${claimPath}.${process.pid}`;
  fs.writeFileSync(staged, String(process.pid));
  try {
    for (let attempt = 0; attempt < 2; attempt += 1) {
      try {
        // link는 PID가 이미 적힌 파일을 한 번에 만들므로 빈 잠금 파일이 보이지 않는다.
        fs.linkSync(staged, claimPath);
        return () => fs.rmSync(claimPath, { force: true });
      } catch (error) {
        if (error.code !== 'EEXIST') throw error;
        if (claimOwnerAlive(claimPath)) return null;
        // 강제 종료된 배치가 남긴 잠금은 치우고 다시 잡는다.
        fs.rmSync(claimPath, { force: true });
      }
    }
    return null;
  } finally {
    fs.rmSync(staged, { force: true });
  }
}

async function markSourceReceived(id) {
  let release = tryClaim('_manifest');
  while (!release) {
    await sleep(50);
    release = tryClaim('_manifest');
  }
  try {
    const items = loadManifest();
    const item = items.find(entry => entry.id === id);
    if (item?.status !== '미제작') return;
    item.status = '원본 수령';
    const staged = `${MANIFEST_PATH}.${process.pid}.tmp`;
    fs.writeFileSync(staged, `${JSON.stringify(items, null, 2)}\n`, 'utf8');
    fs.renameSync(staged, MANIFEST_PATH);
  } finally {
    release();
  }
}

// 이 배치가 목록을 만든 뒤 다른 배치가 원본을 저장했는지 본다.
function savedByOtherBatch(outputPath, opts, startedAt) {
  if (opts.sendOnly) return false;
  const stat = fs.statSync(outputPath, { throwIfNoEntry: false });
  return Boolean(stat) && (!opts.overwrite || stat.mtimeMs > startedAt);
}

function fileExists(filePath) {
  return fs.statSync(filePath, { throwIfNoEntry: false })?.isFile() === true;
}

function batchFiles(item) {
  if (typeof item.id !== 'string' || !SAFE_ID.test(item.id)) {
    throw new Error('올바른 id가 필요합니다.');
  }
  const prompt = `prompts/${item.id}.txt`;
  if (item.prompt !== prompt) throw new Error(`prompt에 ${prompt} 경로가 필요합니다.`);
  const promptPath = path.join(PLAN_DIR, prompt);
  if (!fileExists(promptPath)) throw new Error(`prompt 파일 없음: ${prompt}`);
  if (!fs.readFileSync(promptPath, 'utf8').trim()) throw new Error(`prompt 파일이 비어 있습니다: ${prompt}`);

  if (item.attachments !== undefined) {
    if (!Array.isArray(item.attachments) || !item.attachments.length) throw new Error('attachments에 첨부 이미지가 한 장 이상 필요합니다.');
    const promptLines = fs.readFileSync(promptPath, 'utf8').split(/\r?\n/);
    const attachments = item.attachments.map((attachment, index) => {
      const file = attachmentPath(item, index);
      if (!file) throw new Error(`attachments ${index + 1}번 파일 없음 또는 경로 오류: ${attachment?.path ?? '(누락)'}`);
      if (!attachment.label?.trim() || !attachment.description?.trim()) throw new Error(`attachments ${index + 1}번에 label과 description이 필요합니다.`);
      const line = `첨부 ${index + 1} (${attachment.label}): ${attachment.description}`;
      if (!promptLines.includes(line)) throw new Error(`prompt에 다음 줄이 필요합니다: ${line}`);
      return file;
    });
    return { promptPath, refPath: null, animationPath: null, attachments };
  }

  const animationPath = originalPath(item);
  if ((item.animation_source !== undefined || item.attach_reference === false) && !animationPath) {
    throw new Error(`animation_source 원본 없음 또는 경로 오류: ${item.animation_source ?? '(누락)'}`);
  }

  let refPath = null;
  if (item.attach_reference !== false) {
    if (typeof item.reference !== 'string' || !/^references\/[a-z0-9-]+\.png$/.test(item.reference)) {
      throw new Error(`reference에 references/${item.id}.png 경로가 필요합니다.`);
    }
    refPath = path.join(PLAN_DIR, item.reference);
    if (!fileExists(refPath)) throw new Error(`reference 파일 없음: ${item.reference}`);
  }
  return { promptPath, refPath, animationPath };
}

function checkRegistration(item) {
  const errors = [];
  for (const key of ['name', 'asset_type', 'status', 'reason', 'mode', 'priority']) {
    if (typeof item[key] !== 'string' || !item[key].trim()) errors.push(`${key} 누락`);
  }
  const positiveInteger = (value) => Number.isInteger(value) && value > 0;
  const dimensions = (size) => Array.isArray(size) && size.length === 2 && size.every(positiveInteger);
  for (const key of ['frame_size', 'sheet_size', 'source_request_size']) {
    if (!dimensions(item[key])) errors.push(`${key}에 양의 정수 크기 두 개가 필요합니다.`);
  }
  const { frames, columns, rows, frame_size: cell, sheet_size: sheet } = item;
  if (![frames, columns, rows].every(positiveInteger) || frames > columns * rows) {
    errors.push('frames, columns, rows의 시트 배열이 올바르지 않습니다.');
  } else if (dimensions(cell) && dimensions(sheet) &&
             (sheet[0] !== cell[0] * columns || sheet[1] !== cell[1] * rows)) {
    errors.push('sheet_size가 셀 크기 및 행·열 수와 다릅니다.');
  }
  if (!Array.isArray(item.frames_description) || !item.frames_description.some(text => typeof text === 'string' && text.trim())) {
    errors.push('frames_description 누락');
  }
  if (!item.attachments && (item.attach_reference !== false || item.reference !== undefined)) {
    const reference = `references/${item.id}.png`;
    if (item.reference !== reference || !fileExists(path.join(PLAN_DIR, reference))) {
      errors.push(`Web UI reference 경로 또는 파일 확인: ${reference}`);
    }
  }
  if (errors.length) throw new Error(errors.join(' / '));
}

function selectTargets(manifest, opts) {
  const onlySet = new Set(opts.only);
  const prioritySet = new Set(opts.priorities);
  const selected = [];
  const skippedExisting = [];
  const invalid = [];
  const seen = new Set();

  for (const [index, item] of manifest.entries()) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      invalid.push(`manifest.json 항목 ${index + 1}: 객체가 필요합니다.`);
      continue;
    }
    if (onlySet.size > 0 && !onlySet.has(item.id)) continue;
    if (prioritySet.size > 0 && !prioritySet.has(String(item.priority || '').toUpperCase())) continue;

    if (!opts.all && (onlySet.size === 0 || opts.statusExplicit)) {
      if (item.status !== opts.status) continue;
    }

    let files;
    try {
      if (seen.has(item.id)) throw new Error('중복 id');
      seen.add(item.id);
      files = batchFiles(item);
      if (opts.check) checkRegistration(item);
    } catch (error) {
      invalid.push(`${item.id ?? `manifest.json 항목 ${index + 1}`}: ${error.message}`);
      continue;
    }

    const outputPath = path.join(SOURCES_DIR, `${item.id}.png`);
    if (!opts.check && !opts.overwrite && !opts.sendOnly && fs.existsSync(outputPath)) {
      skippedExisting.push(item.id);
      continue;
    }

    selected.push({ item, ...files, outputPath });
    if (!opts.check && selected.length >= opts.limit) break;
  }

  if (opts.check) {
    for (const id of onlySet) {
      if (!seen.has(id)) invalid.push(`${id}: 검사할 항목을 찾을 수 없습니다.`);
    }
  }
  return { selected, skippedExisting, invalid };
}

function attachmentPaths(entry) {
  if (entry.attachments) return entry.attachments;
  if (entry.animationPath) {
    if (entry.item && entry.item.attach_reference === false) {
      return [entry.animationPath];
    }
    if (entry.item && entry.item.attach_order === 'original-first') {
      return [entry.animationPath, entry.refPath];
    }
    return [entry.refPath, entry.animationPath];
  }
  return [entry.refPath];
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// 창 여러 개가 한 터미널을 함께 쓰므로 질문은 한 번에 하나만 띄운다.
const workerContext = new AsyncLocalStorage();
let askQueue = Promise.resolve();
let activePrompt = null;
let aborted = false;

function workerTag() {
  const worker = workerContext.getStore();
  if (!worker?.label) return '';
  return `[${worker.label}${worker.itemId ? ` ${worker.itemId}` : ''}] `;
}

// 터미널 입력을 받을 수 없으면(백그라운드 실행 등) 묻지 않고 fallback을 고른다.
// stdin이 닫혀 있으면 readline이 곧바로 close되어 'q'로 처리되던 문제를 막는다.
function askTerminal(question, fallback = 's') {
  const tagged = workerTag() + question;
  if (!process.stdin.isTTY) {
    if (aborted) return Promise.resolve('q');
    console.log(`${tagged}${fallback} (터미널 입력 없음, 자동 선택)`);
    return Promise.resolve(fallback);
  }
  const answer = askQueue.then(() => (aborted ? 'q' : promptOnce(tagged)));
  askQueue = answer;
  return answer;
}

function promptOnce(question) {
  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });
  activePrompt = rl;
  return new Promise((resolve) => {
    rl.on('SIGINT', () => process.exit(130));
    rl.on('close', () => {
      activePrompt = null;
      resolve('q');
    });
    rl.question(question, (answer) => {
      resolve(answer.trim());
      rl.close();
    });
  });
}

// 로그 앞에 창 이름을 붙이고, 다른 창의 로그가 입력 대기 중인 질문을 밀어내면 다시 그린다.
function tagConsole() {
  for (const method of ['log', 'warn', 'error']) {
    const original = console[method].bind(console);
    console[method] = (...values) => {
      const redraw = activePrompt && process.stdout.isTTY;
      if (redraw) {
        readline.cursorTo(process.stdout, 0);
        readline.clearLine(process.stdout, 0);
      }
      const tag = workerTag();
      original(...(tag ? [tag + values.map(String).join(' ').trim()] : values));
      if (redraw) activePrompt.prompt(true);
    };
  }
}

function detectImageFormat(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 12) return 'unknown';
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return 'png';
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return 'jpeg';
  if (buf.subarray(0, 4).toString('ascii') === 'RIFF' && buf.subarray(8, 12).toString('ascii') === 'WEBP') {
    return 'webp';
  }
  return 'unknown';
}

function writeNormalizedPng(buffer, outputPath) {
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  const fmt = detectImageFormat(buffer);
  if (fmt === 'png') {
    fs.writeFileSync(outputPath, buffer);
    return { format: 'png', converted: false, bytes: buffer.length };
  }

  if (fmt === 'webp' || fmt === 'jpeg') {
    const tmpPath = `${outputPath}.tmp.${fmt}`;
    fs.writeFileSync(tmpPath, buffer);
    try {
      // Chat web UIs often serve generated images as WebP/JPEG; convert to PNG for the downstream fixer pipeline.
      execFileSync(
        'python3',
        [
          '-c',
          'import sys; from PIL import Image; Image.open(sys.argv[1]).convert("RGBA").save(sys.argv[2], "PNG")',
          tmpPath,
          outputPath,
        ],
        { stdio: 'pipe' }
      );
      fs.unlinkSync(tmpPath);
      const stat = fs.statSync(outputPath);
      return { format: fmt, converted: true, bytes: stat.size };
    } catch {
      fs.renameSync(tmpPath, outputPath);
      return { format: fmt, converted: false, bytes: buffer.length };
    }
  }

  throw new Error(`알 수 없는 이미지 형식입니다 (${buffer.length} bytes).`);
}

async function findVisibleLocator(page, selectors, timeoutMs = 1000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() <= deadline) {
    for (const selector of selectors) {
      const loc = page.locator(selector).first();
      if (await loc.isVisible().catch(() => false)) {
        return loc;
      }
    }
    await sleep(200);
  }
  return null;
}

async function fetchImageInPage(page, src) {
  const base64 = await page.evaluate(async (imgSrc) => {
    const res = await fetch(imgSrc, { credentials: 'include' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        const dataUrl = String(reader.result || '');
        const comma = dataUrl.indexOf(',');
        if (comma < 0) return reject(new Error('Invalid DataURL'));
        resolve(dataUrl.slice(comma + 1));
      };
      reader.onerror = () => reject(new Error('FileReader failed'));
      reader.readAsDataURL(blob);
    });
  }, src);
  return Buffer.from(base64, 'base64');
}

async function pageTargetId(page) {
  const session = await page.context().newCDPSession(page);
  try {
    return (await session.send('Target.getTargetInfo')).targetInfo.targetId;
  } finally {
    await session.detach().catch(() => {});
  }
}

async function claimPage(page) {
  return tryClaim(`_page-${await pageTargetId(page)}`);
}

// 같은 창의 뒤쪽 탭은 화면을 그리지 않아 멈출 수 있으므로 추가 작업은 탭이 아니라 새 창에서 한다.
async function openWindow(browser, context, url) {
  const session = await browser.newBrowserCDPSession();
  try {
    const { targetId } = await session.send('Target.createTarget', { url, newWindow: true });
    const deadline = Date.now() + 15000;
    while (Date.now() < deadline) {
      for (const page of context.pages()) {
        if ((await pageTargetId(page).catch(() => '')) === targetId) return page;
      }
      await sleep(200);
    }
    throw new Error('새 Chrome 창을 열지 못했습니다.');
  } finally {
    await session.detach().catch(() => {});
  }
}

async function connectBrowser(chromium, cdpUrl, opts, siteOrigin) {
  // Chrome 158+ rejects Browser.setDownloadBehavior on external CDP contexts; noDefaults skips it.
  const browser = await chromium.connectOverCDP(cdpUrl, { noDefaults: true });
  const context = browser.contexts()[0] || (await browser.newContext({ acceptDownloads: true }));
  const releases = [];
  const opened = [];

  async function findPage(isFirst) {
    const pages = context.pages();
    const visible = [];
    const hidden = [];
    for (const page of pages.filter((p) => p.url().startsWith(siteOrigin))) {
      const shown = await page.evaluate(() => document.visibilityState === 'visible').catch(() => false);
      (shown ? visible : hidden).push(page);
    }
    const candidates = isFirst ? [...visible, ...hidden, ...pages.slice(0, 1)] : visible;
    for (const page of candidates) {
      const release = await claimPage(page);
      if (release) {
        releases.push(release);
        return page;
      }
    }
    return null;
  }

  return {
    async acquirePage(isFirst, url) {
      let page = await findPage(isFirst);
      if (!page) {
        page = await openWindow(browser, context, url);
        opened.push(page);
        const release = await claimPage(page);
        if (release) releases.push(release);
      }
      page.setDefaultTimeout(15000);
      if (!opts.noFront) await page.bringToFront().catch(() => {});
      return page;
    },
    async close() {
      for (const page of opened) await page.close().catch(() => {});
      for (const release of releases) release();
      await browser.close().catch(() => {});
    },
  };
}

async function openBrowsers(opts, siteOrigin) {
  let playwright;
  try {
    playwright = require('playwright-core');
  } catch {
    throw new Error(
      'playwright-core가 설치되어 있지 않습니다.\n먼저 `npm install --prefix tools/tile-images` 를 실행해 주세요.'
    );
  }

  const { chromium } = playwright;
  const cdpUrls = opts.cdpUrl.split(',').map((url) => url.trim()).filter(Boolean);

  if (cdpUrls.length > 0) {
    const browsers = [];
    try {
      for (const url of cdpUrls) browsers.push(await connectBrowser(chromium, url, opts, siteOrigin));
    } catch (error) {
      for (const browser of browsers) await browser.close();
      throw error;
    }
    return browsers;
  }
  if (opts.workers > 1) throw new Error('--workers를 2 이상으로 쓰려면 --cdp가 필요합니다.');

  fs.mkdirSync(opts.profileDir, { recursive: true });
  const launchOpts = {
    headless: false,
    viewport: null,
    acceptDownloads: true,
    chromiumSandbox: true,
    args: [
      '--disable-backgrounding-occluded-windows',
      '--disable-renderer-backgrounding',
      '--disable-background-timer-throttling',
    ],
  };
  if (opts.executablePath) {
    launchOpts.executablePath = opts.executablePath;
  } else {
    launchOpts.channel = 'chrome';
  }

  const context = await chromium.launchPersistentContext(opts.profileDir, launchOpts);
  return [
    {
      acquirePage: async () => context.pages()[0] || (await context.newPage()),
      close: async () => {
        await context.close().catch(() => {});
      },
    },
  ];
}

// 항목을 꺼낼 때마다 manifest를 다시 읽어, 실행 중에 추가된 항목도 이어서 처리한다.
function createQueue(opts, initialManifest, warned) {
  const startedAt = Date.now();
  const taken = new Set();
  let manifest = initialManifest;
  let started = 0;

  return {
    limitReached: () => started >= opts.limit,
    take() {
      if (started >= opts.limit) return null;
      try {
        manifest = loadManifest();
      } catch (error) {
        // 다른 도구가 저장하는 중일 수 있으니 직전 목록으로 계속하고 다음 차례에 다시 읽는다.
        console.warn(`[주의] manifest.json을 다시 읽지 못했습니다: ${error.message}`);
      }
      const { selected, invalid } = selectTargets(manifest, { ...opts, limit: Infinity });
      for (const error of invalid) {
        if (warned.has(error)) continue;
        warned.add(error);
        console.warn(`[잘못된 항목 건너뜀] ${error}`);
      }
      for (const entry of selected) {
        const { id } = entry.item;
        if (taken.has(id)) continue;
        const release = tryClaim(id);
        if (!release) continue;
        if (savedByOtherBatch(entry.outputPath, opts, startedAt)) {
          taken.add(id);
          release();
          continue;
        }
        taken.add(id);
        started += 1;
        return { entry, release, number: started };
      }
      return null;
    },
  };
}

// 터미널 입력 없이 실행할 때 오류 항목을 건너뛰기 전에 자동으로 다시 시도하는 횟수.
const MAX_AUTO_ERROR_RETRIES = 2;

async function processItem(page, entry, opts, site, summary) {
  const { item, outputPath } = entry;
  let errorRetries = 0;
  while (true) {
    try {
      const res = await site.runItem(page, entry, opts);
      if (res.outcome === 'retry') continue;
      if (res.outcome === 'saved') {
        const kb = (res.info.bytes / 1024).toFixed(1);
        const dims = res.image ? ` ${res.image.width}x${res.image.height}` : '';
        const conv = res.info.converted ? ` (${res.info.format}→png)` : '';
        console.log(`   저장 완료: ${path.relative(REPO_ROOT, outputPath)}${dims}, ${kb}KB${conv}`);
        summary.saved.push(item.id);
        if (opts.updateManifest) await markSourceReceived(item.id);
      } else if (res.outcome === 'sent') {
        console.log('   전송 완료 (--send-only)');
        summary.sent.push(item.id);
      } else {
        console.log('   건너뜀');
        summary.skipped.push(item.id);
      }
      return;
    } catch (err) {
      if (err && err.message === 'USER_ABORT') throw err;
      console.error(`   [오류] ${err.message}`);
      const autoKey = errorRetries < MAX_AUTO_ERROR_RETRIES ? 'r' : 's';
      const ans = await askTerminal('   선택하세요 [r: 재시도 / s: 건너뛰기 / q: 종료]: ', autoKey);
      const key = ans.toLowerCase();
      if (key === 'r') errorRetries += 1;
      if (key === 'q') throw new Error('USER_ABORT');
      if (key !== 'r') {
        summary.failed.push(item.id);
        return;
      }
    }
  }
}

async function runWorker(page, opts, site, queue, state, summary) {
  const worker = workerContext.getStore();
  let first = true;
  while (!aborted) {
    const next = queue.take();
    if (!next) {
      // 다른 창이 작업하는 동안 추가되는 항목을 받으려고 기다린다.
      if (state.active === 0 || queue.limitReached()) return;
      await sleep(IDLE_POLL_MS);
      continue;
    }
    const { item } = next.entry;
    state.active += 1;
    worker.itemId = item.id;
    try {
      if (!first && opts.delaySec > 0) {
        console.log(`   다음 항목까지 ${opts.delaySec}초 대기...`);
        await sleep(opts.delaySec * 1000);
        if (aborted) return;
      }
      first = false;
      console.log(`\n[${next.number}번째] ${item.id} (${item.name})`);
      await processItem(page, next.entry, opts, site, summary);
    } finally {
      worker.itemId = '';
      state.active -= 1;
      next.release();
    }
  }
}

async function runBatch(opts, site) {
  const manifest = loadManifest();
  const { selected, skippedExisting, invalid } = selectTargets(manifest, opts);
  if (opts.check) {
    if (invalid.length) throw new Error(`등록 검사 실패 (${invalid.length}건)\n${invalid.join('\n')}`);
    console.log(`등록 검사 통과: ${selected.length}개`);
    return;
  }
  for (const error of invalid) console.warn(`[잘못된 항목 건너뜀] ${error}`);

  console.log(`대상 항목: ${selected.length}개 (이미 sources에 있어 건너뜀: ${skippedExisting.length}개)`);
  for (let i = 0; i < selected.length; i += 1) {
    const { item } = selected[i];
    const size = Array.isArray(item.source_request_size) ? item.source_request_size.join('x') : '?';
    const attachments = attachmentPaths(selected[i])
      .map((p) => path.relative(REPO_ROOT, p))
      .join(' -> ');
    console.log(`  ${String(i + 1).padStart(2, ' ')}. [${item.priority || '-'}] ${item.id} — ${item.name} (${size}) [${attachments}]`);
  }

  if (selected.length === 0) {
    if (invalid.length) throw new Error('처리할 수 있는 항목이 없습니다.');
    console.log('처리할 항목이 없습니다.');
    return;
  }

  if (opts.dryRun) {
    console.log('\n(--dry-run 모드이므로 실행하지 않고 종료합니다.)');
    return;
  }

  const browsers = await openBrowsers(opts, site.origin);
  const parallel = browsers.length * opts.workers > 1;
  if (parallel) tagConsole();
  const queue = createQueue(opts, manifest, new Set(invalid));
  const state = { active: 0 };
  const summary = { saved: [], sent: [], skipped: [], failed: [] };
  const errors = [];

  const guard = async (task) => {
    try {
      await task();
    } catch (err) {
      if (err && err.message === 'USER_ABORT') {
        if (!aborted) console.log('\n사용자 요청으로 중단합니다. 다른 창이 있으면 진행 중인 항목까지만 마칩니다.');
        aborted = true;
      } else {
        console.error(`[창 중단] ${err.message}`);
        errors.push(err);
      }
    }
  };

  // 로그인 확인을 창마다 묻지 않도록 계정별 첫 창이 준비된 뒤 나머지 창을 차례로 연다.
  const runBrowser = async (browser, browserIndex) => {
    const running = [];
    let url = opts.url;
    for (let i = 0; i < opts.workers && !aborted && !queue.limitReached(); i += 1) {
      const label = parallel ? `${browsers.length > 1 ? `Chrome${browserIndex + 1}-` : ''}창${i + 1}` : '';
      let ready = false;
      await workerContext.run({ label, itemId: '' }, () => guard(async () => {
        const workerOpts = { ...opts, url };
        const page = await browser.acquirePage(i === 0, url);
        if (site.prepare) site.prepare(page, workerOpts);
        url = workerOpts.url;
        const onSite = page.url().startsWith(site.origin);
        if (opts.newChat || opts.urlExplicit || !onSite) {
          await page.goto(workerOpts.url, { waitUntil: 'domcontentloaded' });
        }
        await site.ensureReadyForPrompt(page, workerOpts.url);
        ready = true;
        running.push(guard(() => runWorker(page, workerOpts, site, queue, state, summary)));
      }));
      if (!ready) break;
    }
    await Promise.all(running);
  };

  try {
    await Promise.all(browsers.map(runBrowser));
  } finally {
    for (const browser of browsers) await browser.close();
  }

  console.log('\n=== 배치 결과 ===');
  console.log(`저장 완료: ${summary.saved.length}개`);
  if (summary.sent.length > 0) console.log(`전송 완료: ${summary.sent.length}개`);
  console.log(`건너뜀:    ${summary.skipped.length}개`);
  console.log(`실패:      ${summary.failed.length}개`);
  if (errors.length > 0) throw new Error(`창 ${errors.length}개가 오류로 중단됐습니다: ${errors[0].message}`);
}

module.exports = {
  REPO_ROOT,
  PLAN_DIR,
  SOURCES_DIR,
  parseArgs,
  attachmentPaths,
  sleep,
  askTerminal,
  writeNormalizedPng,
  findVisibleLocator,
  fetchImageInPage,
  runBatch,
};
