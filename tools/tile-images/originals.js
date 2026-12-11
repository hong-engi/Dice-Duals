'use strict';

const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '../..');
const DEFAULT_PLAN_DIR = path.join(ROOT, 'art-source/board-tiles');
const DEFAULT_PIXEL_DIR = path.join(ROOT, 'images/board_px');
const SAFE_ID = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

function allowedFile(root, segments) {
  if (!segments.length || segments.some((segment) => !segment || segment === '.' || segment === '..' || !/^[a-zA-Z0-9._-]+$/.test(segment))) return null;
  const resolvedRoot = path.resolve(root);
  const candidate = path.resolve(resolvedRoot, ...segments);
  if (!candidate.startsWith(`${resolvedRoot}${path.sep}`)) return null;
  try {
    const realRoot = fs.realpathSync(resolvedRoot);
    const realFile = fs.realpathSync(candidate);
    if (!realFile.startsWith(`${realRoot}${path.sep}`) || !fs.statSync(realFile).isFile()) return null;
    return realFile;
  } catch (_error) {
    return null;
  }
}

function originalPath(item, planDir = DEFAULT_PLAN_DIR, pixelDir = DEFAULT_PIXEL_DIR) {
  if (!item || typeof item.id !== 'string' || !SAFE_ID.test(item.id) || typeof item.animation_source !== 'string') return null;
  const source = item.animation_source;
  if (!source.endsWith('.png') || source.includes('\\')) return null;
  const segments = source.split('/');
  if (segments[0] === 'pixel' && segments.length >= 2) {
    const relativeSegments = segments.slice(1);
    const isSubdirectory = ['effects', 'enemies', 'skills'].includes(relativeSegments[0]);
    if (relativeSegments.length !== (isSubdirectory ? 2 : 1)) return null;
    return allowedFile(pixelDir, relativeSegments);
  }
  if (segments.length === 2 && segments[0] === 'sources' && /^[a-z0-9]+(?:-[a-z0-9]+)*\.png$/.test(segments[1])) {
    return allowedFile(path.join(planDir, 'sources'), segments.slice(1));
  }
  return null;
}

// Separate key-frame images, attached one by one in list order: attachments: [{ path: 'attachments/<name>.png', label, description }].
function attachmentPath(item, index, planDir = DEFAULT_PLAN_DIR) {
  const source = item?.attachments?.[index]?.path;
  if (typeof source !== 'string' || !/^attachments\/[a-z0-9]+(?:-[a-z0-9]+)*\.png$/.test(source)) return null;
  return allowedFile(path.join(planDir, 'attachments'), source.split('/').slice(1));
}

module.exports = { originalPath, attachmentPath };
