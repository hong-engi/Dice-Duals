'use strict';

// Self-contained so it can be serialized into page.evaluate: no closures or requires.
// Nano Banana 3 can return real alpha; that image is kept, minus the faint (alpha < 16) specks it leaves
// in empty areas. Otherwise Gemini paints a flat colour or a fake checkerboard behind the sprite.
// Background colours are learned from the image border, then removed by flood fill from the edges,
// so interior pixels of the same hue survive as long as an outline separates them from the border.
function keyOutBackground(data, width, height, options) {
  const tol = (options && options.tolerance) || 48;
  const n = width * height;
  const border = [];
  for (let x = 0; x < width; x += 1) {
    border.push(x, (height - 1) * width + x);
  }
  for (let y = 1; y < height - 1; y += 1) {
    border.push(y * width, y * width + width - 1);
  }

  let transparentBorder = 0;
  for (const p of border) if (data[p * 4 + 3] < 250) transparentBorder += 1;
  if (transparentBorder > border.length * 0.1) {
    let cleared = 0;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] > 0 && data[i] < 16) {
        data[i] = 0;
        cleared += 1;
      }
    }
    return { removed: cleared, palette: [], skipped: 'already-transparent' };
  }

  const bins = new Map();
  for (const p of border) {
    const i = p * 4;
    const key = ((data[i] >> 4) << 8) | ((data[i + 1] >> 4) << 4) | (data[i + 2] >> 4);
    const bin = bins.get(key) || { count: 0, r: 0, g: 0, b: 0 };
    bin.count += 1;
    bin.r += data[i];
    bin.g += data[i + 1];
    bin.b += data[i + 2];
    bins.set(key, bin);
  }
  const ranked = Array.from(bins.values()).sort((a, b) => b.count - a.count);
  const palette = [];
  let covered = 0;
  for (const bin of ranked) {
    if (palette.length >= 4 || covered >= border.length * 0.85) break;
    if (bin.count < border.length * 0.03) break;
    palette.push([bin.r / bin.count, bin.g / bin.count, bin.b / bin.count]);
    covered += bin.count;
  }
  if (palette.length === 0 || covered < border.length * 0.6) {
    return { removed: 0, palette, skipped: 'no-dominant-border-colour' };
  }

  const nearest = new Int8Array(n).fill(-1);
  for (let p = 0; p < n; p += 1) {
    const i = p * 4;
    let best = -1;
    let bestDist = tol + 1;
    for (let k = 0; k < palette.length; k += 1) {
      const c = palette[k];
      const d = Math.max(Math.abs(data[i] - c[0]), Math.abs(data[i + 1] - c[1]), Math.abs(data[i + 2] - c[2]));
      if (d < bestDist) {
        bestDist = d;
        best = k;
      }
    }
    nearest[p] = best;
  }

  const bg = new Uint8Array(n);
  const stack = [];
  for (const p of border) {
    if (nearest[p] >= 0 && !bg[p]) {
      bg[p] = 1;
      stack.push(p);
    }
  }
  const flood = (seen, list, onPixel) => {
    while (list.length > 0) {
      const p = list.pop();
      if (onPixel) onPixel(p);
      const x = p % width;
      const neighbours = [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width];
      for (const q of neighbours) {
        if (q < 0 || q >= n || seen[q] || nearest[q] < 0) continue;
        seen[q] = 1;
        list.push(q);
      }
    }
  };
  flood(bg, stack);

  // Enclosed gaps (between arms, inside rings) are only cleared when they still show the checker
  // pattern, so a large solid highlight that happens to match one background shade is kept.
  if (palette.length >= 2) {
    const seen = new Uint8Array(bg);
    const minArea = Math.max(64, Math.round(n * 0.0005));
    for (let start = 0; start < n; start += 1) {
      if (seen[start] || nearest[start] < 0) continue;
      seen[start] = 1;
      const pixels = [];
      const counts = new Array(palette.length).fill(0);
      flood(seen, [start], (p) => {
        pixels.push(p);
        counts[nearest[p]] += 1;
      });
      const shades = counts.filter((c) => c >= pixels.length * 0.15).length;
      if (pixels.length >= minArea && shades >= 2) {
        for (const p of pixels) bg[p] = 1;
      }
    }
  }

  let removed = 0;
  for (let p = 0; p < n; p += 1) {
    if (bg[p]) {
      data[p * 4 + 3] = 0;
      removed += 1;
    }
  }
  return { removed, palette: palette.map((c) => c.map(Math.round)), skipped: '' };
}

module.exports = { keyOutBackground };
