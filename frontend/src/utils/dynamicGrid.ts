/**
 * Dynamic Grid Layout Calculator for Multi-Video Viewport Optimization.
 *
 * Calculates the optimal number of columns and dimensions to maximize
 * usable screen real-estate for N video viewports given container dimensions W x H
 * and a strict aspect ratio (default 16:9).
 */

export interface OptimalGridDimensions {
  columns: number;
  rows: number;
  itemWidth: number;
  itemHeight: number;
}

export function calculateOptimalGrid(
  containerWidth: number,
  containerHeight: number,
  count: number,
  targetAspectRatio: number = 16 / 9,
  gap: number = 14
): OptimalGridDimensions {
  if (count <= 0) {
    return { columns: 1, rows: 1, itemWidth: 320, itemHeight: 180 };
  }

  const effectiveW = containerWidth > 150 ? containerWidth : 1024;
  const effectiveH = containerHeight > 150 ? containerHeight : 768;

  let bestCols = 1;
  let bestRows = count;
  let maxTotalArea = 0;
  let bestItemWidth = 320;
  let bestItemHeight = Math.round(320 / targetAspectRatio);

  // Require multi-column layout on desktop viewports when >= 3 streams are present
  const minCols = count >= 3 && effectiveW >= 640 ? 2 : 1;

  // Search through all candidate column counts from minCols up to count
  for (let cols = minCols; cols <= count; cols++) {
    const rows = Math.ceil(count / cols);
    const totalGapX = Math.max(0, (cols - 1) * gap);
    const totalGapY = Math.max(0, (rows - 1) * gap);

    const availW = Math.max(0, effectiveW - totalGapX);
    const availH = Math.max(0, effectiveH - totalGapY);

    if (availW <= 0 || availH <= 0) continue;

    // First attempt: width-constrained
    let w = availW / cols;
    let h = w / targetAspectRatio;

    // If height overflows available vertical space, bound by height
    if (h * rows > availH) {
      h = availH / rows;
      w = h * targetAspectRatio;
    }

    const itemArea = w * h;
    const totalArea = itemArea * count;

    if (totalArea > maxTotalArea) {
      maxTotalArea = totalArea;
      bestCols = cols;
      bestRows = rows;
      bestItemWidth = Math.max(220, Math.floor(w));
      bestItemHeight = Math.max(124, Math.floor(h));
    }
  }

  return {
    columns: bestCols,
    rows: bestRows,
    itemWidth: bestItemWidth,
    itemHeight: bestItemHeight,
  };
}

export interface Rect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

/**
 * Checks whether two 2D rectangles intersect.
 */
export function rectsIntersect(r1: Rect, r2: Rect): boolean {
  return !(
    r2.left > r1.right ||
    r2.right < r1.left ||
    r2.top > r1.bottom ||
    r2.bottom < r1.top
  );
}
