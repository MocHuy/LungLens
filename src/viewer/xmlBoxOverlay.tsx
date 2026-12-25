import React, { useMemo } from 'react';
import type { Affine4x4, XmlBoxCollection } from '../types';
import { transformPoint } from '../core/geometry';

export interface ScreenSliceRect {
  leftTopWidthHeight: number[];
  axCorSag: number;
  sliceFrac: number;
  AxyzMxy: number[];
  leftTopMM: number[];
  fovMM: number[];
}

interface XmlBoxOverlayProps {
  boxes: XmlBoxCollection | null;
  visible: boolean;
  affine: Affine4x4;
  voxelPos: [number, number, number];
  screenSlices: ScreenSliceRect[];
  canvasSize: { width: number; height: number };
  dpr: number;
}

function projectWorldToSliceCss(
  worldMM: [number, number, number],
  slice: ScreenSliceRect,
  dpr: number,
): { x: number; y: number } | null {
  if (!slice.fovMM || slice.fovMM[0] === 0 || slice.fovMM[1] === 0) return null;
  let sx = worldMM[0];
  let sy = worldMM[1];
  if (slice.axCorSag === 1) {
    // CORONAL: swizzle [0, 2, 1]
    sx = worldMM[0];
    sy = worldMM[2];
  } else if (slice.axCorSag === 2) {
    // SAGITTAL: swizzle [1, 2, 0]
    sx = worldMM[1];
    sy = worldMM[2];
  }

  const fracX = (sx - slice.leftTopMM[0]) / slice.fovMM[0];
  const fracY = (sy - slice.leftTopMM[1]) / slice.fovMM[1];

  let left = slice.leftTopWidthHeight[0];
  const top = slice.leftTopWidthHeight[1];
  let width = slice.leftTopWidthHeight[2];
  const height = slice.leftTopWidthHeight[3];
  let isMirror = false;
  if (width < 0) {
    isMirror = true;
    left += width;
    width = -width;
  }

  const screenFracX = isMirror ? 1 - fracX : fracX;
  const pxX = left + screenFracX * width;
  const pxY = top + (1 - fracY) * height;
  return { x: pxX / dpr, y: pxY / dpr };
}

function clampToTile(
  p: { x: number; y: number },
  slice: ScreenSliceRect,
  dpr: number,
): { x: number; y: number } {
  let left = slice.leftTopWidthHeight[0];
  const top = slice.leftTopWidthHeight[1];
  let width = slice.leftTopWidthHeight[2];
  const height = slice.leftTopWidthHeight[3];
  if (width < 0) {
    left += width;
    width = -width;
  }
  const minX = left / dpr;
  const maxX = (left + width) / dpr;
  const minY = top / dpr;
  const maxY = (top + height) / dpr;
  return {
    x: Math.max(minX, Math.min(maxX, p.x)),
    y: Math.max(minY, Math.min(maxY, p.y)),
  };
}

export const XmlBoxOverlay: React.FC<XmlBoxOverlayProps> = ({
  boxes,
  visible,
  affine,
  voxelPos,
  screenSlices,
  canvasSize,
  dpr,
}) => {
  const shapes = useMemo(() => {
    if (!visible || !boxes || !boxes.verified || boxes.boxes.length === 0 || screenSlices.length === 0) {
      return [];
    }
    const [curI, curJ, curK] = voxelPos;
    const out: Array<{
      key: string;
      kind: 'rect' | 'line';
      x: number;
      y: number;
      w?: number;
      h?: number;
      x2?: number;
      y2?: number;
      label: string;
      clipRect: { x: number; y: number; w: number; h: number };
    }> = [];

    for (let sIdx = 0; sIdx < screenSlices.length; sIdx++) {
      const slice = screenSlices[sIdx];
      let left = slice.leftTopWidthHeight[0];
      const top = slice.leftTopWidthHeight[1];
      let width = slice.leftTopWidthHeight[2];
      const height = slice.leftTopWidthHeight[3];
      if (width < 0) {
        left += width;
        width = -width;
      }
      const clipRect = { x: left / dpr, y: top / dpr, w: width / dpr, h: height / dpr };

      if (slice.axCorSag === 0) {
        // Axial: exact dashed box for boxes on the currently viewed Z slice
        for (let bIdx = 0; bIdx < boxes.boxes.length; bIdx++) {
          const box = boxes.boxes[bIdx];
          if (Math.round(curK) !== box.sliceIndexZ) continue;
          const [x0, y0, x1, y1] = box.pixel0Based;
          const w0 = transformPoint(affine, [x0 - 0.5, y0 - 0.5, box.sliceIndexZ]);
          const w1 = transformPoint(affine, [x1 + 0.5, y1 + 0.5, box.sliceIndexZ]);
          const p0 = projectWorldToSliceCss(w0, slice, dpr);
          const p1 = projectWorldToSliceCss(w1, slice, dpr);
          if (!p0 || !p1) continue;
          const cp0 = clampToTile(p0, slice, dpr);
          const cp1 = clampToTile(p1, slice, dpr);
          const rx = Math.min(cp0.x, cp1.x);
          const ry = Math.min(cp0.y, cp1.y);
          const rw = Math.abs(cp1.x - cp0.x);
          const rh = Math.abs(cp1.y - cp0.y);
          if (rw < 1 || rh < 1) continue;
          out.push({
            key: `ax-${sIdx}-${bIdx}`,
            kind: 'rect',
            x: rx,
            y: ry,
            w: rw,
            h: rh,
            label: `XML: ${box.label} (Z=${box.sliceIndexZ + 1})`,
            clipRect,
          });
        }
      } else if (slice.axCorSag === 1) {
        // Coronal: horizontal indicator where current row Y passes through box
        for (let bIdx = 0; bIdx < boxes.boxes.length; bIdx++) {
          const box = boxes.boxes[bIdx];
          const [x0, y0, x1, y1] = box.pixel0Based;
          if (curJ < y0 - 0.5 || curJ > y1 + 0.5) continue;
          const w0 = transformPoint(affine, [x0 - 0.5, curJ, box.sliceIndexZ]);
          const w1 = transformPoint(affine, [x1 + 0.5, curJ, box.sliceIndexZ]);
          const p0 = projectWorldToSliceCss(w0, slice, dpr);
          const p1 = projectWorldToSliceCss(w1, slice, dpr);
          if (!p0 || !p1) continue;
          const cp0 = clampToTile(p0, slice, dpr);
          const cp1 = clampToTile(p1, slice, dpr);
          out.push({
            key: `cor-${sIdx}-${bIdx}`,
            kind: 'line',
            x: cp0.x,
            y: cp0.y,
            x2: cp1.x,
            y2: cp1.y,
            label: box.label,
            clipRect,
          });
        }
      } else if (slice.axCorSag === 2) {
        // Sagittal: horizontal indicator where current col X passes through box
        for (let bIdx = 0; bIdx < boxes.boxes.length; bIdx++) {
          const box = boxes.boxes[bIdx];
          const [x0, y0, x1, y1] = box.pixel0Based;
          if (curI < x0 - 0.5 || curI > x1 + 0.5) continue;
          const w0 = transformPoint(affine, [curI, y0 - 0.5, box.sliceIndexZ]);
          const w1 = transformPoint(affine, [curI, y1 + 0.5, box.sliceIndexZ]);
          const p0 = projectWorldToSliceCss(w0, slice, dpr);
          const p1 = projectWorldToSliceCss(w1, slice, dpr);
          if (!p0 || !p1) continue;
          const cp0 = clampToTile(p0, slice, dpr);
          const cp1 = clampToTile(p1, slice, dpr);
          out.push({
            key: `sag-${sIdx}-${bIdx}`,
            kind: 'line',
            x: cp0.x,
            y: cp0.y,
            x2: cp1.x,
            y2: cp1.y,
            label: box.label,
            clipRect,
          });
        }
      }
    }
    return out;
  }, [affine, boxes, dpr, screenSlices, visible, voxelPos]);

  if (!shapes.length || canvasSize.width <= 0 || canvasSize.height <= 0) return null;

  return (
    <svg
      className="xml-overlay-svg"
      width={canvasSize.width}
      height={canvasSize.height}
      viewBox={`0 0 ${canvasSize.width} ${canvasSize.height}`}
      aria-label="Hộp gợi ý XML"
    >
      {shapes.map((item) =>
        item.kind === 'rect' ? (
          <g key={item.key}>
            <rect
              x={item.x}
              y={item.y}
              width={item.w}
              height={item.h}
              fill="rgba(234, 88, 12, 0.06)"
              stroke="#ea580c"
              strokeWidth={1.75}
              strokeDasharray="5 3"
            />
            <rect
              x={item.x}
              y={Math.max(item.clipRect.y + 2, item.y - 18)}
              width={Math.max(66, item.label.length * 6.4 + 10)}
              height={16}
              rx={3}
              fill="rgba(18, 20, 23, 0.88)"
              stroke="#ea580c"
              strokeWidth={1}
            />
            <text
              x={item.x + 5}
              y={Math.max(item.clipRect.y + 13, item.y - 6)}
              fill="#fed7aa"
              fontSize={10.5}
              fontFamily="JetBrains Mono, monospace"
              fontWeight={600}
            >
              {item.label}
            </text>
          </g>
        ) : (
          <line
            key={item.key}
            x1={item.x}
            y1={item.y}
            x2={item.x2}
            y2={item.y2}
            stroke="#ea580c"
            strokeWidth={1.5}
            strokeDasharray="4 3"
          />
        ),
      )}
    </svg>
  );
};
