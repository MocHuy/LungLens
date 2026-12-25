/**
 * Compact indices of positive voxels in immutable attached masks (native grid).
 * Small lung lesions are typically <1% of the CT; scanning the full background
 * repeatedly when switching models is avoidable. Dense masks use the exact
 * existing linear algorithms, not an unbounded index allocation.
 *
 * Do not mutate attached masks in place. New masks/conversions produce a new
 * Uint8Array identity. WeakMap lets the cache disappear when a case is closed.
 */
const sparseCache = new WeakMap<Uint8Array, Uint32Array | null>();

function sparseLimit(length: number): number {
  // Skip tiny cases; dense fallback is already cheap. Enforce a strict memory
  // ceiling: sparse index uses <= 25% of input size, absolute max 4 MB.
  return length < 4096 ? 0 : Math.min(1_000_000, Math.floor(length / 16));
}

function growIndices(indices: Uint32Array, limit: number): Uint32Array<ArrayBuffer> {
  const grown = new Uint32Array(Math.min(limit, indices.length * 2));
  grown.set(indices);
  return grown;
}

/** Validate exact uint8 binary and count positives, populating the sparse index
 * during this required scan so the first overlay doesn't scan the CT again. */
export function scanBinaryUint8(data: Uint8Array): number | null {
  const limit = sparseLimit(data.length);
  let indices = limit ? new Uint32Array(Math.min(limit, 1024)) : null;
  let count = 0;
  for (let i = 0; i < data.length; i++) {
    const value = data[i];
    if (value > 1) {
      sparseCache.delete(data);
      return null;
    }
    if (!value) continue;
    if (indices) {
      if (count === limit) indices = null;
      else {
        if (count === indices.length) indices = growIndices(indices, limit);
        indices[count] = i;
      }
    }
    count++;
  }
  if (limit) sparseCache.set(data, indices ? indices.subarray(0, count) : null);
  return count;
}

export function getSparseMaskIndices(data: Uint8Array): Uint32Array | null {
  const limit = sparseLimit(data.length);
  if (!limit) return null;
  if (sparseCache.has(data)) return sparseCache.get(data)!;
  let indices = new Uint32Array(Math.min(1024, limit));
  let count = 0;
  for (let i = 0; i < data.length; i++) {
    if (!data[i]) continue;
    if (count === limit) {
      sparseCache.set(data, null);
      return null;
    }
    if (count === indices.length) indices = growIndices(indices, limit);
    indices[count++] = i;
  }
  const result = indices.subarray(0, count);
  sparseCache.set(data, result);
  return result;
}
