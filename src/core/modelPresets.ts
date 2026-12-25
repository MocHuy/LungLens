export const MODEL_PRESETS = [
  { id: '03', label: '03 Baseline', group: 'baseline', note: 'Student chỉ học 40 CT có mask thật (scarce40)' },
  { id: '05', label: '05 SO Student', group: 'student', note: 'Single Output: Strong + pseudo-mask 04' },
  { id: '06', label: '06 DO Student', group: 'student', note: 'Dual Output: mask + nhánh box phụ' },
  { id: '05.1', label: '05.1 SO + LCG', group: 'variant', note: 'SO Student + Local Contrast Gates (+3.122 tham số)' },
  { id: '05.2', label: '05.2 SO + Tri-Planar', group: 'variant', note: 'SO Student + Tri-Planar Decoder (+37.440 tham số)' },
  { id: '06.1', label: '06.1 DO + LCG', group: 'variant', note: 'DO Student + Local Contrast Gates' },
  { id: '06.2', label: '06.2 DO + Tri-Planar', group: 'variant', note: 'DO Student + Tri-Planar Decoder' },
  { id: '02-box', label: '02 Teacher Box', group: 'teacher', note: 'Crop định vị từ box — ghi riêng khi đối chiếu' },
  { id: '02-point', label: '02 Teacher Point', group: 'teacher', note: 'Crop định vị từ điểm — ghi riêng khi đối chiếu' },
] as const;

/**
 * Resolve prediction display label without guessing model identity from ambiguous filenames.
 * Only user-entered names or explicit trusted metadata are used as model labels.
 */
export function resolvePredictionLabel(input: {
  userLabel?: string;
  trustedMetaLabel?: string;
  fallbackFileName: string;
}): { label: string; labelSource: 'user' | 'metadata' | 'filename_raw' } {
  const userTrim = input.userLabel?.trim();
  if (userTrim) {
    return { label: userTrim, labelSource: 'user' };
  }
  const metaTrim = input.trustedMetaLabel?.trim();
  if (metaTrim) {
    return { label: metaTrim, labelSource: 'metadata' };
  }
  // Keep raw filename clearly marked as filename, never infer "05 SO Student" etc.
  return { label: input.fallbackFileName, labelSource: 'filename_raw' };
}
