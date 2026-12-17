import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatBytes,
  artifactLabel,
  artifactDownloadFilename,
  jobStatusLabel,
  analyzeViewDiagnostics,
  buildDiagnosisPrompt,
  buildRetryPrompt,
  evaluatePromptLimit,
} from '../agent/text2splat/static/graphics/job-helpers.mjs';

test('formatBytes and artifactLabel format file sizes and artifact names', () => {
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(2048), '2.0 KB');
  assert.equal(formatBytes(2 * 1024 * 1024), '2.00 MB');
  assert.equal(formatBytes(-1), '');
  assert.equal(artifactLabel({ name: 'gaussians.ply', bytes: 2048 }), '下载 3DGS 模型（PLY）（2.0 KB）');
  assert.equal(artifactLabel({ name: 'preview.splat', bytes: 1024 }), '下载 SPLAT（1.0 KB）');
  assert.equal(artifactLabel({ name: 'cameras.json', bytes: 256 }), '相机参数（256 B）');
  assert.equal(jobStatusLabel('CONCEPT_READY'), '参考图');
});

test('artifactDownloadFilename creates descriptive download names with title and version', () => {
  const job1 = { spec: { title: '蓝釉小碗' }, version: 2 };
  assert.equal(artifactDownloadFilename({ name: 'gaussians.ply' }, job1), '蓝釉小碗-02.ply');
  assert.equal(artifactDownloadFilename({ name: 'preview.splat' }, job1), '蓝釉小碗-02.splat');
  assert.equal(artifactDownloadFilename({ name: 'cameras.json' }, job1), '蓝釉小碗-02-cameras.json');
  assert.equal(artifactDownloadFilename({ name: 'report.json' }, job1), '蓝釉小碗-02-report.json');

  const job2 = { prompt: '青瓷花瓶/带卷草纹', iteration: 1 };
  assert.equal(artifactDownloadFilename({ name: 'gaussians.ply' }, job2), '青瓷花瓶带卷草纹-01.ply');

  const job3 = { id: 'abcdef1234567890abcdef1234567890' };
  assert.equal(artifactDownloadFilename({ name: 'gaussians.ply' }, job3), 'model-abcdef.ply');
});

test('analyzeViewDiagnostics flags zero-inlier pairs from adjacentOverlap and message fallback', () => {
  const overlap = Array.from({ length: 11 }, (_, i) => ({
    left: `${String(i).padStart(2, '0')}.png`,
    right: `${String(i + 1).padStart(2, '0')}.png`,
    inliers: i === 4 || i === 7 ? 0 : 120 + i,
  }));
  const fromOverlap = analyzeViewDiagnostics({ adjacentOverlap: overlap });
  assert.deepEqual([...fromOverlap.flagged].sort((a, b) => a - b), [4, 5, 7, 8]);
  assert.equal(fromOverlap.pairNotes.get(4), '与下帧 0 匹配');
  assert.equal(fromOverlap.pairNotes.get(0), '邻帧 120 点');

  const fromMessage = analyzeViewDiagnostics({
    message: '11 对相邻视图中有 2 对缺少经几何验证的共同特征（视图编号 5–6, 8–9）。',
  });
  assert.deepEqual([...fromMessage.flagged].sort((a, b) => a - b), [4, 5, 7, 8]);

  const fromReview = analyzeViewDiagnostics({
    review: {
      consistent: false,
      reason: '第 5 至 9 格有把手重影，第 14 至 19 格有杯底条纹',
    },
  });
  assert.deepEqual(
    [...fromReview.flagged].sort((a, b) => a - b),
    [4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18],
  );
  assert.equal(fromReview.pairNotes.get(4), '把手重影');
  assert.equal(fromReview.pairNotes.get(8), '把手重影');
  assert.equal(fromReview.pairNotes.get(13), '杯底条纹');
  assert.equal(fromReview.pairNotes.get(18), '杯底条纹');
  assert.equal(fromReview.anomalyRanges.length, 2);
  assert.equal(fromReview.anomalyRanges[0].label, '第 5 至 9 格');
  assert.equal(fromReview.anomalyRanges[0].startIndex, 4);
  assert.equal(fromReview.anomalyRanges[0].endIndex, 8);
  assert.equal(fromReview.anomalyRanges[0].note, '把手重影');
  assert.equal(fromReview.anomalyRanges[1].label, '第 14 至 19 格');
  assert.equal(fromReview.anomalyRanges[1].startIndex, 13);
  assert.equal(fromReview.anomalyRanges[1].endIndex, 18);
  assert.equal(fromReview.anomalyRanges[1].note, '杯底条纹');
});

test('buildDiagnosisPrompt includes grounded job facts without commanding immediate generation', () => {
  const failedPrompt = buildDiagnosisPrompt({
    status: 'NEEDS_REVIEW',
    spec: { title: '浅青釉陶鸟' },
    message: '视图 5–6 缺少共同特征',
    review: { consistent: false, reason: '羽纹变化' },
  });
  assert.match(failedPrompt, /浅青釉陶鸟/);
  assert.match(failedPrompt, /视图 5–6/);
  assert.match(failedPrompt, /不要直接生成/);

  const readyPrompt = buildDiagnosisPrompt({
    status: 'READY',
    spec: { title: '青瓷花瓶' },
    viewSummary: '已定位 12/12 张视图。相机朝向的最大夹角为 63.4°。',
  });
  assert.match(readyPrompt, /63\.4°/);
  assert.match(readyPrompt, /先不要直接生成/);
});

test('buildRetryPrompt returns failed job prompt or conversational retry phrase', () => {
  assert.equal(
    buildRetryPrompt({ prompt: '生成一只浅青釉陶鸟' }, null),
    '生成一只浅青釉陶鸟',
  );
  assert.equal(
    buildRetryPrompt({ prompt: '生成一只浅青釉陶鸟' }, 'conv-123'),
    '生成一只浅青釉陶鸟',
  );
  assert.equal(
    buildRetryPrompt({}, 'conv-123'),
    '按原要求再试一次。',
  );
  assert.equal(
    buildRetryPrompt(null, null),
    '',
  );
});

test('evaluatePromptLimit provides character count and limit warnings', () => {
  const belowThreshold = evaluatePromptLimit(500);
  assert.equal(belowThreshold.isNearLimit, false);
  assert.equal(belowThreshold.isAtLimit, false);
  assert.equal(belowThreshold.counterText, '');
  assert.equal(belowThreshold.warningText, '');

  const nearLimit = evaluatePromptLimit(1999);
  assert.equal(nearLimit.isNearLimit, true);
  assert.equal(nearLimit.isAtLimit, false);
  assert.equal(nearLimit.counterText, '1,999 / 2,000');
  assert.equal(nearLimit.warningText, '');

  const atLimit = evaluatePromptLimit(2000, false);
  assert.equal(atLimit.isNearLimit, true);
  assert.equal(atLimit.isAtLimit, true);
  assert.equal(atLimit.counterText, '2,000 / 2,000');
  assert.match(atLimit.warningText, /已达到 2,000 字符上限/);

  const typingBeyondLimit = evaluatePromptLimit(2000, true);
  assert.equal(typingBeyondLimit.isAtLimit, true);
  assert.match(typingBeyondLimit.warningText, /后续键入未录入/);

  const afterDelete = evaluatePromptLimit(1997, false);
  assert.equal(afterDelete.isNearLimit, true);
  assert.equal(afterDelete.isAtLimit, false);
  assert.equal(afterDelete.counterText, '1,997 / 2,000');
  assert.equal(afterDelete.warningText, '');
});

