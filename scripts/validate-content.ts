import { formatValidationError, validateAllContent } from '../src/content/validate-all';

const showKnownBad = process.argv.includes('--all');
const report = validateAllContent({
  knownBad: showKnownBad ? new Set() : undefined,
});

if (report.knownBadErrors.length > 0) {
  console.warn(
    `Skipping ${report.knownBadErrors.length} known legacy content issue(s) (see docs/PHASE_1_NOTES.md). Run with --all to inspect them.`
  );
}

if (report.errors.length > 0) {
  for (const err of report.errors) {
    console.error(formatValidationError(err));
  }
  console.error(
    `\nContent validation failed: ${report.errors.length} error(s) across ${report.checkedModules} module(s) and ${report.checkedChapters} chapter(s).`
  );
  process.exit(1);
}

console.log(
  `Content validation passed: ${report.checkedModules} module(s), ${report.checkedChapters} chapter(s) checked.`
);
