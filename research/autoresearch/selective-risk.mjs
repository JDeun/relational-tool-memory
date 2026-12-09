export function maximumCoverage(entries, riskGoal) {
  let coverage = 0, wrong = 0;
  for (const {mass, risk} of [...entries].sort((a, b) => a.risk - b.risk)) {
    const affordable = risk <= riskGoal ? mass :
      Math.min(mass, Math.max(0, riskGoal * coverage - wrong) / (risk - riskGoal));
    coverage += affordable;
    wrong += affordable * risk;
  }
  return {coverage, wrong};
}
