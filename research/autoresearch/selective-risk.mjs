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

export function allocate(estimated, target) {
  const acceptance = Array(estimated.length).fill(0);
  let remaining = maximumCoverage(estimated, target).coverage;
  const order = estimated.map((row, i) => ({...row, i})).sort((a, b) => a.risk - b.risk);
  for (let start = 0; start < order.length && remaining > 0;) {
    let end = start + 1;
    while (end < order.length && order[end].risk - order[start].risk <= 1e-12) end++;
    const tied = order.slice(start, end);
    const mass = tied.reduce((total, row) => total + row.mass, 0);
    const fraction = Math.min(1, remaining / mass);
    for (const {i} of tied) acceptance[i] = fraction;
    remaining -= fraction * mass;
    start = end;
  }
  return acceptance;
}
