"use client";

import StarBorder from "@/components/StarBorder";
import { Reveal } from "./effects";
import { useState } from "react";
import { ChevronDown } from "lucide-react";
import { asset, benchmark, benchmarkModels, comparisons } from "./content";

const details = [
  "Subject consistency", "Background consistency", "Motion smoothness",
  "Aesthetic quality", "Imaging quality", "Overall consistency",
];

function Benchmarks() {
  const [frames, setFrames] = useState<124 | 345>(124);
  const [device, setDevice] = useState<"npu" | "gpu">("npu");
  const [expanded, setExpanded] = useState(false);
  const rows = benchmark[frames];
  const hardware = device === "npu" ? "Ascend 910B" : "NVIDIA A100";
  return (
    <div className="benchmark-content">
        <div className="benchmark-controls">
          <div className="segmented" role="group" aria-label="Video length">
            {([124, 345] as const).map((count) => <StarBorder key={count} type="button" aria-pressed={frames === count} onClick={() => setFrames(count)}>{count} frames</StarBorder>)}
          </div>
          <div className="segmented" role="group" aria-label="Benchmark device">
            <StarBorder type="button" aria-pressed={device === "npu"} onClick={() => setDevice("npu")}>Ascend 910B</StarBorder>
            <StarBorder type="button" aria-pressed={device === "gpu"} onClick={() => setDevice("gpu")}>NVIDIA A100</StarBorder>
          </div>
          <StarBorder className="btn metric-toggle" type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
            {expanded ? "Fewer metrics" : "All VBench metrics"} <ChevronDown size={17} />
          </StarBorder>
        </div>
        <div className="table-scroll" tabIndex={0} role="region" aria-label="VBench and latency table">
          <table data-expanded={expanded}>
            <caption className="sr-only">VBench and {hardware} latency at 1344 × 768, {frames} frames</caption>
            <thead>
              <tr><th scope="col">Method</th><th scope="col">Overall VBench</th><th scope="col">Latency</th>
                {expanded && details.map((title) => <th scope="col" key={title}>{title}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map(([quality, npu, gpu], index) => {
                const model = benchmarkModels[index];
                const seconds = device === "npu" ? npu : gpu;
                return (
                  <tr key={model} className={index === rows.length - 1 ? "benchmark-ours" : undefined}>
                    <th scope="row">{model}</th>
                    <td>{quality[6].toFixed(1)}%</td>
                    <td>{seconds ? seconds + " s" : "N/A"}</td>
                    {expanded && quality.slice(0, 6).map((value, metric) => <td key={metric}>{value.toFixed(1)}%</td>)}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
    </div>
  );
}

export function Experiments() {
  return (
    <section className="section experiment-section" id="benchmarks" aria-labelledby="benchmark-title">
      <div className="container-x">
        <Reveal className="section-heading"><h2 id="benchmark-title">Experimental results</h2></Reveal>
        <div className="experiment-title"><h3>Qualitative comparison</h3><StarBorder as="a" href="#compare" className="btn">Compare the cases</StarBorder></div>
        <div className="experiment-films" data-lenis-prevent="">
          {comparisons.map((scene) => <figure key={scene.id}>
            <img src={asset(scene.versions.ours.poster)} alt={scene.title} width={1120} height={640} loading="lazy" />
            <figcaption>{scene.title}</figcaption>
          </figure>)}
        </div>
        <details className="disclosure benchmark-details">
          <StarBorder as="summary">Benchmark table <ChevronDown size={17} /></StarBorder>
          <Benchmarks />
        </details>
      </div>
    </section>
  );
}

const deployment = [
  ["third", "1/3 pipeline", "Kirin 9000"],
  ["half", "1/2 pipeline", "Ascend NPU"],
  ["full", "Full-resolution", "Dense H3"],
] as const;

export function Deployment() {
  return (
    <section className="section deployment-section" id="deployment" aria-labelledby="deployment-title">
      <div className="container-x">
        <Reveal className="section-heading"><h2 id="deployment-title">Deployment</h2></Reveal>
        <ul className="device-options" aria-label="Deployment hardware">
          <li>Ascend 910B</li><li>Ascend 910B3</li><li>Kirin 9000</li>
        </ul>
        <div className="deployment-grid">
          {deployment.map(([id, stage, device]) => (
            <figure key={id}>
              <img src={asset("assets/evidence/aurora-" + id + ".jpg")} alt={"A reindeer beneath the aurora, " + stage} width={318} height={198} loading="lazy" />
              <figcaption><span className="mono-label">{stage}</span><h3>{device}</h3></figcaption>
            </figure>
          ))}
        </div>
      </div>
    </section>
  );
}
