"use client";

import StarBorder from "@/components/StarBorder";
import { Reveal } from "./effects";
import { Component, useEffect, useRef, useState, type ReactNode } from "react";
import dynamic from "next/dynamic";
import { ChevronRight, Cpu, Layers3, Pause, Play, RotateCcw, Scissors, Timer, Workflow } from "lucide-react";
import { useReducedMotion } from "motion/react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import LogoLoop, { type LogoItem } from "@/components/LogoLoop";
import type { EngineMode } from "./kernel-canvas";

const KernelCanvas = dynamic(() => import("./kernel-canvas"), { ssr: false });
const modes: { id: EngineMode; title: string; text: string }[] = [
  { id: "routing", title: "Video tokens", text: "Top-k KV64 blocks" },
  { id: "pair", title: "KV64 → KV128", text: "Two KV64 blocks per tile" },
  { id: "pages", title: "Boundary Page16", text: "Page F7: 7 valid, 9 masked" },
  { id: "softmax", title: "Online Softmax", text: "" },
];

function TileFallback({mode}: {mode: EngineMode}) {
  const second = mode === "pages" || mode === "softmax" ? ["C","C","D","E","F","F7","–","–"] : ["B","B","B","B","B","B","B","B"];
  return <div className="tile-fallback" aria-label="KV block layout">
    {(mode === "routing" ? [["A","A","A","A"],["B","B","B","B"],["C","C","D","E","F","F7"]] : [["A","A","A","A","B","B","B","B"], ...(mode === "pair" ? [] : [second])]).map((row, j) => (
      <div key={j}>{row.map((token, i) => <span key={i} className={"token-" + token[0].toLowerCase()}>{token}</span>)}</div>
    ))}
  </div>;
}

class CanvasBoundary extends Component<{ children: ReactNode; fallback: ReactNode }, { unavailable: boolean }> {
  state = { unavailable: false };
  static getDerivedStateFromError() { return { unavailable: true }; }
  render() { return this.state.unavailable ? this.props.fallback : this.props.children; }
}

export function Engine() {
  const [mode, setMode] = useState<EngineMode>("routing");
  const [mounted, setMounted] = useState(false);
  const [visible, setVisible] = useState(false);
  const [reset, resetView] = useState(0);
  const stage = useRef<HTMLDivElement>(null);
  const reduced = !!useReducedMotion();

  useEffect(() => {
    if (!stage.current) return;
    const node = stage.current;
    const loader = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) { setMounted(true); loader.disconnect(); }
    }, {rootMargin: "320px 0px"});
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting), {threshold: .05});
    loader.observe(node);
    observer.observe(node);
    return () => { loader.disconnect(); observer.disconnect(); };
  }, []);

  const fallback = <TileFallback mode={mode} />;
  return (
    <section id="engine" className="section engine-section paper-engine" aria-labelledby="engine-title">
      <div className="container-x">
        <Reveal className="section-heading"><h2 id="engine-title">NPU-efficient VSA</h2><Cpu className="section-icon" aria-hidden="true" /></Reveal>
        <Tabs value={mode} onValueChange={(value) => setMode(value as EngineMode)} className="paper-tabs engine-tabs">
          <TabsList className="paper-tab-list" aria-label="NPU block packing stages">
            {modes.map((item) => <TabsTrigger key={item.id} value={item.id}>{item.title}</TabsTrigger>)}
          </TabsList>
          {modes.map((item) => <TabsContent key={item.id} value={item.id} className="engine-description">
            {item.id === "softmax" ? <span className="compute-flow">QK <ChevronRight /> Shared normalization <ChevronRight /> PV</span> : item.text}
          </TabsContent>)}
        </Tabs>
      </div>
      <div className="engine-stage" ref={stage} data-engine-mode={mode} data-lenis-prevent="" aria-label="Three-dimensional token packing">
        {mounted ? <CanvasBoundary fallback={fallback}>
          <KernelCanvas mode={mode} reset={reset} visible={visible} reduced={reduced} fallback={fallback} />
        </CanvasBoundary> : fallback}
        <div className="container-x engine-stage-controls">
          <span className="engine-chip"><Layers3 size={16} /> {mode === "routing" ? "Logical KV64 blocks" : "Physical KV128 tiles"}</span>
          <Tooltip>
            <TooltipTrigger asChild>
              <StarBorder type="button" className="icon-btn engine-reset" aria-label="Reset 3D view" onClick={() => resetView((value) => value + 1)}><RotateCcw /></StarBorder>
            </TooltipTrigger>
            <TooltipContent>Reset 3D view</TooltipContent>
          </Tooltip>
        </div>
      </div>
    </section>
  );
}

const stack = [
  { title: "Layer pruning", Icon: Scissors },
  { title: "W8A8 quantization", Icon: Cpu },
  { title: "Hybrid parallelism", Icon: Workflow },
  { title: "AdaLN precomputation", Icon: Timer },
].map(({ title, Icon }) => ({
  title,
  node: <div className="stack-module"><Icon size={25} aria-hidden="true" /><h3>{title}</h3></div>,
}));

const renderStackCard = (item: LogoItem) => "node" in item ? item.node : null;

export function FullStack() {
  const [paused, setPaused] = useState(false);
  const action = paused ? "Resume optimization loop" : "Pause optimization loop";

  return (
    <section id="full-stack" className="section full-stack" aria-labelledby="stack-title">
      <div className="container-x">
        <Reveal className="section-heading stack-heading">
          <h2 id="stack-title">Full-stack optimization</h2>
          <Tooltip>
            <TooltipTrigger asChild>
              <StarBorder type="button" className="icon-btn stack-loop-toggle" aria-label={action} onClick={() => setPaused((value) => !value)}>
                {paused ? <Play aria-hidden="true" /> : <Pause aria-hidden="true" />}
              </StarBorder>
            </TooltipTrigger>
            <TooltipContent>{action}</TooltipContent>
          </Tooltip>
        </Reveal>
        <LogoLoop
          className="stack-loop"
          logos={stack}
          renderItem={renderStackCard}
          ariaLabel="Optimization techniques"
          speed={paused ? 0 : 54}
          gap={14}
          pauseOnHover
          draggable
          fadeOut
          fadeOutWidth={0.055}
          intro={false}
        />
        <ul className="stack-list" role="list" aria-label="Optimization techniques">
          {stack.map(({ title, node }) => <li key={title}>{node}</li>)}
        </ul>
      </div>
    </section>
  );
}
