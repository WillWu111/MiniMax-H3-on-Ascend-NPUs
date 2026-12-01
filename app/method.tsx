"use client";

import { Reveal } from "./effects";
import { useRef } from "react";
import { Film, Layers3, Network, ZoomIn } from "lucide-react";
import { useInView, useReducedMotion } from "motion/react";
import StarBorder from "@/components/StarBorder";
import { AnimatedBeam } from "@/components/ui/animated-beam";
import { asset } from "./content";

const paperFigure = asset("assets/evidence/figure-04a-cr-dmd.png");

export function Method() {
  const reduced = useReducedMotion();
  const flow = useRef<HTMLDivElement>(null);
  const student = useRef<HTMLDivElement>(null);
  const upsampler = useRef<HTMLDivElement>(null);
  const teacher = useRef<HTMLDivElement>(null);
  const visible = useInView(flow);
  const steps = [
    { name: "Low-res student", node: student, Icon: Film },
    { name: "Frozen upsampler", node: upsampler, Icon: Layers3 },
    { name: "High-res PDMD", node: teacher, Icon: Network },
  ];
  return (
    <section id="method" className="section method-chapter" aria-labelledby="method-title">
      <div className="container-x">
        <Reveal className="section-heading">
          <div>
            <h2 id="method-title">Method</h2>
            <p>Cross-resolution distillation</p>
          </div>
        </Reveal>
        <figure className="method-paper">
          <img src={paperFigure} width={1680} height={595} loading="lazy" decoding="async"
            alt="Cross-resolution distillation training with a frozen upsampler, high-resolution PDMD, and a low-resolution GAN loss." />
          <figcaption>
            <span className="mono-label">Figure 4(a)</span>
            <StarBorder as="a" className="icon-btn" href={paperFigure} target="_blank" rel="noopener"
              aria-label="Open Figure 4(a) at full size (new tab)" title="Open full-size figure">
              <ZoomIn aria-hidden="true" />
            </StarBorder>
          </figcaption>
        </figure>
        <article className="method-module" aria-labelledby="distillation-title">
          <header className="method-module-heading">
            <span className="mono-label">CR-DMD</span>
            <h3 id="distillation-title">Coarse draft</h3>
          </header>
          <div className="distillation-flow" ref={flow} role="group" aria-label="CR-DMD training flow">
            {steps.map(({ name, node, Icon }) => (
              <div className="distillation-node" key={name} ref={node}>
                <Icon size={21} aria-hidden="true" />
                <span>{name}</span>
              </div>
            ))}
            <div className="distillation-side">Low-res GAN loss</div>
            {visible && !reduced && (
              <>
                <AnimatedBeam containerRef={flow} fromRef={student} toRef={upsampler} gradientStartColor="#f5f5f5" gradientStopColor="var(--accent)" pathColor="#777777" duration={3.9} />
                <AnimatedBeam containerRef={flow} fromRef={upsampler} toRef={teacher} gradientStartColor="#f5f5f5" gradientStopColor="var(--accent)" pathColor="#777777" duration={3.9} delay={0.65} />
              </>
            )}
          </div>
        </article>
      </div>
    </section>
  );
}
