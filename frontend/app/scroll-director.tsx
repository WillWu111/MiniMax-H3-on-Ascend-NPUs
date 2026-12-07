"use client";

import { useEffect } from "react";
import Lenis from "lenis";

export function ScrollDirector() {
  useEffect(() => {
    let disposed = false;
    let revert: (() => void) | undefined;
    void Promise.all([import("gsap"), import("gsap/ScrollTrigger")]).then(([{ gsap }, { ScrollTrigger }]) => {
      if (disposed) return;
      gsap.registerPlugin(ScrollTrigger);
      const media = gsap.matchMedia();

      media.add("(min-width: 900px) and (pointer: fine) and (prefers-reduced-motion: no-preference)", () => {
        const lenis = new Lenis({
          autoRaf: false,
          anchors: true,
          syncTouch: false,
          prevent: (node) => node.hasAttribute("data-lenis-prevent") || document.body.hasAttribute("data-scroll-locked"),
        });
        lenis.on("scroll", ScrollTrigger.update);
        const tick = (seconds: number) => lenis.raf(seconds * 1000);
        gsap.ticker.add(tick);

        return () => {
          gsap.ticker.remove(tick);
          lenis.destroy();
        };
      });
      revert = () => media.revert();
    }).catch(() => {});
    return () => { disposed = true; revert?.(); };
  }, []);

  return null;
}
