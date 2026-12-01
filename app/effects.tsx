"use client";

import { useEffect, useState, type ReactNode } from "react";
import AnimatedContent from "@/components/AnimatedContent";

export function useMedia(query: string) {
  const [matches, setMatches] = useState(false);
  useEffect(() => {
    const media = matchMedia(query);
    const update = () => setMatches(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [query]);
  return matches;
}

export function Reveal({ children, className }: {children: ReactNode; className?: string}) {
  return <AnimatedContent
    className={className}
    data-scroll-reveal=""
    distance={17}
    duration={0.55}
    initialOpacity={0.64}
    threshold={0.13}
    ease="power2.out"
  >{children}</AnimatedContent>;
}
