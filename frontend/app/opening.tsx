"use client";

import { useEffect, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import StrokeText from "@/components/StrokeText";
import BubbleMenu from "@/components/BubbleMenu";
import StarBorder from "@/components/StarBorder";
import { NumberTicker } from "@/components/ui/number-ticker";
import { asset, keyResults, projectLinks, showcase } from "./content";

const menuItems = [
  { label: "Showcase", href: "#showcase", rotation: -3 },
  { label: "Case studies", href: "#compare", rotation: 2 },
  { label: "Method", href: "#method", rotation: -2 },
  { label: "NPU Engine", href: "#engine", rotation: 2 },
  { label: "Experiments", href: "#benchmarks", rotation: -2 },
  { label: "Paper & resources", href: "#resources", rotation: 3 },
].map(item => ({ ...item, hoverStyles: { bgColor: "#E1FD09", textColor: "#0F0F0F" } }));

export function Mark() {
  return <span className="brand-mark" aria-hidden="true"><i /><i /><i /><i /></span>;
}

export function SiteHeader() {
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const update = () => setScrolled(window.scrollY > 24);
    update();
    window.addEventListener("scroll", update, { passive: true });
    return () => window.removeEventListener("scroll", update);
  }, []);
  return (
    <header className="topbar bubble-topbar" data-solid={scrolled}>
      <BubbleMenu
        logo={<a href="#top" className="brand"><Mark /><span>Ascend-H3</span></a>}
        menuAriaLabel="Open menu"
        items={menuItems}
        menuBg="#282828"
        menuContentColor="#f5f5f5"
        animationDuration={0.34}
        staggerDelay={0.063}
        useFixedPosition
        className="site-bubble"
      />
    </header>
  );
}

const openingClip = showcase.find((clip) => clip.id === "background_02") ?? showcase[0];

export function Hero() {
  const video = useRef<HTMLVideoElement>(null);
  const [playing, setPlaying] = useState(false);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    const media = video.current;
    if (!media) return;
    const motion = matchMedia("(prefers-reduced-motion: reduce)");
    const connection = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection;
    let entered = false;
    let visible = false;
    let resume = false;
    const update = () => {
      if (!visible || document.hidden) {
        if (!media.paused) {
          resume = true;
          media.pause();
        }
        return;
      }
      const autoStart = !entered && !motion.matches && !connection?.saveData;
      entered = true;
      if (autoStart || resume) {
        resume = false;
        void media.play().catch(() => {});
      }
    };
    const observer = new IntersectionObserver(([entry]) => {
      visible = entry.intersectionRatio >= .28;
      update();
    }, { threshold: .28 });
    observer.observe(media);
    document.addEventListener("visibilitychange", update);
    return () => {
      observer.disconnect();
      document.removeEventListener("visibilitychange", update);
      media.pause();
    };
  }, []);

  const playbackAction = playing ? "Pause background video" : "Play background video";
  function toggleVideo() {
    const media = video.current;
    if (!media) return;
    if (media.paused) void media.play().catch(() => {});
    else media.pause();
  }

  return (
    <section id="opening-film" className="cinema" aria-labelledby="home-title" style={{ backgroundImage: "url(" + asset(openingClip.poster) + ")" }}>
      <video
        ref={video}
        className="cinema-video"
        src={asset(openingClip.video)}
        poster={asset(openingClip.poster)}
        aria-hidden="true"
        preload="metadata"
        muted
        loop
        playsInline
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onError={() => setUnavailable(true)}
      />
      <div className="cinema-veil" aria-hidden="true" />
      <div className="container-x cinema-inner">
        <div className="cinema-copy">
          <h1 id="home-title" className="cinema-title">
            <span className="sr-only">Ascend-H3</span>
            <span className="cinema-stroke" aria-hidden="true">
              <StrokeText
                text="ASCEND-H3"
                fontSize={154}
                fontWeight={750}
                fontFamily="var(--font-geist-sans), system-ui, sans-serif"
                letterSpacing={0}
                strokeColor="var(--accent)"
                fillColor="var(--text)"
                strokeWidth={1.7}
                drawDuration={1.24}
                fillDelay={0.06}
                stagger={0.036}
                fillMode="wipe"
              />
            </span>
          </h1>
          <p>Efficient video generation on Ascend.</p>
          <div className="cinema-actions">
            <StarBorder as="a" className="btn btn-primary" href="#showcase" alwaysOn color="#ffffff" trailColor="#f8ffcc" glow={0.25}><Play size={16} /> Explore results</StarBorder>
            <StarBorder as="a" className="btn btn-quiet cinema-secondary" href={projectLinks.code} target="_blank" rel="noopener noreferrer">Code</StarBorder>
            <StarBorder as="a" className="btn btn-quiet cinema-secondary" href={projectLinks.paper} target="_blank" rel="noopener noreferrer">Paper</StarBorder>
          </div>
        </div>
        {!unavailable && (
          <StarBorder type="button" className="icon-btn cinema-toggle" aria-label={playbackAction} title={playbackAction} onClick={toggleVideo}>
            {playing ? <Pause size={18} aria-hidden="true" /> : <Play size={18} aria-hidden="true" />}
          </StarBorder>
        )}
      </div>
    </section>
  );
}

export function KeyResults() {
  return (
    <section className="key-results" id="results" aria-label="End-to-end speedup">
      <div className="container-x">
        <div className="key-grid">
          {keyResults.map(({ device, workloads }) => (
            <div className="key-stat" key={device}>
              <h2 className="key-device">{device}</h2>
              <dl className="key-workloads">
                {workloads.map(({ frames, value }) => (
                  <div key={frames}>
                    <dt>{frames} frames</dt>
                    <dd>
                      <strong aria-label={value + " times"}>
                        <NumberTicker value={Number(value)} decimalPlaces={1} className="counter-value" aria-hidden="true" />
                        <span aria-hidden="true">×</span>
                      </strong>
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          ))}
        </div>
        <p className="key-context">1344 × 768 · vs. MiniMax-H3<span className="sr-only"> on the same device</span></p>
      </div>
    </section>
  );
}
