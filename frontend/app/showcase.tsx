"use client";

import { useEffect, useRef, useState, type RefObject, type ReactNode, type CSSProperties } from "react";
import dynamic from "next/dynamic";
import { Maximize, Minimize, Pause, Play, RotateCcw, Volume2, VolumeX } from "lucide-react";
import { Dialog, DialogContent, DialogDescription, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import StarBorder from "@/components/StarBorder";
import { asset, comparisons, showcase } from "./content";
import { Reveal, useMedia } from "./effects";

const DomeGallery = dynamic(() => import("@/components/DomeGallery"), { ssr: false });
const spherePosters = showcase.map(clip => ({ src: asset(clip.poster), alt: "Play " + clip.title }));

function usePauseOffscreen(ref: RefObject<HTMLElement | null>, pause: () => void) {
  const onHide = useRef(pause);
  useEffect(() => { onHide.current = pause; }, [pause]);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting && !node.contains(document.fullscreenElement)) onHide.current();
    });
    const visibility = () => { if (document.hidden) onHide.current(); };
    observer.observe(node);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      observer.disconnect();
      document.removeEventListener("visibilitychange", visibility);
    };
  }, [ref]);
}

export function Showcase() {
  const stage = useRef<HTMLDivElement>(null);
  const from = useRef<HTMLElement | null>(null);
  const [near, setNear] = useState(false);
  const [clip, setClip] = useState<(typeof showcase)[number] | null>(null);
  const mobile = useMedia("(max-width: 680px)");

  useEffect(() => {
    const node = stage.current;
    if (!node) return;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setNear(true);
        observer.disconnect();
      }
    }, { rootMargin: "260px 0px" });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  function play(index: number) {
    from.current = document.activeElement as HTMLElement | null;
    setClip(showcase[index]);
  }

  return (
    <section className="section showcase-section" id="showcase" aria-labelledby="showcase-title">
      <div className="container-x">
        <Reveal className="section-heading">
          <h2 id="showcase-title" tabIndex={-1}>Video showcase</h2>
        </Reveal>
      </div>
      <div ref={stage} className="showcase-space dome-showcase" data-gallery="dome" data-lenis-prevent="">
        {near ? (
          <DomeGallery
            images={spherePosters}
            fit={0.69}
            minRadius={220}
            segments={mobile ? 16 : 22}
            maxVerticalRotationDeg={8}
            grayscale={false}
            overlayBlurColor="#0F0F0F"
            imageBorderRadius="7px"
            padFactor={0.16}
            onSelect={item => {
              const index = spherePosters.findIndex(poster => poster.src === item.src);
              if (index >= 0) play(index);
            }}
          />
        ) : (
          <StarBorder type="button" className="sphere-poster" onClick={() => play(0)} aria-label={"Play " + showcase[0].title}>
            <img src={asset(showcase[0].poster)} alt="" width={1120} height={640} loading="lazy" />
            <Play aria-hidden="true" />
          </StarBorder>
        )}
      </div>
      <div className="container-x">
        <div className="sphere-shelf" aria-label="Showcase videos" role="group" data-lenis-prevent="">
          {showcase.map((item, index) => (
            <StarBorder type="button" className="film-choice" key={item.id} onClick={() => play(index)}>
              <img src={asset(item.poster)} alt="" width={1120} height={640} loading="lazy" />
              <span>{item.title}</span>
            </StarBorder>
          ))}
        </div>
      </div>
      <Dialog open={clip !== null} onOpenChange={open => { if (!open) setClip(null); }}>
        <DialogContent className="showcase-dialog" data-lenis-prevent="" onCloseAutoFocus={event => {
          event.preventDefault();
          const target = from.current?.isConnected ? from.current : document.getElementById("showcase-title");
          target?.focus({ preventScroll: true });
        }}>
          {clip && <>
            <DialogTitle>{clip.title}</DialogTitle>
            <DialogDescription className="sr-only">Ascend-H3 showcase video</DialogDescription>
            <video src={asset(clip.video)} poster={asset(clip.poster)} controls playsInline autoPlay muted aria-label={clip.title} />
          </>}
        </DialogContent>
      </Dialog>
    </section>
  );
}

const comparisonSides = [
  { id: "sol", name: "Sol-H3" },
  { id: "ours", name: "Ascend-H3" },
] as const;

function Control({ label, click, children }: {label: string; click: () => void; children: ReactNode}) {
  return <Tooltip><TooltipTrigger asChild>
    <StarBorder type="button" className="icon-btn" aria-label={label} onClick={click}>{children}</StarBorder>
  </TooltipTrigger><TooltipContent>{label}</TooltipContent></Tooltip>;
}

export function Comparison() {
  const [caseIndex, setCase] = useState(0);
  const [line, setLine] = useState(50);
  const [clock, setClock] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [audible, setAudible] = useState(false);
  const [error, setError] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [canFullscreen, setCanFullscreen] = useState(false);
  const stage = useRef<HTMLDivElement>(null);
  const caseStrip = useRef<HTMLDivElement>(null);
  const left = useRef<HTMLVideoElement>(null);
  const right = useRef<HTMLVideoElement>(null);
  const control = useRef({ caseIndex: 0, clock: 0, active: false, next: 0, generation: 0 });
  const scene = comparisons[caseIndex];
  const total = Math.min(scene.versions.sol.duration, scene.versions.ours.duration);

  function limit() {
    const { sol, ours } = comparisons[control.current.caseIndex].versions;
    return Math.min(sol.duration, ours.duration);
  }

  function seek(video: HTMLVideoElement) {
    if (video.readyState > 0 && Number.isFinite(video.duration) && Math.abs(video.currentTime - control.current.clock) > .009) {
      video.currentTime = Math.min(control.current.clock, video.duration);
    }
  }

  function prime() {
    const sol = left.current, ours = right.current;
    if (!sol || !ours) return [];
    const versions = comparisons[control.current.caseIndex].versions;
    return ([[sol, versions.sol.video], [ours, versions.ours.video]] as const).map(([video, file]) => {
      const url = asset(file);
      if (video.getAttribute("src") !== url) {
        video.preload = "metadata";
        video.src = url;
      }
      seek(video);
      return video;
    });
  }

  function pause() {
    const s = control.current;
    s.active = false;
    s.generation++;
    cancelAnimationFrame(s.next);
    left.current?.pause();
    right.current?.pause();
    setPlaying(false);
  }

  function tick() {
    const s = control.current;
    if (!s.active) return;
    const lead = left.current, follow = right.current;
    if (!lead || !follow) { pause(); return; }
    const end = limit();
    if (lead.readyState >= 2 && !lead.seeking) s.clock = Math.min(lead.currentTime, end);
    if (lead.ended || s.clock >= end - .018) {
      pause();
      s.clock = end;
      setClock(end);
      return;
    }
    if (follow.readyState >= 2 && !follow.seeking && !lead.seeking && Math.abs(follow.currentTime - lead.currentTime) > .09) {
      follow.currentTime = Math.min(lead.currentTime, follow.duration);
    }
    const screenClock = Math.floor(s.clock * 10) / 10;
    setClock((previous) => Math.abs(previous - screenClock) < .079 ? previous : screenClock);
    s.next = requestAnimationFrame(tick);
  }

  async function play() {
    const s = control.current;
    if (s.active) return;
    if (s.clock >= limit() - .03) s.clock = 0;
    const videos = prime();
    if (!videos.length) return;
    const generation = ++s.generation;
    s.active = true;
    setPlaying(true);
    setError(false);
    setClock(s.clock);
    const results = await Promise.allSettled(videos.map((video) => video.play()));
    if (generation !== s.generation || !s.active) return;
    if (results.some((result) => result.status === "rejected")) { pause(); setError(true); return; }
    s.next = requestAnimationFrame(tick);
  }

  function toggle() {
    if (control.current.active) {
      const lead = left.current;
      if (lead?.readyState && !lead.seeking) control.current.clock = Math.min(lead.currentTime, limit());
      pause();
      setClock(control.current.clock);
    } else void play();
  }

  function selectCase(index: number) {
    if (index === control.current.caseIndex) return;
    pause();
    for (const video of [left.current, right.current]) {
      if (video?.hasAttribute("src")) { video.removeAttribute("src"); video.load(); }
    }
    control.current.caseIndex = index;
    control.current.clock = 0;
    setCase(index);
    setClock(0);
    setError(false);
  }

  usePauseOffscreen(stage, pause);
  useEffect(() => {
    function onFullscreen() { setFullscreen(document.fullscreenElement === stage.current); }
    setCanFullscreen(document.fullscreenEnabled);
    document.addEventListener("fullscreenchange", onFullscreen);
    return () => {
      document.removeEventListener("fullscreenchange", onFullscreen);
      cancelAnimationFrame(control.current.next);
    };
  }, []);

  useEffect(() => {
    const strip = caseStrip.current;
    const selected = strip?.querySelector<HTMLButtonElement>('[aria-pressed="true"]');
    if (!strip || !selected) return;
    if (selected.offsetLeft < strip.scrollLeft || selected.offsetLeft + selected.offsetWidth > strip.scrollLeft + strip.clientWidth) {
      strip.scrollLeft = Math.max(0, selected.offsetLeft - (strip.clientWidth - selected.offsetWidth) / 2);
    }
  }, [caseIndex]);

  return (
    <section className="section compare-section" id="compare" aria-labelledby="compare-title">
      <div className="container-x">
        <Reveal className="section-heading">
          <h2 id="compare-title">Case studies</h2>
        </Reveal>
        <div className="case-strip" ref={caseStrip} role="group" aria-label="Comparison cases" data-lenis-prevent="">
          {comparisons.map((item, i) => (
            <StarBorder className="case-tab" key={item.id} type="button" aria-pressed={i === caseIndex} onClick={() => selectCase(i)}>
              <img src={asset(item.versions.ours.poster)} alt="" width={1120} height={640} loading="lazy" /><span>{item.title}</span>
            </StarBorder>
          ))}
        </div>
        <div className="case-heading">
          <h3>{scene.title}</h3>
          <Dialog onOpenChange={(open) => { if (open) pause(); }}>
            <DialogTrigger asChild><StarBorder className="btn prompt-open" type="button">Full prompt</StarBorder></DialogTrigger>
            <DialogContent className="prompt-dialog" data-lenis-prevent="">
              <DialogTitle>{scene.title}</DialogTitle>
              <DialogDescription>{scene.prompt}</DialogDescription>
            </DialogContent>
          </Dialog>
        </div>

        <div className="compare-player" ref={stage} data-layout="split" style={{ "--split": line + "%" } as CSSProperties}>
          <div className="comparison-panes">
            {comparisonSides.map(({ id, name }) => (
              <div className="comparison-pane media-frame" key={id} data-pane={id}>
                <video ref={id === "sol" ? left : right} poster={asset(scene.versions[id].poster)} playsInline muted={id === "sol" || !audible} preload="none" aria-label={name + ": " + scene.title}
                  onLoadedMetadata={(event) => seek(event.currentTarget)}
                  onError={(event) => { if (event.currentTarget.getAttribute("src")) { pause(); setError(true); } }}
                />
              </div>
            ))}
            <div className="comparison-labels" aria-hidden="true">
              {comparisonSides.map(({ id, name }) => <span key={id}>{name}</span>)}
            </div>
            {scene.versions.ours.candidate && <span className="source-label" title="Same prompt; the exact Ascend-H3 video used in the paper is unconfirmed">Candidate clip</span>}
            <div className="wipe">
              <span className="wipe-divider" aria-hidden="true" />
              <input aria-label="Split view divider" aria-valuetext={line + "% Sol-H3, " + (100 - line) + "% Ascend-H3"} type="range" min={0} max={100} value={line} onChange={(event) => setLine(Number(event.currentTarget.value))} />
            </div>
          </div>
          <div className="transport">
            <div className="transport-left">
              <Control label={playing ? "Pause comparison" : "Play comparison"} click={toggle}>{playing ? <Pause /> : <Play />}</Control>
              <Control label="Replay comparison" click={() => {pause(); control.current.clock=0; void play();}}><RotateCcw /></Control>
            </div>
            <input className="scrubber" type="range" min={0} max={total} step={0.01} value={clock} aria-label="Comparison timeline" aria-valuetext={clock.toFixed(2) + " of " + total.toFixed(2) + " seconds"} onChange={(event) => {
              control.current.clock = Number(event.currentTarget.value);
              prime();
              setClock(control.current.clock);
            }} />
            <output className="timecode">{clock.toFixed(2)} / {total.toFixed(2)} s</output>
            <div className="transport-right">
              <Control label={audible ? "Mute Ascend-H3" : "Unmute Ascend-H3"} click={() => setAudible(value => !value)}>{audible ? <Volume2 /> : <VolumeX />}</Control>
              {canFullscreen && <Control label={fullscreen ? "Exit fullscreen" : "Enter fullscreen"} click={() => {
                void (document.fullscreenElement ? document.exitFullscreen() : stage.current?.requestFullscreen())?.catch(() => {});
              }}>{fullscreen ? <Minimize /> : <Maximize />}</Control>}
            </div>
          </div>
          {error && <p className="media-note" role="status">This comparison could not be played.</p>}
        </div>
      </div>
    </section>
  );
}
