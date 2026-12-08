import { Mark, SiteHeader, Hero, KeyResults } from "./opening";
import { Showcase, Comparison } from "./showcase";
import { Method } from "./method";
import { Engine, FullStack } from "./engine";
import { Experiments, Deployment } from "./experiments";
import { ScrollDirector } from "./scroll-director";
import { Reveal } from "./effects";
import { projectLinks } from "./content";

export default function Home() {
  return (
    <>
      <ScrollDirector />
      <a className="skip-link" href="#showcase">Skip to videos</a>
      <SiteHeader />
      <main id="top">
        <Hero />
        <KeyResults />
        <div className="showcase-chapter"><Showcase /><Comparison /></div>
        <Method />
        <Engine />
        <FullStack />
        <Experiments />
        <Deployment />
      </main>
      <footer className="site-footer" id="resources" aria-labelledby="resources-title">
        <Reveal className="container-x resources-grid">
          <div>
            <a className="brand" href="#top"><Mark /> <span>Ascend-H3</span></a>
            <h2 id="resources-title">Paper &amp; resources</h2>
            <p>MiniMax-H3 on Ascend NPUs: Comprehensive Optimization for Efficient Deployment.</p>
          </div>
          <div className="resource-status">
            <strong><a href={projectLinks.paper} target="_blank" rel="noopener noreferrer">Paper</a> · <a href={projectLinks.code} target="_blank" rel="noopener noreferrer">Code</a></strong>
          </div>
        </Reveal>
      </footer>
    </>
  );
}
