import type { Metadata } from "next";
import { GeistSans } from "geist/font/sans";
import { GeistMono } from "geist/font/mono";
import type { ReactNode } from "react";
import { TooltipProvider } from "@/components/ui/tooltip";
import "lenis/dist/lenis.css";
import "./globals.css";

export const metadata: Metadata = {
  title: "Ascend-H3 | Research Showcase",
  description: "Video results and the methods behind efficient MiniMax-H3 generation on Ascend NPUs.",
  robots: { index: false, follow: false },
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={GeistSans.variable + " " + GeistMono.variable}>
      <body><TooltipProvider delayDuration={250}>{children}</TooltipProvider></body>
    </html>
  );
}
