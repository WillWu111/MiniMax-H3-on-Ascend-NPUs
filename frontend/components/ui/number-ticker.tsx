"use client"

import { useEffect, useMemo, useRef, type ComponentPropsWithoutRef } from "react"
import { useInView, useMotionValue, useSpring } from "motion/react"

import { cn } from "@/lib/utils"

interface NumberTickerProps extends ComponentPropsWithoutRef<"span"> {
  value: number
  startValue?: number
  direction?: "up" | "down"
  delay?: number
  decimalPlaces?: number
}

export function NumberTicker({
  value,
  startValue = 0,
  direction = "up",
  delay = 0,
  className,
  decimalPlaces = 0,
  ...props
}: NumberTickerProps) {
  const ref = useRef<HTMLSpanElement>(null)
  const motionValue = useMotionValue(direction === "down" ? value : startValue)
  const springValue = useSpring(motionValue, {
    damping: 25,
    stiffness: 123,
  })
  const isInView = useInView(ref, { once: true, margin: "0px" })
  const formatter = useMemo(() => new Intl.NumberFormat("en-US", {
    minimumFractionDigits: decimalPlaces,
    maximumFractionDigits: decimalPlaces,
  }), [decimalPlaces])
  const target = direction === "down" ? startValue : value

  useEffect(() => {
    if (!isInView || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return
    const timer = setTimeout(() => { motionValue.set(target) }, delay * 1000)
    return () => clearTimeout(timer)
  }, [motionValue, isInView, delay, target])

  useEffect(
    () =>
      springValue.on("change", (latest) => {
        if (ref.current) {
          ref.current.textContent = formatter.format(latest)
        }
      }),
    [springValue, formatter]
  )

  return (
    <span
      ref={ref}
      className={cn(
        "inline-block tabular-nums",
        className
      )}
      {...props}
    >
      {formatter.format(target)}
    </span>
  )
}
