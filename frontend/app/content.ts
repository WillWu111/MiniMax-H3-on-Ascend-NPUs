import media from "./media.json";

export const projectLinks = {
  code: "https://github.com/WillWu111/MiniMax-H3-on-Ascend-NPUs",
  paper: "https://arxiv.org/pdf/2612.09934",
} as const;

export const asset = (file: string) => (process.env.NEXT_PUBLIC_BASE_PATH ?? "") + "/" + file;
export const showcase = media.showcase;

const caseTitles: Record<string, string> = {
  subject_motion_09: "Latte Art",
  subject_motion_01: "Red Fox",
  quality_semantics_04: "Fennec Fox",
  VIDGEN5S_0198477: "Man and Cow",
  VIDGEN5S_0784275: "Red Dress",
  VIDGEN5S_0242473: "Leopard",
};

export const comparisons = media.comparisons.map((scene) => ({
  id: scene.id,
  prompt: scene.prompt,
  title: caseTitles[scene.id],
  versions: {
    sol: { ...scene.sol, duration: 121 / 24 },
    ours: { ...scene.ours, duration: 121 / 24 },
  },
}));

export const benchmarkModels = ["MiniMax-H3", "RainFusion", "VSA", "Veda", "Sol-H3", "Ascend-H3"];
type BenchmarkRow = [quality: number[], npu: string | null, gpu: string | null];

// Manuscript Table 1: six VBench dimensions, overall score, then end-to-end latency.
export const benchmark: Record<124 | 345, BenchmarkRow[]> = {
  124: [
    [[93.4, 94.0, 99.1, 66.0, 69.6, 27.9, 75.0], "1439.00", "948.20"],
    [[93.5, 93.7, 99.1, 65.3, 68.1, 26.7, 74.4], "1093.98", null],
    [[93.2, 93.0, 98.8, 64.7, 70.1, 28.9, 74.8], null, "77.25"],
    [[93.4, 93.1, 98.6, 65.9, 69.5, 29.1, 74.9], null, "117.39"],
    [[92.8, 93.2, 98.9, 64.4, 69.8, 28.4, 74.6], null, "64.23"],
    [[93.5, 93.8, 98.9, 66.1, 71.0, 28.8, 75.4], "58.22", "63.87"],
  ],
  345: [
    [[91.4, 89.6, 99.0, 65.5, 70.8, 29.0, 74.2], "8685.86", "4952.82"],
    [[88.6, 89.6, 99.0, 64.3, 69.7, 29.4, 73.4], "5290.99", null],
    [[86.5, 86.8, 98.7, 66.4, 70.5, 29.0, 73.0], null, "229.41"],
    [[91.7, 91.8, 98.6, 66.2, 69.5, 29.7, 74.4], null, "340.02"],
    [[90.0, 88.0, 98.9, 64.6, 68.3, 29.0, 73.1], null, "103.82"],
    [[92.5, 90.0, 98.9, 66.7, 70.6, 29.1, 74.6], "131.0", "103.00"],
  ],
};

const baselineModel = benchmarkModels.indexOf("MiniMax-H3");
const optimizedModel = benchmarkModels.indexOf("Ascend-H3");

export const keyResults = ([
  { device: "Ascend 910B", column: 1 },
  { device: "NVIDIA A100", column: 2 },
] as const).map(({ device, column }) => ({
  device,
  workloads: ([124, 345] as const).map((frames) => {
    const baseline = Number(benchmark[frames][baselineModel][column]);
    const optimized = Number(benchmark[frames][optimizedModel][column]);
    return { frames, value: (baseline / optimized).toFixed(1) };
  }),
}));
