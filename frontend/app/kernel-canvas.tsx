"use client";

import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { Color, InstancedMesh, Object3D, OrthographicCamera, Vector3 } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export type EngineMode = "routing" | "pair" | "pages" | "softmax";
const unit = .255;
const blocks = [
  ["A", 64, "#E1FD09"], ["B", 64, "#b9c2ce"], ["C", 32, "#e9c88b"],
  ["D", 16, "#efab90"], ["E", 16, "#cfb7ee"], ["F", 23, "#a5dec6"],
] as const;

function blockPosition(block: number, index: number, compact: boolean) {
  const x = compact ? 1.37 + ((block - 2) % 2) * 1.65 : -3.13 + (block % 3) * 2.53;
  const z = compact ? -.84 + Math.floor((block - 2) / 2) * 1.65 : -1.42 + Math.floor(block / 3) * 2.45;
  return new Vector3(x + index % 4 * unit, .28 + Math.floor(index / 16) * unit, z + Math.floor(index / 4) % 4 * unit);
}

function tilePosition(tile: number, x: number, z: number) {
  return new Vector3((tile === 0 ? -4.45 : .35) + x * unit, .28, -1.02 + z * unit);
}

const tokenDefinitions = blocks.flatMap(([name, count, color], block) => {
  const length = block === 5 ? 32 : count;
  return Array.from({ length }, (_, index) => ({
    name, block, index, masked: index >= count, color,
    routed: blockPosition(block, index, false),
    paired: block < 2
      ? tilePosition(0, index % 8 + block * 8, Math.floor(index / 8))
      : blockPosition(block, index, true),
    packed: block < 2
      ? tilePosition(0, index % 8 + block * 8, Math.floor(index / 8))
      : (() => {
        const page = [0,0,0,2,3,4][block] + Math.floor(index / 16);
        return tilePosition(1, page % 4 * 4 + index % 4, (page > 3 ? 4 : 0) + Math.floor(index % 16 / 4));
      })(),
  }));
});

function CameraControls({ reset }: {reset: number}) {
  const { camera, gl, invalidate, size } = useThree();
  const controls = useRef<OrbitControls | null>(null);
  useEffect(() => {
    const orbit = new OrbitControls(camera, gl.domElement);
    orbit.enablePan = false;
    orbit.enableZoom = false;
    orbit.enableDamping = true;
    orbit.dampingFactor = .15;
    orbit.minPolarAngle = Math.PI * .17;
    orbit.maxPolarAngle = Math.PI * .46;
    orbit.target.set(0, .25, 0);
    orbit.update();
    orbit.saveState();
    const redraw = () => invalidate();
    orbit.addEventListener("change", redraw);
    gl.domElement.style.touchAction = "pan-y";
    controls.current = orbit;
    return () => {
      orbit.removeEventListener("change", redraw);
      orbit.dispose();
      controls.current = null;
    };
  }, [camera, gl, invalidate]);
  useEffect(() => {
    if (camera instanceof OrthographicCamera) {
      camera.zoom = Math.min(size.width / 11.4, size.height / 6.7);
      camera.updateProjectionMatrix();
      controls.current?.saveState();
      invalidate();
    }
  }, [camera, size.width, size.height, invalidate]);
  useEffect(() => {
    controls.current?.reset();
    camera.position.set(8.6, 8.1, 11.5);
    controls.current?.target.set(0, .25, 0);
    controls.current?.update();
    invalidate();
  }, [reset, camera, invalidate]);
  useFrame(() => { controls.current?.update(); });
  return null;
}

function Tokens({ mode, reduce }: {mode: EngineMode; reduce: boolean}) {
  const mesh = useRef<InstancedMesh>(null);
  const { invalidate } = useThree();
  const dummy = useMemo(() => new Object3D(), []);
  const positions = useMemo(() => tokenDefinitions.map((token) => token.routed.clone()), []);
  const palette = useMemo(() => tokenDefinitions.map((token) => new Color(token.masked ? "#5b5b5b" : token.color)), []);

  useLayoutEffect(() => {
    const target = mesh.current;
    if (!target) return;
    palette.forEach((color, i) => target.setColorAt(i, color));
    if (target.instanceColor) target.instanceColor.needsUpdate = true;
  }, [palette]);
  useEffect(() => { invalidate(); }, [mode, invalidate]);

  useFrame(({ clock }, delta) => {
    const target = mesh.current;
    if (!target) return;
    const a = reduce ? 1 : 1 - Math.exp(-Math.min(delta, .08) * 7);
    const pulse = mode === "softmax" ? Math.floor(clock.elapsedTime * 1.15) % 2 : -1;
    tokenDefinitions.forEach((token, i) => {
      const desired = mode === "routing" ? token.routed : mode === "pair" ? token.paired : token.packed;
      positions[i].lerp(desired, a);
      dummy.position.copy(positions[i]);
      const highlight = pulse === (token.block < 2 ? 0 : 1) && !reduce && !token.masked;
      dummy.scale.set(
        token.masked ? .78 : highlight ? 1.06 : 1,
        token.masked ? .2 : highlight ? 1.2 : 1,
        token.masked ? .78 : highlight ? 1.06 : 1,
      );
      dummy.updateMatrix();
      target.setMatrixAt(i, dummy.matrix);
    });
    target.instanceMatrix.needsUpdate = true;
  });

  return (
    <instancedMesh ref={mesh} args={[undefined, undefined, tokenDefinitions.length]} frustumCulled={false}>
      <boxGeometry args={[.206, .206, .206]} />
      <meshStandardMaterial color="#ffffff" roughness={.59} metalness={.13} />
    </instancedMesh>
  );
}

function Platforms({mode}: {mode: EngineMode}) {
  if (mode === "routing") return (
    <>
      {blocks.map(([name], i) => <mesh key={name} position={blockPosition(i, 0, false).add(new Vector3(.38,-.22,.38))}>
        <boxGeometry args={[1.16,.1,1.16]} /><meshStandardMaterial color="#282828" roughness={.85}/>
      </mesh>)}
    </>
  );
  return (
    <>
      {[0,1].map((tile) => <mesh key={tile} position={tilePosition(tile, 7.5,3.5).add(new Vector3(0,-.225,0))}>
        <boxGeometry args={[4.25,.105,2.24]} /><meshStandardMaterial color={tile === 0 ? "#282828" : "#353535"} roughness={.78}/>
      </mesh>)}
    </>
  );
}

export default function KernelCanvas({ mode, visible, reduced, reset, fallback }: {
  mode: EngineMode; visible: boolean; reduced: boolean; reset: number; fallback: React.ReactNode;
}) {
  return (
    <Canvas
      dpr={[1, 1.7]}
      orthographic
      camera={{ position: [8.6, 8.1, 11.5], near: .1, far: 120 }}
      gl={{ antialias: true, powerPreference: "high-performance" }}
      frameloop={visible && !reduced ? "always" : "demand"}
      onCreated={({ gl }) => { gl.domElement.dataset.engineCanvas = "ready"; }}
      fallback={fallback}
    >
      <color attach="background" args={["#0F0F0F"]} />
      <ambientLight intensity={1.12} />
      <directionalLight position={[2,8,3]} intensity={2.7} color="#ffffff" />
      <directionalLight position={[-7,3,-5]} intensity={.85} color="#c4c4c4" />
      <gridHelper args={[24, 30, "#404040", "#282828"]} position={[0,-.11,0]} />
      <Platforms mode={mode} />
      <Tokens mode={mode} reduce={reduced} />
      <CameraControls reset={reset} />
    </Canvas>
  );
}
