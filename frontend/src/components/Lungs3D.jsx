import React, { useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";

const COLOR_MAP = {
  idle: {
    base: new THREE.Color("#0ea5e9"),
    emissive: new THREE.Color("#0369a1"),
  },
  Normal: {
    base: new THREE.Color("#10b981"),
    emissive: new THREE.Color("#047857"),
  },
  TB: {
    base: new THREE.Color("#ef4444"),
    emissive: new THREE.Color("#991b1b"),
  },
};

function LungAnatomy({ status }) {
  const groupRef = useRef(null);
  const lobeMaterialsRef = useRef([]);
  const lesionRef = useRef(null);

  const targetPalette = useMemo(() => {
    return COLOR_MAP[status] || COLOR_MAP.idle;
  }, [status]);

  const tracheaRings = useMemo(() => [0, 1, 2, 3, 4, 5], []);

  useFrame((state, delta) => {
    const t = state.clock.getElapsedTime();

    if (groupRef.current) {
      // Gentle physiological breathing motion
      const breath = 1 + Math.sin(t * 1.9) * 0.025;
      groupRef.current.scale.set(breath, 1 + Math.sin(t * 1.9) * 0.015, breath);
      groupRef.current.rotation.y = Math.sin(t * 0.35) * 0.14;
    }

    const lerpFactor = Math.min(1, delta * 4.5);
    lobeMaterialsRef.current.forEach((mat) => {
      if (!mat) return;
      mat.color.lerp(targetPalette.base, lerpFactor);
      mat.emissive.lerp(targetPalette.emissive, lerpFactor);
    });

    if (lesionRef.current) {
      const mat = lesionRef.current.material;
      const targetOpacity = status === "TB" ? 0.55 + Math.sin(t * 4.0) * 0.2 : 0;
      mat.opacity += (targetOpacity - mat.opacity) * lerpFactor;
      lesionRef.current.visible = mat.opacity > 0.02;
    }
  });

  const registerMaterial = (idx) => (el) => {
    lobeMaterialsRef.current[idx] = el;
  };

  const lungMatProps = {
    color: "#0ea5e9",
    emissive: "#0369a1",
    emissiveIntensity: 0.25,
    roughness: 0.32,
    metalness: 0.08,
    transparent: true,
    opacity: 0.86,
  };

  return (
    <group ref={groupRef} position={[0, -0.15, 0]}>
      {/* Trachea */}
      <mesh position={[0, 1.45, 0]}>
        <cylinderGeometry args={[0.16, 0.17, 1.25, 24]} />
        <meshStandardMaterial color="#cbd5e1" roughness={0.45} metalness={0.1} />
      </mesh>

      {/* Tracheal cartilage rings */}
      {tracheaRings.map((i) => (
        <mesh
          key={i}
          position={[0, 1.0 + i * 0.18, 0]}
          rotation={[Math.PI / 2, 0, 0]}
        >
          <torusGeometry args={[0.175, 0.022, 10, 24]} />
          <meshStandardMaterial color="#e2e8f0" roughness={0.35} />
        </mesh>
      ))}

      {/* Main bronchi (left & right) */}
      <mesh position={[-0.36, 0.72, 0]} rotation={[0, 0, -0.78]}>
        <cylinderGeometry args={[0.095, 0.12, 0.78, 20]} />
        <meshStandardMaterial color="#94a3b8" roughness={0.45} />
      </mesh>
      <mesh position={[0.36, 0.72, 0]} rotation={[0, 0, 0.78]}>
        <cylinderGeometry args={[0.095, 0.12, 0.78, 20]} />
        <meshStandardMaterial color="#94a3b8" roughness={0.45} />
      </mesh>

      {/* RIGHT LUNG (viewer's left: 3 lobes — superior, middle, inferior) */}
      <group position={[-0.92, 0.05, 0]} rotation={[0, 0, 0.08]}>
        {/* Superior lobe */}
        <mesh position={[0.06, 0.62, 0]} scale={[0.62, 0.72, 0.56]}>
          <sphereGeometry args={[1, 32, 24]} />
          <meshStandardMaterial ref={registerMaterial(0)} {...lungMatProps} />
        </mesh>
        {/* Middle lobe */}
        <mesh position={[-0.04, -0.05, 0.08]} scale={[0.68, 0.52, 0.58]}>
          <sphereGeometry args={[1, 32, 24]} />
          <meshStandardMaterial ref={registerMaterial(1)} {...lungMatProps} />
        </mesh>
        {/* Inferior lobe */}
        <mesh position={[-0.08, -0.62, -0.04]} scale={[0.74, 0.66, 0.62]}>
          <sphereGeometry args={[1, 32, 24]} />
          <meshStandardMaterial ref={registerMaterial(2)} {...lungMatProps} />
        </mesh>

        {/* Focal highlight pulse when TB is detected */}
        <mesh ref={lesionRef} position={[0.04, 0.58, 0.25]} visible={false}>
          <sphereGeometry args={[0.32, 24, 24]} />
          <meshStandardMaterial
            color="#fca5a5"
            emissive="#dc2626"
            emissiveIntensity={0.9}
            transparent
            opacity={0}
            roughness={0.25}
          />
        </mesh>
      </group>

      {/* LEFT LUNG (viewer's right: 2 lobes — superior & inferior with cardiac notch) */}
      <group position={[0.92, 0.05, 0]} rotation={[0, 0, -0.08]}>
        {/* Superior lobe */}
        <mesh position={[-0.06, 0.45, 0]} scale={[0.58, 0.82, 0.54]}>
          <sphereGeometry args={[1, 32, 24]} />
          <meshStandardMaterial ref={registerMaterial(3)} {...lungMatProps} />
        </mesh>
        {/* Inferior lobe */}
        <mesh position={[0.1, -0.52, -0.04]} scale={[0.68, 0.74, 0.58]}>
          <sphereGeometry args={[1, 32, 24]} />
          <meshStandardMaterial ref={registerMaterial(4)} {...lungMatProps} />
        </mesh>
      </group>
    </group>
  );
}

export default function Lungs3D({ prediction }) {
  const status = prediction || "idle";

  const badgeStyle =
    status === "TB"
      ? "bg-red-500/15 text-red-700 border-red-300"
      : status === "Normal"
      ? "bg-emerald-500/15 text-emerald-700 border-emerald-300"
      : "bg-sky-500/15 text-sky-700 border-sky-300";

  const badgeLabel =
    status === "TB"
      ? "TB Pattern Highlighted"
      : status === "Normal"
      ? "Normal Screening State"
      : "Awaiting Scan";

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Interactive 3D Lung Visualization
          </h3>
          <p className="text-xs text-slate-500">
            Drag to rotate · Scroll to zoom
          </p>
        </div>
        <span
          className={`text-xs font-medium px-2.5 py-1 rounded-full border ${badgeStyle}`}
        >
          {badgeLabel}
        </span>
      </div>

      <div className="relative flex-1 min-h-[280px] w-full rounded-xl bg-gradient-to-b from-slate-900 via-slate-900 to-slate-800 border border-slate-700/60 overflow-hidden shadow-inner">
        <Canvas camera={{ position: [0, 0.3, 4.7], fov: 42 }}>
          <ambientLight intensity={0.75} />
          <hemisphereLight args={["#e0f2fe", "#0f172a", 0.7]} />
          <directionalLight position={[4, 5, 5]} intensity={1.25} color="#ffffff" />
          <directionalLight position={[-4, -2, -3]} intensity={0.45} color="#7dd3fc" />
          <pointLight
            position={[0, 0.5, 2.5]}
            intensity={0.65}
            color={status === "TB" ? "#f87171" : status === "Normal" ? "#34d399" : "#38bdf8"}
          />
          <LungAnatomy status={status} />
          <OrbitControls
            enablePan={false}
            minDistance={2.8}
            maxDistance={7.2}
            enableDamping
            dampingFactor={0.07}
          />
        </Canvas>

        <div className="absolute bottom-2.5 left-3 right-3 flex items-center justify-between text-[11px] text-slate-300 pointer-events-none">
          <span>
            {status === "TB"
              ? "Red tint: TB screening alert"
              : status === "Normal"
              ? "Green: Normal screening"
              : "Blue: Ready for X-ray"}
          </span>
          <span className="opacity-75">Three.js / R3F</span>
        </div>
      </div>

      <p className="mt-2 text-[11px] text-slate-500">
        3D Model Credit: Original procedural anatomical lung geometry created in Three.js & React Three Fiber (illustrative only).
      </p>
    </div>
  );
}
