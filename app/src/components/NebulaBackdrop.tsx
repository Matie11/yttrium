/**
 * Diffused deep-space obsidian backdrop featuring heavily blurred volumetric
 * violet and smoked-plum sweeping light plumes inspired by cosmic refraction.
 * Intentionally devoid of sharp edges or hard vector strokes.
 */
export function NebulaBackdrop() {
  return (
    <div className="nebula-root" aria-hidden="true">
      <div className="nebula-orb nebula-orb-a" />
      <div className="nebula-orb nebula-orb-b" />
      <div className="nebula-orb nebula-orb-c" />

      <svg
        className="nebula-svg"
        viewBox="0 0 1440 900"
        fill="none"
        preserveAspectRatio="xMidYMid slice"
      >
        <defs>
          <filter id="plume-blur-deep" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="42" />
          </filter>
          <filter id="plume-blur-soft" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="36" />
          </filter>
          <linearGradient id="arc-violet" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#1b0936" stopOpacity="0" />
            <stop offset="32%" stopColor="#5b21b6" stopOpacity="0.46" />
            <stop offset="68%" stopColor="#7c3aed" stopOpacity="0.34" />
            <stop offset="100%" stopColor="#190830" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="arc-silver-plum" x1="100%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#c4b5e6" stopOpacity="0" />
            <stop offset="45%" stopColor="#a78bfa" stopOpacity="0.22" />
            <stop offset="78%" stopColor="#4c1d95" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#090414" stopOpacity="0" />
          </linearGradient>
          <linearGradient id="arc-obsidian-veil" x1="0%" y1="100%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#2e1065" stopOpacity="0" />
            <stop offset="50%" stopColor="#635089" stopOpacity="0.16" />
            <stop offset="100%" stopColor="#130824" stopOpacity="0" />
          </linearGradient>
        </defs>

        {/* Primary sweeping deep-violet plume echoing curved orbital flow */}
        <path
          d="M 880 -120 C 1290 120, 1270 500, 760 720 C 520 820, 320 890, 120 1020"
          stroke="url(#arc-violet)"
          strokeWidth="128"
          strokeLinecap="round"
          filter="url(#plume-blur-deep)"
        />

        {/* Secondary translucent silver-lavender refraction sweep */}
        <path
          d="M 1020 -80 C 1340 210, 1180 540, 710 760 C 540 840, 410 920, 290 1040"
          stroke="url(#arc-silver-plum)"
          strokeWidth="58"
          strokeLinecap="round"
          filter="url(#plume-blur-soft)"
        />

        {/* Subtle lower-right smoked-plum depth ribbon */}
        <path
          d="M 1520 520 C 1260 560, 1080 680, 940 960"
          stroke="url(#arc-obsidian-veil)"
          strokeWidth="92"
          strokeLinecap="round"
          filter="url(#plume-blur-deep)"
        />

        {/* Quiet upper-left atmospheric counter-balance */}
        <path
          d="M -120 340 C 160 220, 420 260, 620 420"
          stroke="url(#arc-obsidian-veil)"
          strokeWidth="110"
          strokeLinecap="round"
          filter="url(#plume-blur-deep)"
        />
      </svg>

      <div className="cosmic-grain" />
      <div className="cosmic-vignette" />
    </div>
  );
}
