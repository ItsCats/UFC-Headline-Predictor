/** Inline SVG icons (no icon font / CDN). 18px stroke icons sized via `size`. */
import type { SVGProps } from "react";

type P = SVGProps<SVGSVGElement> & { size?: number };

function Svg({ size = 18, children, ...rest }: P & { children: React.ReactNode }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.9}
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false" {...rest}>
      {children}
    </svg>
  );
}

export const IconDashboard = (p: P) => (<Svg {...p}><rect x="3" y="3" width="7" height="9" rx="1.5" /><rect x="14" y="3" width="7" height="5" rx="1.5" /><rect x="14" y="12" width="7" height="9" rx="1.5" /><rect x="3" y="16" width="7" height="5" rx="1.5" /></Svg>);
export const IconTarget = (p: P) => (<Svg {...p}><circle cx="12" cy="12" r="9" /><circle cx="12" cy="12" r="5" /><circle cx="12" cy="12" r="1.2" fill="currentColor" /></Svg>);
export const IconUsers = (p: P) => (<Svg {...p}><circle cx="9" cy="8" r="3.5" /><path d="M2.5 20c.6-3.6 3.2-5.5 6.5-5.5s5.9 1.9 6.5 5.5" /><path d="M16 4.6a3.5 3.5 0 0 1 0 6.8M18.5 14.8c1.7.7 2.8 2.4 3 5.2" /></Svg>);
export const IconChart = (p: P) => (<Svg {...p}><path d="M4 20V10M10 20V4M16 20v-7M22 20H2" /></Svg>);
export const IconGauge = (p: P) => (<Svg {...p}><path d="M3.5 17a9 9 0 1 1 17 0" /><path d="M12 13l4-5" /><circle cx="12" cy="13" r="1.4" fill="currentColor" /></Svg>);
export const IconDatabase = (p: P) => (<Svg {...p}><ellipse cx="12" cy="5.5" rx="8" ry="3" /><path d="M4 5.5v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6" /><path d="M4 11.5v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6" /></Svg>);
export const IconSun = (p: P) => (<Svg {...p}><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></Svg>);
export const IconMoon = (p: P) => (<Svg {...p}><path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z" /></Svg>);
export const IconMenu = (p: P) => (<Svg {...p}><path d="M4 6h16M4 12h16M4 18h16" /></Svg>);
export const IconAlert = (p: P) => (<Svg {...p}><path d="M12 3.5 2.5 20h19L12 3.5z" /><path d="M12 10v4.5M12 17.5v.1" /></Svg>);
export const IconError = (p: P) => (<Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M15 9l-6 6M9 9l6 6" /></Svg>);
export const IconInfo = (p: P) => (<Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M12 11v5.5M12 7.5v.1" /></Svg>);
export const IconCheck = (p: P) => (<Svg {...p}><path d="M4.5 12.5l5 5 10-11" /></Svg>);
export const IconRefresh = (p: P) => (<Svg {...p}><path d="M20 11a8 8 0 0 0-14.3-4.6L4 8.5M4 4v4.5h4.5M4 13a8 8 0 0 0 14.3 4.6l1.7-2.1M20 20v-4.5h-4.5" /></Svg>);
export const IconSearch = (p: P) => (<Svg {...p}><circle cx="11" cy="11" r="7" /><path d="M20 20l-3.5-3.5" /></Svg>);
export const IconChevron = (p: P & { open?: boolean }) => {
  const { open, ...rest } = p;
  return (<Svg {...rest} style={{ transform: open ? "rotate(90deg)" : undefined, transition: "transform .15s" }}><path d="M9 6l6 6-6 6" /></Svg>);
};
export const IconBelt = (p: P) => (<Svg {...p}><rect x="2" y="9" width="20" height="6" rx="1.5" /><rect x="8.5" y="7" width="7" height="10" rx="2" /></Svg>);
export const IconPlay = (p: P) => (<Svg {...p}><path d="M7 4.5v15l12-7.5-12-7.5z" /></Svg>);
export const IconEmpty = (p: P) => (<Svg {...p}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M3 14h5l1.5 2.5h5L16 14h5" /></Svg>);
export const IconGlobe = (p: P) => (<Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M3 12h18M12 3c2.6 2.8 3.8 5.8 3.8 9s-1.2 6.2-3.8 9c-2.6-2.8-3.8-5.8-3.8-9S9.4 5.8 12 3z" /></Svg>);
export const IconSwords = (p: P) => (<Svg {...p}><path d="M4 4l9 9M20 4l-9 9M4 4v4M4 4h4M20 4v4M20 4h-4M8.5 15.5l-3 3M15.5 15.5l3 3M6 20l-2-2M18 20l2-2" /></Svg>);
export const IconCrown = (p: P) => (<Svg {...p}><path d="M3 8l4.5 4L12 5l4.5 7L21 8l-1.8 10H4.8L3 8z" /><path d="M5 21h14" /></Svg>);
export const IconCalendar = (p: P) => (<Svg {...p}><rect x="3" y="5" width="18" height="16" rx="2" /><path d="M3 10h18M8 3v4M16 3v4" /></Svg>);
export const IconRank = (p: P) => (<Svg {...p}><path d="M4 20V14M10 20V9M16 20V4M2 20h20" /><path d="M14 4h4" /></Svg>);
export const IconNext = (p: P) => (<Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M10 8l4 4-4 4" /></Svg>);
