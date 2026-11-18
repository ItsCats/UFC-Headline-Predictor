/** Renders its children only once they come near the viewport (charts below the fold cost a lot of main-thread
 *  time on phones). Until then a placeholder of the same height keeps the layout still. */
import { useEffect, useRef, useState, type ReactNode } from "react";

export function LazyMount({ height, children }: { height: number; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const [show, setShow] = useState(() => typeof IntersectionObserver === "undefined");
  useEffect(() => {
    if (show || !ref.current) return;
    const io = new IntersectionObserver((es) => {
      if (es.some((e) => e.isIntersecting)) { setShow(true); io.disconnect(); }
    }, { rootMargin: "300px 0px" });
    io.observe(ref.current);
    return () => io.disconnect();
  }, [show]);
  return show ? <>{children}</> : <div ref={ref} style={{ minHeight: height }} aria-hidden="true" />;
}
