// Reports browser-side facts about a visit (time zone, screen, visibility, time on page) so real people can be
// told apart from link scanners in the server logs. Sends once on load and once when the page is hidden or closed.

const ENDPOINT = "/api/visits";

function send(body: Record<string, unknown>): void {
  const blob = new Blob([JSON.stringify(body)], { type: "application/json" });
  if (navigator.sendBeacon && navigator.sendBeacon(ENDPOINT, blob)) return;
  void fetch(ENDPOINT, { method: "POST", body: blob, keepalive: true }).catch(() => undefined);
}

const visitId = crypto.randomUUID();

// Reports which drug report, tab and disease the visitor has open.
export function reportView(drug: string, tab: string, disease: string | null): void {
  const blob = new Blob([JSON.stringify({ visit_id: visitId, drug, tab, disease })], { type: "application/json" });
  if (navigator.sendBeacon && navigator.sendBeacon("/api/views", blob)) return;
  void fetch("/api/views", { method: "POST", body: blob, keepalive: true }).catch(() => undefined);
}

export function startVisitReport(): void {
  const startedAt = performance.now();
  let visibleSince: number | null = document.visibilityState === "visible" ? startedAt : null;
  let visibleMs = 0;
  let everVisible = visibleSince !== null;
  let interactions = 0;
  let leaveSent = false;

  const countInteraction = () => {
    interactions += 1;
  };
  for (const type of ["pointerdown", "keydown", "scroll", "wheel", "touchstart"]) {
    window.addEventListener(type, countInteraction, { passive: true, capture: true });
  }

  send({
    visit_id: visitId,
    phase: "load",
    path: location.pathname + location.search,
    referrer: document.referrer || null,
    time_zone: Intl.DateTimeFormat().resolvedOptions().timeZone ?? null,
    languages: [...(navigator.languages ?? [])],
    screen_width: screen.width,
    screen_height: screen.height,
    viewport_width: window.innerWidth,
    viewport_height: window.innerHeight,
    device_pixel_ratio: window.devicePixelRatio,
    webdriver: navigator.webdriver,
    visibility_state: document.visibilityState,
    has_focus: document.hasFocus(),
  });

  const sendLeave = () => {
    if (leaveSent) return;
    leaveSent = true;
    const now = performance.now();
    if (visibleSince !== null) visibleMs += now - visibleSince;
    send({
      visit_id: visitId,
      phase: "leave",
      ever_visible: everVisible,
      visible_ms: Math.round(visibleMs),
      dwell_ms: Math.round(now - startedAt),
      interactions,
    });
  };

  document.addEventListener("visibilitychange", () => {
    const now = performance.now();
    if (document.visibilityState === "visible") {
      everVisible = true;
      visibleSince = now;
      return;
    }
    if (visibleSince !== null) {
      visibleMs += now - visibleSince;
      visibleSince = null;
    }
    sendLeave();
  });
  window.addEventListener("pagehide", sendLeave);
}
