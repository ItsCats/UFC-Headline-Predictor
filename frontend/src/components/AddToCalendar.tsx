/** "Add to calendar" links: one event (Google Calendar template or an .ics download), or a subscription to the
 *  whole UFC schedule (calendar apps re-read the feed, so new events and start times appear on their own). */
import { IconCalendar } from "./Icons";

export interface EventCalendar { ics: string; google: string | null; timed: boolean }
export interface FeedCalendar { ics: string; webcal: string; google: string; outlook: string }

export function AddEventToCalendar({ cal }: { cal?: EventCalendar | null }) {
  if (!cal) return null;
  return (
    <div className="cal-links" role="group" aria-label="Add this event to your calendar">
      <IconCalendar size={16} />
      <span className="cal-label">Add to calendar:</span>
      {cal.google && <a href={cal.google} target="_blank" rel="noopener noreferrer">Google</a>}
      <a href={cal.ics} download>Apple / Outlook (.ics)</a>
      {!cal.timed && <span className="tiny muted">· all-day until start times are announced</span>}
    </div>
  );
}

export function SubscribeCalendar({ cal }: { cal?: FeedCalendar | null }) {
  if (!cal) return null;
  return (
    <div className="cal-subscribe card">
      <div>
        <strong>Add the UFC schedule to your calendar</strong>
        <p className="small secondary" style={{ margin: "4px 0 0" }}>
          Subscribe once and every upcoming event - with start times and the model's main-event pick - shows up in
          your calendar and updates on its own.
        </p>
      </div>
      <div className="cal-links" role="group" aria-label="Subscribe to the UFC schedule">
        <a className="btn btn-sm" href={cal.google} target="_blank" rel="noopener noreferrer">Google Calendar</a>
        <a className="btn btn-sm" href={cal.webcal}>Apple Calendar</a>
        <a className="btn btn-sm" href={cal.outlook} target="_blank" rel="noopener noreferrer">Outlook</a>
        <a className="btn btn-sm btn-ghost" href={cal.ics} download>.ics file</a>
      </div>
    </div>
  );
}
