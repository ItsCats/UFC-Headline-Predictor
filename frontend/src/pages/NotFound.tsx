import { Link } from "react-router-dom";
import { EmptyState } from "../components/States";

export function NotFound() {
  return (
    <div className="card">
      <EmptyState title="Page not found">
        This page does not exist. Go back to the <Link to="/">dashboard</Link>.
      </EmptyState>
    </div>
  );
}
