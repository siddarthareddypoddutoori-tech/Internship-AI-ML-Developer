// Default backend API URL for the static frontend.
// When deployed on Render, update this to your backend service URL
// (or change it live in the UI using the "API" status pill in the header).
window.DOUBT_ROUTER_CONFIG = {
  DEFAULT_BACKEND_URL:
    window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
      ? "http://127.0.0.1:8000"
      : "https://doubt-router-backend.onrender.com",
};
