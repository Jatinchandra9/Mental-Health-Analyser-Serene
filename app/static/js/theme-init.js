/* Apply saved theme before first paint (external script for strict CSP script-src 'self') */
(function () {
  try {
    var attrTheme = document.documentElement.getAttribute("data-user-theme");
    var saved = localStorage.getItem("serene_theme");
    var chosen = attrTheme || saved || "light";
    if (chosen === "light" || chosen === "dark") {
      document.documentElement.setAttribute("data-theme", chosen);
    }
  } catch (e) {}
})();
