/* PFGS Studio — enlarge any plot in a pop-up.
 * Buttons carry data-expand-graph="<dcc.Graph id>" and data-expand-title.
 * The figure is copied from the page, so the pop-up shows exactly what is on
 * screen (selection, requirements, theme) at a larger size with zoom enabled.
 */
(function () {
  function body() { return document.getElementById("plot-modal-body"); }

  function close() {
    var modal = document.getElementById("plot-modal");
    if (!modal || !modal.classList.contains("open")) { return; }
    if (window.Plotly && body()) { window.Plotly.purge(body()); }
    modal.classList.remove("open");
  }

  function open(graphId, title) {
    var holder = document.getElementById(graphId);
    var gd = holder && holder.querySelector(".js-plotly-plot");
    var modal = document.getElementById("plot-modal");
    if (!gd || !modal || !window.Plotly) { return; }
    document.getElementById("plot-modal-title").textContent = title || "";
    modal.classList.add("open");
    window.requestAnimationFrame(function () {
      var el = body();
      var data = structuredClone(gd.data);
      var layout = structuredClone(gd.layout);
      layout.width = el.clientWidth;
      layout.height = el.clientHeight;
      layout.autosize = false;
      layout.dragmode = "zoom";
      window.Plotly.newPlot(el, data, layout, {
        displaylogo: false,
        scrollZoom: true,
        responsive: true,
        toImageButtonOptions: { format: "png", scale: 3 }
      });
    });
  }

  document.addEventListener("click", function (e) {
    var btn = e.target.closest("[data-expand-graph]");
    if (btn) {
      open(btn.getAttribute("data-expand-graph"), btn.getAttribute("data-expand-title"));
      return;
    }
    if (e.target.id === "plot-modal" || e.target.closest("#plot-modal-close")) { close(); }
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") { close(); } });
})();
