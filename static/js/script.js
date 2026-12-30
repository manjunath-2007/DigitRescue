"use strict";

(function () {
  // 1. Mobile navigation toggle
  const navToggle = document.getElementById("nav-toggle");
  const primaryNav = document.getElementById("primary-nav");
  if (navToggle && primaryNav) {
    navToggle.addEventListener("click", () => {
      const open = primaryNav.classList.toggle("is-open");
      navToggle.setAttribute("aria-expanded", String(open));
    });
  }

  const slides = Array.from(document.querySelectorAll(".sample"));
  let current = 0;
  document.querySelectorAll("[data-move]").forEach((button) => {
    button.addEventListener("click", () => {
      slides[current].hidden = true;
      current = (current + Number(button.dataset.move) + slides.length) % slides.length;
      slides[current].hidden = false;
      const number = (n) => String(n).padStart(2, "0");
      document.getElementById("position").textContent = number(current + 1) + " / " + number(slides.length);
    });
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && primaryNav.classList.contains("is-open")) {
      navToggle.click();
      navToggle.focus();
    }
  });

  const theme = document.getElementById("theme");
  const root = document.documentElement;
  const isDark = () => root.dataset.theme === "dark";
  const chartText = () => isDark() ? "#c6cce0" : "#525C73";
  theme.setAttribute("aria-pressed", String(isDark()));
  theme.addEventListener("click", () => {
    root.dataset.theme = isDark() ? "light" : "dark";
    theme.setAttribute("aria-pressed", String(isDark()));
    try { localStorage.setItem("digitrescue-theme", root.dataset.theme); } catch {}
    if (window.Chart) {
      Chart.defaults.color = chartText();
      Object.values(Chart.instances).forEach(chart => {
        chart.options.plugins.legend.labels.color = chartText();
        Object.values(chart.options.scales).forEach(scale => {
          scale.ticks.color = scale.title.color = chartText();
        });
        chart.update("none");
      });
    }
  });

  // 3. Performance page charts (local Chart.js, accent + neutral greys only)
  const perfJsonEl = document.getElementById("perf-json");
  if (perfJsonEl && typeof Chart !== "undefined") {
    const perf = JSON.parse(perfJsonEl.textContent || "{}");
    Chart.defaults.font.family = '"Inter", sans-serif';
    Chart.defaults.color = chartText();

    const accCanvas = document.getElementById("accuracy-chart");
    if (accCanvas && Array.isArray(perf.accuracy_rows) && perf.accuracy_rows.length > 0) {
      new Chart(accCanvas, {
        type: "bar",
        data: {
          labels: perf.accuracy_rows.map((r) => r.label),
          datasets: [
            {
              label: "Noisy (%)",
              data: perf.accuracy_rows.map((r) => (typeof r.noisy === "number" ? r.noisy : null)),
              backgroundColor: "#D1D5DB",
              borderRadius: 4,
            },
            {
              label: "Preprocessed (%)",
              data: perf.accuracy_rows.map((r) => (typeof r.preprocessed === "number" ? r.preprocessed : null)),
              backgroundColor: "#525C73",
              borderRadius: 4,
            },
            {
              label: "AI Restored (%)",
              data: perf.accuracy_rows.map((r) => (typeof r.restored === "number" ? r.restored : null)),
              backgroundColor: "#304BEB",
              borderRadius: 4,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 150 },
          scales: {
            y: {
              min: 75,
              max: 100,
              grid: { color: "rgba(142,154,187,.27)" },
              title: { display: true, text: "Accuracy (%)" },
            },
            x: { grid: { display: false } },
          },
          plugins: {
            legend: { position: "top" },
          },
        },
      });
    }

    const psnrCanvas = document.getElementById("psnr-chart");
    if (psnrCanvas && Array.isArray(perf.psnr_rows) && perf.psnr_rows.length > 0) {
      new Chart(psnrCanvas, {
        type: "bar",
        data: {
          labels: perf.psnr_rows.map((r) => r.label),
          datasets: [
            {
              label: "Noisy PSNR (dB)",
              data: perf.psnr_rows.map((r) => (typeof r.noisy_psnr === "number" ? r.noisy_psnr : null)),
              backgroundColor: "#9CA3AF",
              borderRadius: 4,
            },
            {
              label: "Restored PSNR (dB)",
              data: perf.psnr_rows.map((r) => (typeof r.restored_psnr === "number" ? r.restored_psnr : null)),
              backgroundColor: "#304BEB",
              borderRadius: 4,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 150 },
          scales: {
            y: {
              beginAtZero: true,
              grid: { color: "rgba(142,154,187,.27)" },
              title: { display: true, text: "PSNR (dB)" },
            },
            x: { grid: { display: false } },
          },
          plugins: {
            legend: { position: "top" },
          },
        },
      });
    }

    const lossCanvas = document.getElementById("loss-chart");
    if (lossCanvas && Array.isArray(perf.ae_history) && perf.ae_history.length > 0) {
      new Chart(lossCanvas, {
        type: "line",
        data: {
          labels: perf.ae_history.map((r) => "Ep " + r.epoch),
          datasets: [
            {
              label: "Train Loss",
              data: perf.ae_history.map((r) => (typeof r.loss === "number" ? r.loss : null)),
              borderColor: "#525C73",
              backgroundColor: "#525C73",
              borderWidth: 2,
              pointRadius: 2,
              tension: 0.15,
            },
            {
              label: "Validation Loss",
              data: perf.ae_history.map((r) => (typeof r.val_loss === "number" ? r.val_loss : null)),
              borderColor: "#304BEB",
              backgroundColor: "#304BEB",
              borderWidth: 2,
              pointRadius: 2,
              tension: 0.15,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          animation: { duration: 150 },
          scales: {
            y: {
              grid: { color: "rgba(142,154,187,.27)" },
              title: { display: true, text: "Binary Cross-Entropy Loss" },
            },
            x: { grid: { display: false } },
          },
          plugins: {
            legend: { position: "top" },
          },
        },
      });
    }
  }
})();
