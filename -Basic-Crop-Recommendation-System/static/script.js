// script.js - small helpers for the form (the page still works without it)

const regionSelect = document.getElementById("region");
const form = document.getElementById("crop-form");

if (regionSelect && form) {
  const fieldNames = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"];

  // 1) Show the region's baseline value inside each empty box (grey text)
  function showBaselines() {
    const baseline = BASELINES[regionSelect.value];
    fieldNames.forEach(function (name) {
      const input = document.getElementById(name);
      input.placeholder = "Baseline: " + baseline[name];
    });
  }
  regionSelect.addEventListener("change", showBaselines);
  showBaselines();

  // 2) "Clear all" button: empties every number box
  document.getElementById("clear-btn").addEventListener("click", function () {
    fieldNames.forEach(function (name) {
      document.getElementById(name).value = "";
    });
  });

  // 3) Stop double clicks and show a message while the server works
  form.addEventListener("submit", function () {
    const button = document.getElementById("submit-btn");
    button.disabled = true;
    button.textContent = "Analysing...";
  });
}
