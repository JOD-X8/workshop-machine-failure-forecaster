/* Vanilla JS helpers for Workshop Machine Failure Forecaster (ML-10) */

document.addEventListener("DOMContentLoaded", () => {
  // Live capacity slider/input preview on Inspection Scheduling page
  const capacityInput = document.getElementById("technician_hours_input");
  const capacityForm = document.getElementById("capacity_form");
  if (capacityInput && capacityForm) {
    capacityInput.addEventListener("change", () => {
      capacityForm.submit();
    });
  }
});
