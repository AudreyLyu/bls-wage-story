// Tooltip formatter for the Act 1 month-window slider: index 0 = Jan 2015.
window.dccFunctions = window.dccFunctions || {};
window.dccFunctions.monthLabel = function (i) {
  return new Date(2015, i, 1).toLocaleString("en-US", { month: "short", year: "numeric" });
};
