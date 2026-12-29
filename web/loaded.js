/* Says so when the page did not load completely, for example on a bad connection or in a very old browser.
Without this, the buttons would just do nothing. */
addEventListener("load", function () {
  if (!window.challanLens) document.getElementById("incomplete").hidden = false;
});
