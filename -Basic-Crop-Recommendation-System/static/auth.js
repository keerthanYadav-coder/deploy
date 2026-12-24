// auth.js - show/hide password (eye button) for the login and register forms.
// Works for every .pw-wrap on the page; the forms still work without JavaScript.

document.querySelectorAll(".pw-wrap").forEach(function (wrap) {
  var input = wrap.querySelector("input");
  var button = wrap.querySelector(".pw-toggle");
  if (!input || !button) return;

  button.addEventListener("click", function () {
    var show = input.type === "password";
    input.type = show ? "text" : "password";
    button.classList.toggle("is-showing", show);
    button.setAttribute("aria-label", show ? "Hide password" : "Show password");
    button.title = show ? "Hide password" : "Show password";
    input.focus();
  });
});
