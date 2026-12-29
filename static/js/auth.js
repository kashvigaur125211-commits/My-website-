(() => {
  "use strict";

  const tabRegister = document.getElementById("tab-register");
  const tabLogin = document.getElementById("tab-login");
  const registerForm = document.getElementById("register-form");
  const loginForm = document.getElementById("login-form");
  const alertBox = document.getElementById("auth-alert");

  function showAlert(msg) {
    if (!msg) {
      alertBox.classList.add("is-hidden");
      alertBox.textContent = "";
      return;
    }
    alertBox.textContent = msg;
    alertBox.classList.remove("is-hidden");
  }

  function clearFieldErrors() {
    document.querySelectorAll(".field-error").forEach((el) => {
      el.textContent = "";
    });
  }

  function setFieldError(name, msg) {
    const el = document.querySelector(`.field-error[data-for="${name}"]`);
    if (el) el.textContent = msg || "";
  }

  function switchMode(mode) {
    showAlert("");
    clearFieldErrors();
    const isReg = mode === "register";
    tabRegister.classList.toggle("is-active", isReg);
    tabRegister.setAttribute("aria-selected", String(isReg));
    tabLogin.classList.toggle("is-active", !isReg);
    tabLogin.setAttribute("aria-selected", String(!isReg));
    registerForm.classList.toggle("is-hidden", !isReg);
    loginForm.classList.toggle("is-hidden", isReg);
  }

  tabRegister.addEventListener("click", () => switchMode("register"));
  tabLogin.addEventListener("click", () => switchMode("login"));
  document.querySelectorAll("[data-switch]").forEach((btn) => {
    btn.addEventListener("click", () => switchMode(btn.dataset.switch));
  });

  // Password visibility toggles
  document.querySelectorAll(".pw-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.target);
      if (!target) return;
      target.type = target.type === "password" ? "text" : "password";
    });
  });

  // Register handler
  registerForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    showAlert("");
    clearFieldErrors();

    const payload = {
      full_name: document.getElementById("reg-name").value.trim(),
      email: document.getElementById("reg-email").value.trim(),
      institute: document.getElementById("reg-institute").value.trim(),
      password: document.getElementById("reg-password").value,
      confirm_password: document.getElementById("reg-confirm").value,
      disclaimer_accepted: document.getElementById("reg-disclaimer").checked,
    };

    let hasClientError = false;
    if (payload.full_name.length < 2) {
      setFieldError("full_name", "Enter your full name (at least 2 characters).");
      hasClientError = true;
    }
    if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(payload.email)) {
      setFieldError("email", "Enter a valid email address.");
      hasClientError = true;
    }
    if (payload.institute.length < 2) {
      setFieldError("institute", "Enter your institute or organization.");
      hasClientError = true;
    }
    if (payload.password.length < 8) {
      setFieldError("password", "Use at least 8 characters.");
      hasClientError = true;
    }
    if (payload.password !== payload.confirm_password) {
      setFieldError("confirm_password", "Passwords do not match.");
      hasClientError = true;
    }
    if (!payload.disclaimer_accepted) {
      setFieldError("disclaimer_accepted", "Please accept the research & education disclaimer.");
      hasClientError = true;
    }
    if (hasClientError) return;

    const btn = document.getElementById("btn-register");
    btn.disabled = true;
    btn.textContent = "Creating account…";
    try {
      const resp = await fetch("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        showAlert(data.error || "Unable to create account.");
        if (data.fields) {
          Object.entries(data.fields).forEach(([k, v]) => setFieldError(k, v));
        }
        return;
      }
      window.location.href = data.redirect || "/lab";
    } catch (_err) {
      showAlert("Network error. Please verify the local anotBLiss server is running.");
    } finally {
      btn.disabled = false;
      btn.textContent = "Create account";
    }
  });

  // Sign in handler
  loginForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    showAlert("");

    const payload = {
      email: document.getElementById("login-email").value.trim(),
      password: document.getElementById("login-password").value,
    };
    if (!payload.email || !payload.password) {
      showAlert("Please enter your email address and password.");
      return;
    }

    const btn = document.getElementById("btn-login");
    btn.disabled = true;
    btn.textContent = "Signing in…";
    try {
      const resp = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        showAlert(data.error || "Invalid email or password.");
        return;
      }
      window.location.href = data.redirect || "/lab";
    } catch (_err) {
      showAlert("Network error. Please verify the local anotBLiss server is running.");
    } finally {
      btn.disabled = false;
      btn.textContent = "Sign in";
    }
  });
})();
