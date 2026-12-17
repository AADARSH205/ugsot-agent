// Playwright / Browser DOM helper toolkit for web-based assessment portals.
// Supports Shadow DOM traversal, React controlled inputs, visibility/enabled checks,
// and structured { ok, matched, detail, error } responses.
// Loaded into the page by agent/web_runner.py when running in Web Mode.

window.PortalTurbo = {
  async wait(ms) {
    return new Promise((r) => setTimeout(r, ms));
  },

  querySelectorAllDeep(selector, root = document) {
    const results = [];
    const seen = new Set();
    const visit = (node) => {
      if (!node || !node.querySelectorAll) return;
      for (const el of node.querySelectorAll(selector)) {
        if (!seen.has(el)) {
          seen.add(el);
          results.push(el);
        }
      }
      for (const child of node.querySelectorAll("*")) {
        if (child.shadowRoot) {
          visit(child.shadowRoot);
        }
      }
    };
    visit(root);
    return results;
  },

  isVisible(el) {
    if (!el || !el.getBoundingClientRect) return false;
    const style = window.getComputedStyle ? window.getComputedStyle(el) : null;
    if (style && (style.display === "none" || style.visibility === "hidden" || style.opacity === "0")) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  },

  isDisabled(el) {
    if (!el) return true;
    return Boolean(el.disabled || el.getAttribute("aria-disabled") === "true");
  },

  detectEditorType() {
    if (window.monaco?.editor?.getModels?.().length) {
      return "monaco";
    }
    if (this.querySelectorAllDeep(".cm-editor").some((el) => el?.cmView?.view)) {
      return "codemirror6";
    }
    if (this.querySelectorAllDeep(".CodeMirror").some((el) => el?.CodeMirror)) {
      return "codemirror5";
    }
    if (this.querySelectorAllDeep("textarea").some((el) => this.isVisible(el))) {
      return "textarea";
    }
    return "none";
  },

  readCode() {
    if (window.monaco?.editor?.getModels?.().length) {
      return window.monaco.editor.getModels()[0].getValue();
    }
    const cm6 = this.querySelectorAllDeep(".cm-editor").find((el) => el?.cmView?.view)?.cmView?.view;
    if (cm6) {
      return cm6.state.doc.toString();
    }
    const cm5 = this.querySelectorAllDeep(".CodeMirror").find((el) => el?.CodeMirror)?.CodeMirror;
    if (cm5) {
      return cm5.getValue();
    }
    const ta = this.querySelectorAllDeep("textarea").find((el) => this.isVisible(el)) || document.querySelector("textarea");
    if (ta) {
      return ta.value || "";
    }
    return "";
  },

  injectCode(code) {
    if (window.monaco?.editor?.getModels?.().length) {
      window.monaco.editor.getModels()[0].setValue(code);
      return { ok: true, matched: "monaco", detail: "Updated Monaco model", error: "" };
    }
    const cm6 = this.querySelectorAllDeep(".cm-editor").find((el) => el?.cmView?.view)?.cmView?.view;
    if (cm6) {
      cm6.dispatch({ changes: { from: 0, to: cm6.state.doc.length, insert: code } });
      return { ok: true, matched: "codemirror6", detail: "Updated CodeMirror 6 doc", error: "" };
    }
    const cm5 = this.querySelectorAllDeep(".CodeMirror").find((el) => el?.CodeMirror)?.CodeMirror;
    if (cm5) {
      cm5.setValue(code);
      return { ok: true, matched: "codemirror5", detail: "Updated CodeMirror 5 doc", error: "" };
    }
    const ta = this.querySelectorAllDeep("textarea").find((el) => this.isVisible(el)) || document.querySelector("textarea");
    if (ta) {
      const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set;
      setter.call(ta, code);
      ta.dispatchEvent(new Event("input", { bubbles: true }));
      ta.dispatchEvent(new Event("change", { bubbles: true }));
      ta.dispatchEvent(new Event("blur", { bubbles: true }));
      return { ok: true, matched: "textarea", detail: "Updated controlled textarea", error: "" };
    }
    return { ok: false, matched: "none", detail: "", error: "No supported editor found in DOM or shadow roots" };
  },

  extractPageState() {
    const title = document.title || "";
    const url = window.location.href || "";
    const bodyText = (document.body?.innerText || "").trim().slice(0, 6000);
    const radios = this.querySelectorAllDeep("input[type='radio'], [role='radio']")
      .filter((el) => this.isVisible(el) || this.isVisible(el.closest("label")))
      .map((el, idx) => {
        const label =
          el.closest("label")?.innerText?.trim() ||
          document.querySelector(`label[for="${el.id}"]`)?.innerText?.trim() ||
          el.parentElement?.innerText?.trim() ||
          el.getAttribute("aria-label") ||
          "";
        const checked = Boolean(el.checked || el.getAttribute("aria-checked") === "true");
        return { index: idx, label, checked };
      });
    const buttons = this.querySelectorAllDeep("button, [role='button']")
      .filter((btn) => this.isVisible(btn) && !this.isDisabled(btn))
      .map((btn) => (btn.innerText || btn.getAttribute("aria-label") || "").trim())
      .filter(Boolean);
    const hasPasswordInput = this.querySelectorAllDeep("input[type='password']").some((el) =>
      this.isVisible(el)
    );

    return {
      title,
      url,
      bodyText,
      editorType: this.detectEditorType(),
      currentCode: this.readCode().slice(0, 4000),
      radios,
      buttons: [...new Set(buttons)],
      hasPasswordInput,
    };
  },

  selectOptionByText(text) {
    const needle = String(text || "").trim().toLowerCase();
    if (!needle) {
      return { ok: false, matched: "", detail: "", error: "Empty option text" };
    }
    const candidates = this.querySelectorAllDeep("label, [role='radio'], input[type='radio'], button, div")
      .filter((el) => this.isVisible(el));
    const match = candidates.find((el) => {
      const labelText = (el.innerText || el.getAttribute("aria-label") || "").trim().toLowerCase();
      return labelText && labelText.includes(needle);
    });
    if (!match) {
      return { ok: false, matched: "", detail: "", error: `No visible option matching '${text}'` };
    }
    const radio = match.querySelector("input[type='radio']") || match;
    if (this.isDisabled(radio)) {
      return { ok: false, matched: text, detail: "", error: `Option '${text}' is disabled` };
    }
    radio.click();
    radio.dispatchEvent(new Event("input", { bubbles: true }));
    radio.dispatchEvent(new Event("change", { bubbles: true }));
    return {
      ok: true,
      matched: (match.innerText || match.getAttribute("aria-label") || text).trim().slice(0, 80),
      detail: "Clicked matching radio option",
      error: "",
    };
  },

  selectOptionByIndex(index) {
    const radios = this.querySelectorAllDeep("input[type='radio'], [role='radio']");
    const target = radios[index];
    if (!target) {
      return { ok: false, matched: String(index), detail: "", error: `Radio index ${index} out of range` };
    }
    if (this.isDisabled(target)) {
      return { ok: false, matched: String(index), detail: "", error: `Radio index ${index} is disabled` };
    }
    target.click();
    target.dispatchEvent(new Event("input", { bubbles: true }));
    target.dispatchEvent(new Event("change", { bubbles: true }));
    return { ok: true, matched: String(index), detail: "Selected radio by index", error: "" };
  },

  clickButtonByText(text) {
    const needle = String(text || "").trim().toLowerCase();
    if (!needle) {
      return { ok: false, matched: "", detail: "", error: "Empty button text" };
    }
    const btn = this.querySelectorAllDeep("button, [role='button']").find((b) => {
      if (!this.isVisible(b) || this.isDisabled(b)) return false;
      const label = (b.innerText || b.getAttribute("aria-label") || "").trim().toLowerCase();
      return label.includes(needle);
    });
    if (!btn) {
      return { ok: false, matched: "", detail: "", error: `No visible enabled button matching '${text}'` };
    }
    btn.click();
    return {
      ok: true,
      matched: (btn.innerText || btn.getAttribute("aria-label") || text).trim().slice(0, 80),
      detail: "Clicked button",
      error: "",
    };
  },
};
