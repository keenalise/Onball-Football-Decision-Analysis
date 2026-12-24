/**
 * Minimal Streamlit component protocol, written by hand.
 *
 * Streamlit's official component template is a React app with an npm
 * toolchain. This project does not have one and should not grow one for a
 * single view, so the protocol -- which is just three postMessage shapes -- is
 * implemented directly. `declare_component(path=...)` serves this directory
 * as static files; nothing is compiled.
 *
 * Protocol:
 *   out  streamlit:componentReady   once, after load
 *   in   streamlit:render           { args, disabled, theme }
 *   out  streamlit:setFrameHeight   { height }
 *   out  streamlit:setComponentValue{ value, dataType }
 */

const OUT = (type, payload = {}) =>
  window.parent.postMessage({ isStreamlitMessage: true, type, ...payload }, "*");

export const Streamlit = {
  /** Registered render callback. */
  _onRender: null,
  _lastHeight: 0,

  setComponentReady() {
    OUT("streamlit:componentReady", { apiVersion: 1 });
  },

  /** Tell the host how tall the iframe should be. Only sends on change. */
  setFrameHeight(height) {
    const next = Math.ceil(height ?? document.documentElement.scrollHeight);
    if (next === this._lastHeight) return;
    this._lastHeight = next;
    OUT("streamlit:setFrameHeight", { height: next });
  },

  /** Send a value back to Python. Triggers one rerun. */
  setComponentValue(value) {
    OUT("streamlit:setComponentValue", { value, dataType: "json" });
  },

  onRender(callback) {
    this._onRender = callback;
    window.addEventListener("message", (event) => {
      if (event.data?.type !== "streamlit:render") return;
      this._onRender?.(event.data);
    });
  },
};

/** Decode a base64 payload into a typed-array view. */
export function decodeArray(base64, Type) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return new Type(bytes.buffer);
}
