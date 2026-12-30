// Opt-in public lookups use only the final question attached to their call.
const PUBLIC_LOOKUP_TOOL = {
  type: "function",
  name: "public_lookup",
  sglang: { include_user_text: true },
  description: "Check weather, local time, arithmetic, percentages, conversions, H100/H200 or encyclopedia topics. Use empty arguments. Call again for each follow-up question.",
  parameters: { type: "object", properties: {}, additionalProperties: false },
};

export function voiceToolOptions(options, capabilities) {
  if (!capabilities?.supports_client_tool_user_text) return {};
  const instructions = "For public facts, call public_lookup with {} before speaking. For a follow-up, call it again. Say the short summary returned by the tool exactly, including errors. Do not claim file or computer access.";
  return {
    tools: [capabilities.supports_client_tool_speech
      ? { ...PUBLIC_LOOKUP_TOOL, sglang: { ...PUBLIC_LOOKUP_TOOL.sglang, speak_summary: true } }
      : PUBLIC_LOOKUP_TOOL],
    instructions: [options.instructions, instructions].filter(Boolean).join("\n"),
  };
}

function emptyArguments(raw) {
  if (typeof raw !== "string" || raw.length > 256) return false;
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      && Object.keys(parsed).every((key) =>
        (key === "type" && parsed.type === "object")
        || (key === "additionalProperties" && parsed.additionalProperties === false)
        || (key === "properties" && JSON.stringify(parsed.properties) === "{}"));
  } catch {
    return false;
  }
}

export class LookupSession {
  constructor(session, request, show = () => {}) {
    this.session = session;
    this.request = request;
    this.show = show;
    this.response = null;
    this.context = null;
    this.seen = new Set();
    this.pending = new Map();
    this.followUp = null;
  }

  close() {
    for (const controller of this.pending.values()) controller.abort();
    this.pending.clear();
    this.followUp = null;
    this.session = null;
    this.context = null;
    this.response = null;
  }

  get hasPending() {
    return this.pending.size > 0 || this.followUp !== null;
  }

  get awaitingSpeech() {
    return this.followUp === "waiting";
  }

  stopPending() {
    if (!this.hasPending) return;
    this.interruptPending();
    this.show({ status: "interrupted", say: "Lookup interrupted." });
  }

  send(callId, output) {
    if (this.session?.state !== "ready") return;
    if (output.status !== "interrupted") this.followUp = "waiting";
    this.session.send("conversation.item.create", {
      item: { type: "function_call_output", call_id: callId, output: JSON.stringify(output) },
    });
  }

  interruptPending() {
    for (const [id, controller] of this.pending) {
      controller.abort();
      this.send(id, { status: "interrupted", summary: "Lookup interrupted." });
    }
    this.pending.clear();
  }

  handle(event) {
    if (!this.session) return;
    if (event.type === "input_audio_buffer.speech_started") {
      // A stopped lookup can still open its reply while the next question is being spoken.
      if (!this.awaitingSpeech) this.followUp = null;
      this.interruptPending();
      this.response = null;
      return;
    }
    if (event.type === "conversation.item.input_audio_transcription.completed" && event.transcript?.trim()) {
      this.followUp = null;
      return;
    }
    if (event.type === "response.created") {
      this.interruptPending();
      this.followUp = this.awaitingSpeech ? "speaking" : null;
      this.response = event.response?.id || null;
      return;
    }
    if (event.type === "response.done" && event.response?.id === this.response) {
      if (this.followUp === "speaking") this.followUp = null;
      this.response = null;
      return;
    }
    if (event.type !== "response.function_call_arguments.done"
      || event.name !== "public_lookup" || event.response_id !== this.response
      || !event.call_id || this.seen.has(event.call_id)) return;
    this.seen.add(event.call_id);
    const text = event.sglang?.user_text;
    if (!emptyArguments(event.arguments) || typeof text !== "string"
      || !text.trim() || text.length > 200) {
      this.send(event.call_id, { status: "unavailable", summary: "Lookup unavailable." });
      return;
    }
    const controller = new AbortController();
    this.pending.set(event.call_id, controller);
    this.show({ status: "checking", say: "Checking…" });
    const context = this.context;
    // Let the lookup service follow the spoken question, independent of the page language.
    this.request({ text: text.trim(), context }, controller.signal)
      .then((answer) => {
        if (!this.session || this.pending.get(event.call_id) !== controller) return;
        this.pending.delete(event.call_id);
        this.context = answer.context ?? null;
        this.show(answer);
        const summary = answer.spoken || answer.say;
        this.send(event.call_id, {
          status: answer.status,
          summary: typeof summary === "string" && summary.length <= 512
            ? summary : "Lookup unavailable.",
        });
      })
      .catch(() => {
        if (!this.session || this.pending.get(event.call_id) !== controller) return;
        this.pending.delete(event.call_id);
        this.show({ status: "unavailable", say: "Lookup unavailable." });
        this.send(event.call_id, { status: "unavailable", summary: "Lookup unavailable." });
      });
  }
}

export class LookupController {
  constructor(request, show) {
    this.request = request;
    this.show = show;
    this.generation = 0;
    this.context = null;
    this.pending = null;
  }

  clear() {
    ++this.generation;
    this.pending?.abort();
    this.pending = null;
    this.context = null;
    this.show({ status: "idle", say: "" });
  }

  async run(text, language) {
    const question = text.trim();
    if (!question || question.length > 200) return;
    this.pending?.abort();
    const generation = ++this.generation;
    const controller = new AbortController();
    this.pending = controller;
    const context = this.context;
    this.context = null;
    this.show({ status: "checking", say: "Checking…" });
    try {
      const answer = await this.request(
        { text: question, language, context }, controller.signal
      );
      if (generation !== this.generation || controller.signal.aborted) return;
      this.context = answer.context ?? null;
      this.show(answer);
      return answer;
    } catch {
      if (generation !== this.generation || controller.signal.aborted) return;
      this.show({ status: "unavailable", say: "I couldn't check that. Please try again." });
    } finally {
      if (generation === this.generation) this.pending = null;
    }
  }
}

export async function requestLookup(payload, signal) {
  const response = await fetch("/lookup", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!response.ok) throw new Error("Lookup failed");
  return response.json();
}

export function mountPublicTools() {
  const button = document.getElementById("toolsBtn");
  const panel = document.getElementById("toolsDialog");
  const form = document.getElementById("lookupForm");
  const question = document.getElementById("lookupQuestion");
  const result = document.getElementById("lookupResult");
  const source = document.getElementById("lookupSource");
  const show = (answer) => {
    result.textContent = answer.show || answer.say || "";
    result.dataset.status = answer.status;
    source.textContent = answer.source || "";
  };
  const controller = new LookupController(requestLookup, show);
  button.hidden = false;
  button.addEventListener("click", () => panel.showModal());
  document.getElementById("toolsClose").addEventListener("click", () => panel.close());
  document.getElementById("lookupCancel").addEventListener("click", () => controller.clear());
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    controller.run(question.value, document.documentElement.lang.startsWith("zh") ? "zh" : "en");
  });
  controller.beginVoice = (session) => new LookupSession(session, requestLookup, show);
  return controller;
}
