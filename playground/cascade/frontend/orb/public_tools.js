// Opt-in public lookups are separate from the voice session and its transcript.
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

async function requestLookup(payload, signal) {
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
  const controller = new LookupController(requestLookup, (answer) => {
    result.textContent = answer.show || answer.say || "";
    result.dataset.status = answer.status;
    source.textContent = answer.source || "";
  });
  button.hidden = false;
  button.addEventListener("click", () => panel.showModal());
  document.getElementById("toolsClose").addEventListener("click", () => panel.close());
  document.getElementById("lookupCancel").addEventListener("click", () => controller.clear());
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    controller.run(question.value, document.documentElement.lang.startsWith("zh") ? "zh" : "en");
  });
  return controller;
}
