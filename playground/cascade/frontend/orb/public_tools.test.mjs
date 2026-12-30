import assert from "node:assert/strict";
import test from "node:test";
import { LookupController, LookupSession, voiceToolOptions } from "./public_tools.js";

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

test("a stale public result cannot replace a later answer or its context", async () => {
  const first = deferred();
  const second = deferred();
  const requests = [];
  const shown = [];
  const lookup = new LookupController((payload, signal) => {
    requests.push({ payload, signal });
    return requests.length === 1 ? first.promise : second.promise;
  }, (answer) => shown.push(answer));
  const old = lookup.run("Weather in Tokyo");
  const current = lookup.run("Weather in Seattle");
  assert.equal(requests[0].signal.aborted, true);
  second.resolve({ status: "ok", say: "Seattle", context: { kind: "weather", city: "Seattle" } });
  await current;
  first.resolve({ status: "ok", say: "Tokyo", context: { kind: "weather", city: "Tokyo" } });
  await old;
  assert.equal(shown.at(-1).say, "Seattle");
  assert.equal(lookup.context.city, "Seattle");
  lookup.clear();
  await lookup.run("And tomorrow?");
  assert.equal(requests[2].payload.context, null);
});

test("separate lookup controllers cannot share results or follow-up context", async () => {
  const left = new LookupController(async () => ({ status: "ok", say: "Tokyo", context: { city: "Tokyo" } }), () => {});
  const rightRequests = [];
  const right = new LookupController(async (payload) => {
    rightRequests.push(payload);
    return { status: "ok", say: "Seattle" };
  }, () => {});
  await left.run("Weather in Tokyo");
  await right.run("And tomorrow?");
  assert.equal(rightRequests[0].context, null);
  assert.equal(right.context, null);
  assert.equal(left.context.city, "Tokyo");
});

test("voice lookups use only the attached final question and stay in their call", async () => {
  const sent = [], requests = [];
  const owner = { state: "ready", send: (type, payload) => sent.push({ type, item: payload.item }) };
  const lookup = new LookupSession(owner, async (payload) => {
    requests.push(payload);
    return { status: "ok", say: "42", context: { kind: "calculation" } };
  });
  lookup.handle({ type: "response.created", response: { id: "first" } });
  const call = { type: "response.function_call_arguments.done", response_id: "first",
    call_id: "a", name: "public_lookup", arguments: "{}", sglang: { user_text: "6 times 7" } };
  lookup.handle(call);
  lookup.handle(call);
  await Promise.resolve();
  assert.deepEqual(requests.map(({ text }) => text), ["6 times 7"]);
  assert.equal(sent.length, 1);
  assert.equal(JSON.parse(sent[0].item.output).summary, "42");
  lookup.handle({ type: "response.created", response: { id: "second" } });
  lookup.handle({ ...call, call_id: "b", response_id: "second", sglang: undefined });
  lookup.handle({ ...call, call_id: "c", response_id: "second", arguments: '{"query":"other"}' });
  assert.equal(requests.length, 1);
  assert.equal(sent.length, 3);
  lookup.close();
  const otherRequests = [];
  const other = new LookupSession(owner, async (payload) => {
    otherRequests.push(payload);
    return { status: "ok", say: "new" };
  });
  other.handle({ type: "response.created", response: { id: "third" } });
  other.handle({ ...call, call_id: "d", response_id: "third", sglang: { user_text: "And tomorrow?" } });
  await Promise.resolve();
  assert.equal(otherRequests[0].context, null);
  assert.deepEqual(voiceToolOptions({}, { supports_client_tool_user_text: true }).tools[0].sglang,
    { include_user_text: true });
  const speech = voiceToolOptions({}, {
    supports_client_tool_user_text: true,
    supports_client_tool_speech: true,
  });
  assert.equal(speech.tools[0].sglang.speak_summary, true);
});

test("closing a voice session drops its pending lookup result", async () => {
  const delayed = deferred(), sent = [];
  const lookup = new LookupSession({ state: "ready", send: (_, payload) => sent.push(payload) },
    () => delayed.promise);
  lookup.handle({ type: "response.created", response: { id: "one" } });
  lookup.handle({ type: "response.function_call_arguments.done", response_id: "one",
    call_id: "a", name: "public_lookup", arguments: "{}", sglang: { user_text: "Weather?" } });
  lookup.close();
  delayed.resolve({ status: "ok", say: "old" });
  await Promise.resolve();
  assert.deepEqual(sent, []);
});

test("a newer response interrupts a pending lookup before it can speak", async () => {
  const delayed = deferred(), sent = [];
  const lookup = new LookupSession({ state: "ready", send: (_, payload) => sent.push(payload.item) },
    () => delayed.promise);
  lookup.handle({ type: "response.created", response: { id: "old" } });
  lookup.handle({ type: "response.function_call_arguments.done", response_id: "old",
    call_id: "old-call", name: "public_lookup", arguments: "{}", sglang: { user_text: "Weather?" } });
  lookup.handle({ type: "response.created", response: { id: "new" } });
  delayed.resolve({ status: "ok", say: "stale" });
  await Promise.resolve();
  assert.equal(sent.length, 1);
  assert.equal(JSON.parse(sent[0].output).status, "interrupted");
});
