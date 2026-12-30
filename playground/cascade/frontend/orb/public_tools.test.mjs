import assert from "node:assert/strict";
import test from "node:test";
import { LookupController } from "./public_tools.js";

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
