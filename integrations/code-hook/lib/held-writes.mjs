// Writes the server held because what labels them could not be read: a 503
// whose reason is `derivation_pending` (the record of the run's reads, or the
// label state of what the write read) or `run_label_unavailable` stored
// nothing, and the same request passes once that record reads again. A hook
// write answered so, and not marked `retryable: false`, is kept whole in a
// durable file of its own (lib/durable-state.mjs, kind `held`): a capture or a
// brief. (The server marks such an answer to a session memory window, whose op
// is not idempotent, `retryable: false`, so its turns are read again instead.)
// It is kept with the body and headers it was last sent with, and the flusher
// (hooks/loom-flush.mjs) that a later hook starts sends it again unchanged
// (resendHeld in lib/flush-job.mjs): never rebuilt from the transcript, which
// would send turns the held write did not hold.
//
// A held write goes again only to the server and token it was sent with (the
// token kept as a fingerprint, never itself), only while its session reads on
// the record and unflagged by the session rule, and is dropped seven days after
// it was held, as the code hook's event files are. It waits 30 s, doubling to
// an hour, and never less than the `retry_after_s` the server's answer names:
// a write held until its writer's own reads leave the token's window names
// that wait, which can be hours.
//
// Imports only node: modules and the state modules the send gate reads.

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

import { HELD_KEEP_MS, durablePath, readDurable, writeDurable } from "./durable-state.mjs";
import { hookClient } from "./hook-client.mjs";
import { sessionView } from "./session-lineage.mjs";
import { sessionProtection } from "./session-protection.mjs";
import { removeFile, touchPrivateFile } from "./tmp-state.mjs";

/** The 503 reasons whose write passes, unchanged, once the record reads again. */
export const HELD_REASONS = new Set(["derivation_pending", "run_label_unavailable"]);
/** At most this many held writes; past it a new one is not kept. */
export const HELD_MAX = 100;
const FIRST_WAIT_MS = 30 * 1000;
const LONGEST_WAIT_MS = 60 * 60 * 1000;

/** Whether `res` (a WireResult) holds its write for an unreadable record: 503 with
 *  one of HELD_REASONS, and not marked `retryable: false` (a run that lost reads,
 *  which no resend passes). */
export function heldFor(res) {
  const detail = res?.body?.detail;
  return Number(res?.status) === 503 && HELD_REASONS.has(detail?.reason) && detail?.retryable !== false;
}

/** Whether `res` (a WireResult) refused a write for now: 429, or an answer the
 *  server marks `retryable: true`, which the same request passes later. */
export function refusedForNow(res) {
  return Number(res?.status) === 429 || res?.body?.detail?.retryable === true;
}

/** How long a held write waits after `attempts` resends the server held again:
 *  30 s doubling, at most an hour, and never less than the `retry_after_s` of
 *  the answer `res` that held it, at most HELD_KEEP_MS. */
export function heldWaitMs(attempts, res = null) {
  const backoff = Math.min(2 ** Math.max(0, attempts) * FIRST_WAIT_MS, LONGEST_WAIT_MS);
  const hint = Number(res?.body?.detail?.retry_after_s) * 1000;
  return Number.isFinite(hint) && hint > backoff ? Math.min(hint, HELD_KEEP_MS) : backoff;
}

const fingerprint = (token) => crypto.createHash("sha256").update(String(token)).digest("hex").slice(0, 16);

/** The held writes' directory under `env`'s durable root. */
function heldDir(env) {
  return path.dirname(durablePath("held", "-", { env }));
}

/** The held writes' files, claims left out. */
function heldFiles(env) {
  try {
    return fs
      .readdirSync(heldDir(env))
      .filter((name) => name.endsWith(".json"))
      .map((name) => path.join(heldDir(env), name));
  } catch {
    return [];
  }
}

const isEntry = (v) =>
  v?.v === 1 &&
  typeof v.op === "string" &&
  v.body !== null &&
  typeof v.body === "object" &&
  typeof v.server === "string" &&
  typeof v.token === "string" &&
  typeof v.session === "string" &&
  Number.isSafeInteger(v.attempts) &&
  Number.isFinite(v.held_ms) &&
  Number.isFinite(v.next_ms);

/** Keep the write `body` of `op` the server held (heldFor) for a resend to
 *  `serverUrl` with `token`, with the `headers` it was sent with, for `session`
 *  ("" for none), after the wait the answer `res` names (heldWaitMs). False when
 *  it was not kept: HELD_MAX writes are held already, or the file could not be
 *  written. */
export function holdWrite(
  op,
  body,
  { session = "", headers = null, res = null, serverUrl, token, now = Date.now(), env = process.env } = {},
) {
  if (!op || !body || typeof body !== "object" || !serverUrl || !token) return false;
  if (heldFiles(env).length >= HELD_MAX) return false;
  const key = `${now}:${process.pid}:${crypto.randomBytes(6).toString("hex")}`;
  return writeDurable(durablePath("held", key, { env }), {
    v: 1,
    op,
    body,
    ...(headers && typeof headers === "object" && { headers }),
    session: String(session ?? ""),
    server: String(serverUrl),
    token: fingerprint(token),
    attempts: 0,
    held_ms: now,
    next_ms: now + heldWaitMs(0, res),
  });
}

/** The held writes due by `now` for `serverUrl` and `token`, oldest first, as
 *  {file, entry}. One that cannot be read, or that names another server or token,
 *  is left as it is. */
export function dueHeld({ serverUrl, token, now = Date.now(), env = process.env } = {}) {
  if (!serverUrl || !token) return [];
  const fp = fingerprint(token);
  const due = [];
  for (const file of heldFiles(env)) {
    const got = readDurable(file);
    const entry = got.state === "ok" ? got.value : null;
    if (isEntry(entry) && entry.server === String(serverUrl) && entry.token === fp && entry.next_ms <= now) {
      due.push({ file, entry });
    }
  }
  return due.sort((a, b) => a.entry.held_ms - b.entry.held_ms);
}

/** Take the held write `file` for one resend: renamed to a claim no other process
 *  lists, and touched, since a rename keeps the time of a file last written up to
 *  an hour ago: the durable sweep removes the claim an hour after it was taken if
 *  this process dies before it settles it. The claim's path, or "" when another
 *  process took it first. */
export function claimHeld(file) {
  const claim = `${file}.${process.pid}.${crypto.randomBytes(3).toString("hex")}.tmp`;
  try {
    fs.renameSync(file, claim);
  } catch {
    return "";
  }
  touchPrivateFile(claim);
  return claim;
}

/** Settle the claim of held write `file`: `entry` written back for a later
 *  resend, or, with null, the write dropped. A write-back that fails puts the
 *  claim back as it was. */
export function settleHeld(file, claim, entry) {
  if (entry && !writeDurable(file, entry)) {
    try {
      fs.renameSync(claim, file);
      return;
    } catch {
      /* dropped with its claim */
    }
  }
  removeFile(claim);
}

/** Whether held write `entry` may still go at `now`: held less than seven days
 *  ago, by a session that reads on the record now and that the session rule does
 *  not flag (a write that names no session has none to read). */
export function heldMayGo(entry, { now = Date.now(), env = process.env, client = hookClient() } = {}) {
  if (now - entry.held_ms > HELD_KEEP_MS) return false;
  if (!entry.session) return true;
  if (sessionView(entry.session, { env }).off) return false;
  return !sessionProtection(client, entry.session, { env }).protected;
}
