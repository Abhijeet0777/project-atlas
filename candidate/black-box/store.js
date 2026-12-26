/**
 * PROJECT ATLAS — Engineering Black Box Store (Level 2)
 *
 * Persistent, queryable shift-handover store backed by `candidate/black-box/handover.json`
 * in Node.js (CLI / validator / fresh agent sessions) and browser-compatible in the
 * Vite 3D dashboard (`apps/dashboard/src/main.js`).
 */

const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
const HANDOVER_URL = new URL('./handover.json', import.meta.url);
const STORAGE_KEY = 'atlas_black_box_handover_v1';

export const BLACK_BOX_STATUS = {
  implemented: true,
  storeFile: 'candidate/black-box/handover.json',
  markdownSummary: 'candidate/black-box/handover.md',
  message: 'Level 2 Black Box handover is active and persisted on disk.',
};

const EMPTY_STORE = {
  schemaVersion: 1,
  updatedAt: new Date().toISOString(),
  system: 'ATLAS-6R Cell 04',
  summary: '',
  verifiedFacts: [],
  outdatedOrFalseClaims: [],
  keyFiles: [],
  nextActions: [],
  customEntries: [],
};

let memoryCache = null;
let pendingWrite = Promise.resolve();

async function getFs() {
  const mod = await import(/* @vite-ignore */ 'node:fs');
  return mod.default || mod;
}

async function loadStore() {
  if (isNode) {
    const fs = await getFs();
    if (!fs.existsSync(HANDOVER_URL)) {
      return structuredClone(EMPTY_STORE);
    }
    const parsed = JSON.parse(fs.readFileSync(HANDOVER_URL, 'utf8'));
    return { ...structuredClone(EMPTY_STORE), ...parsed };
  }

  if (memoryCache) return memoryCache;
  try {
    if (typeof localStorage !== 'undefined') {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        memoryCache = { ...structuredClone(EMPTY_STORE), ...JSON.parse(saved) };
        return memoryCache;
      }
    }
    if (typeof fetch === 'function') {
      const res = await fetch('/candidate/black-box/handover.json');
      if (res.ok) {
        memoryCache = { ...structuredClone(EMPTY_STORE), ...(await res.json()) };
        return memoryCache;
      }
    }
  } catch {
    // Fallback to empty store in restricted browser contexts
  }
  memoryCache = structuredClone(EMPTY_STORE);
  return memoryCache;
}

async function writeStore(store) {
  store.updatedAt = new Date().toISOString();
  if (isNode) {
    const fs = await getFs();
    const tempUrl = new URL(`./handover.${process.pid}.tmp`, import.meta.url);
    try {
      fs.writeFileSync(tempUrl, JSON.stringify(store, null, 2), 'utf8');
      fs.renameSync(tempUrl, HANDOVER_URL);
    } finally {
      if (fs.existsSync(tempUrl)) fs.unlinkSync(tempUrl);
    }
    return;
  }
  memoryCache = store;
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
    }
  } catch {
    // Ignore storage quota errors in browser
  }
}

function normalizeEntries(store) {
  const verified = (store.verifiedFacts || []).map((f) => ({
    ...f,
    category: 'verified',
  }));
  const outdated = (store.outdatedOrFalseClaims || []).map((c) => ({
    ...c,
    category: 'outdated_or_false',
  }));
  const custom = (store.customEntries || []).map((e) => ({
    ...e,
    category: e.category || 'custom',
  }));
  return [...verified, ...outdated, ...custom];
}

/**
 * Save a contextual engineering record persistently to disk.
 * @param {object} entry
 */
export function saveEntry(entry) {
  const task = pendingWrite.then(() => saveEntryInternal(entry));
  pendingWrite = task.catch(() => {});
  return task;
}

async function saveEntryInternal(entry) {
  if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
    return { ok: false, implemented: true, message: 'saveEntry requires an object.' };
  }
  const store = await loadStore();
  const stamped = {
    id: entry.id || `CUSTOM-${(store.customEntries?.length || 0) + 1}`,
    savedAt: new Date().toISOString(),
    ...entry,
  };
  if (entry.category === 'verified') {
    store.verifiedFacts.push(stamped);
  } else if (entry.category === 'outdated_or_false') {
    store.outdatedOrFalseClaims.push(stamped);
  } else {
    store.customEntries.push(stamped);
  }
  await writeStore(store);
  return { ok: true, implemented: true, entry: stamped };
}

/**
 * List all stored engineering context entries (verified + outdated/false + custom).
 */
export async function listEntries() {
  const store = await loadStore();
  const entries = normalizeEntries(store);
  return {
    ok: true,
    implemented: true,
    count: entries.length,
    entries,
  };
}

/**
 * Query relevant context entries by keyword, category, file, or scenario.
 * @param {{ keyword?: string, category?: string, file?: string }} [query]
 */
export async function queryEntries(query = {}) {
  const store = await loadStore();
  const all = normalizeEntries(store);
  const kw = (query.keyword || query.file || '').toLowerCase().trim();
  const cat = (query.category || '').toLowerCase().trim();

  const matches = all.filter((item) => {
    if (cat && String(item.category || '').toLowerCase() !== cat) return false;
    if (!kw) return true;
    return JSON.stringify(item).toLowerCase().includes(kw);
  });

  return {
    ok: true,
    implemented: true,
    count: matches.length,
    entries: matches,
  };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  const store = await loadStore();
  return {
    ok: true,
    implemented: true,
    summary: {
      system: store.system,
      updatedAt: store.updatedAt,
      overview: store.summary,
      verifiedCount: store.verifiedFacts.length,
      outdatedOrFalseCount: store.outdatedOrFalseClaims.length,
      verifiedFacts: store.verifiedFacts,
      outdatedOrFalseClaims: store.outdatedOrFalseClaims,
      keyFiles: store.keyFiles,
      nextActions: store.nextActions,
    },
  };
}
