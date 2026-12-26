import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, copyFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

test('concurrent saves do not lose entries or modify the real handover', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'atlas-store-'));
  try {
    const isolated = join(dir,'store.mjs');
    await copyFile(new URL('./store.js', import.meta.url), isolated);
    const store = await import(pathToFileURL(isolated));
    await Promise.all([store.saveEntry({id:'one'}),store.saveEntry({id:'two'})]);
    const listed = await store.listEntries();
    assert.equal(listed.count, 2);
    assert.deepEqual(listed.entries.map(x=>x.id).sort(), ['one','two']);
    assert.equal((await store.saveEntry([])).ok, false);
  } finally { await rm(dir, {recursive:true,force:true}); }
});
