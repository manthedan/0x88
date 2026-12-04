import * as v from 'valibot';
import {
  Lc0ArtifactChannelManifestSchema,
  Lc0ArtifactReleaseManifestSchema,
  type Lc0ModelManifestEntrySchema,
  Lc0ModelManifestSchema,
} from './modelManifestSchema.ts';

type ImportMetaWithEnv = ImportMeta & { env?: Record<string, string | undefined> };
const env = (import.meta as ImportMetaWithEnv).env ?? {};

export type Lc0ModelCacheMode = 'url' | 'cache' | 'memory';
export type Lc0ModelLoadSource = 'url' | 'memory' | 'cache-storage' | 'network';
export type Lc0ModelVerificationMode = 'hashed' | 'metadata' | 'length-only' | 'unchecked';

export type Lc0ModelManifestEntry = v.InferOutput<typeof Lc0ModelManifestEntrySchema>;
export type Lc0ModelManifest = v.InferOutput<typeof Lc0ModelManifestSchema>;

export interface Lc0ModelLoadTelemetry {
  source: Lc0ModelLoadSource;
  requestCache?: RequestCache;
  manifestMs?: number;
  cacheReadMs?: number;
  downloadMs?: number;
  hashMs?: number;
  cacheWriteMs?: number;
  totalMs: number;
  preallocatedDownload?: boolean;
}

export interface Lc0ModelLoadResult {
  model: string | ArrayBuffer;
  /** URL handed to ORT or used for byte fetches; may be content-addressed. */
  url: string;
  /** Stable/logical URL requested by the caller when different from `url`. */
  logicalUrl?: string;
  mode: Lc0ModelCacheMode;
  cacheStatus: 'disabled' | 'unavailable' | 'quota-limited' | 'hit' | 'miss';
  bytes?: number;
  expectedBytes?: number;
  /** Computed or metadata-trusted sha256 of the loaded bytes. */
  sha256?: string;
  expectedSha256?: string;
  /** true/false when sha256 was checked against the manifest; undefined when not checkable. */
  sha256Valid?: boolean;
  verification?: Lc0ModelVerificationMode;
  /** Set when a stale/corrupt cached entry was evicted and refetched from the network. */
  revalidated?: boolean;
  /** Storage persistence state after an explicit persistence request. */
  storagePersistent?: boolean;
  cacheReadMs?: number;
  downloadMs?: number;
  hashMs?: number;
  elapsedMs: number;
  telemetry: Lc0ModelLoadTelemetry;
}

/** Persist/report provenance without retaining a full model buffer after preparation. */
export type Lc0ModelLoadInfo = Omit<Lc0ModelLoadResult, 'model'>;

export interface Lc0ModelVerificationMetadata {
  key: string;
  schemaVersion: number;
  runtimeVersion: string;
  cacheName: string;
  url: string;
  provenance?: ModelPinProvenance;
  expectedBytes?: number;
  expectedSha256?: string;
  observedBytes: number;
  sha256?: string;
  verifiedAt: number;
  lastUsedAt: number;
}

export interface Lc0ModelVerificationMetadataStore {
  get(key: string): Promise<Lc0ModelVerificationMetadata | undefined>;
  put(entry: Lc0ModelVerificationMetadata): Promise<void>;
  delete(key: string): Promise<void>;
  list(cacheName: string): Promise<Lc0ModelVerificationMetadata[]>;
  clear(cacheName: string): Promise<void>;
}

export interface Lc0ModelLoadOptions {
  cache?: boolean;
  /** Recovery only: bypass Cache Storage reads and stale HTTP bodies; verified bytes may repopulate the cache. */
  forceReload?: boolean;
  /** Lab/dev only: allow models without hash verification. Unverified bytes are never persisted. */
  allowUnverified?: boolean;
  /** Product models may require an app-manifest digest before consulting external channel metadata. */
  requireManifestEntry?: boolean;
  cacheName?: string;
  manifestUrl?: string;
  /** Already-validated entry from another model family's manifest (e.g. TVMJS). */
  manifestEntry?: Lc0ModelManifestEntry;
  /** Optional channel manifest whose release manifest maps stable URLs to immutable artifact URLs. */
  channelUrl?: string | null;
  /**
   * Network download progress. Even with allowUnverified, providing it forces
   * a streamed byte load ('memory' mode) rather than an opaque runtime URL fetch.
   * Not called for cache hits. `total` is the decoded Content-Length or the
   * manifest byte count and may be undefined.
   */
  onProgress?: (loadedBytes: number, totalBytes?: number) => void;
  /** Cancels caller-owned fetches; signaled loads do not share in-flight work. */
  signal?: AbortSignal;
  /** Request persistent browser storage after an explicit user cache opt-in. */
  requestPersistentStorage?: boolean;
  /** Minimum free quota retained after caching. Defaults to 64 MiB. */
  minimumFreeBytesAfterCache?: number;
  /** Rehash metadata-trusted entries after this age. Defaults to 30 days. */
  rehashAfterMs?: number;
  /** Model-level LRU bounds. Set to Infinity to disable a bound. */
  maxCacheEntries?: number;
  maxCacheBytes?: number;
  /** Injectable for tests or non-browser hosts; IndexedDB is used by default. */
  metadataStore?: Lc0ModelVerificationMetadataStore;
  /** Set by prefetchLc0ModelToCache: fail instead of downloading bytes Cache Storage cannot keep. */
  cacheOnly?: boolean;
  /** Serve Cache Storage only: fail with LC0_MODEL_DOWNLOAD_NOT_APPROVED instead of downloading. */
  noDownload?: boolean;
}

/** Error text of a noDownload load that needs network bytes; plain text survives worker messages. */
export const LC0_MODEL_DOWNLOAD_NOT_APPROVED = 'LC0 model download not approved';

function refuseUnapprovedDownload(options: Lc0ModelLoadOptions, modelUrl: string): void {
  if (options.noDownload) throw new Error(`${LC0_MODEL_DOWNLOAD_NOT_APPROVED}: ${modelUrl}`);
}

const DEFAULT_CACHE_NAME = 'lc0-browser-models-v1';
const DEFAULT_MANIFEST_URL = '/models/lc0/manifest.json';
const DEFAULT_CACHE_FREE_BYTES_RESERVE = 64 * 1024 * 1024;
const METADATA_DB_NAME = 'lc0-browser-model-cache-metadata';
const METADATA_STORE_NAME = 'verified-models';
const METADATA_SCHEMA_VERSION = 1;
const METADATA_RUNTIME_VERSION = 'lc0-model-cache-v2';
const DEFAULT_REHASH_AFTER_MS = 30 * 24 * 60 * 60 * 1000;
const DEFAULT_MAX_CACHE_ENTRIES = 8;
const DEFAULT_MAX_CACHE_BYTES = 1_000_000_000;

function defaultManifestUrlForModel(modelUrl: string): string {
  try {
    const url = new URL(modelUrl, location.href);
    if (url.pathname.startsWith('/models/lc0/')) return '/models/lc0/manifest.json';
    if (url.pathname.startsWith('/models/maia3/')) return '/models/maia3/manifest.json';
  } catch {}
  return DEFAULT_MANIFEST_URL;
}

function nowMs(): number {
  return typeof performance === 'undefined' ? Date.now() : performance.now();
}

function epochMs(): number {
  return Date.now();
}

function absoluteUrl(url: string): string {
  try {
    return new URL(url, typeof location === 'undefined' ? 'http://localhost/' : location.href).href;
  } catch {
    return url;
  }
}

function cacheApiAvailable(): boolean {
  return typeof caches !== 'undefined' && typeof fetch !== 'undefined' && typeof Response !== 'undefined';
}

async function cacheQuotaAllows(expectedBytes: number | undefined, options: Lc0ModelLoadOptions): Promise<boolean> {
  if (expectedBytes === undefined || expectedBytes <= 0 || typeof navigator === 'undefined') return true;
  const storage = navigator.storage;
  if (!storage?.estimate) return true;
  try {
    const estimate = await storage.estimate();
    const quota = Number(estimate.quota);
    const usage = Number(estimate.usage);
    if (!Number.isFinite(quota) || !Number.isFinite(usage) || quota <= 0) return true;
    const reserve = Math.max(0, Math.floor(Number(options.minimumFreeBytesAfterCache ?? DEFAULT_CACHE_FREE_BYTES_RESERVE) || 0));
    return quota - usage - expectedBytes >= reserve;
  } catch {
    return true;
  }
}

function telemetry(started: number, source: Lc0ModelLoadSource, values: Omit<Lc0ModelLoadTelemetry, 'source' | 'totalMs'> = {}): Lc0ModelLoadTelemetry {
  return { source, ...values, totalMs: nowMs() - started };
}

function metadataKey(cacheName: string, modelUrl: string): string {
  return `${cacheName}\n${absoluteUrl(modelUrl)}`;
}

function requestResult<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('IndexedDB request failed'));
  });
}

function transactionDone(transaction: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.error ?? new Error('IndexedDB transaction aborted'));
    transaction.onerror = () => reject(transaction.error ?? new Error('IndexedDB transaction failed'));
  });
}

let metadataDbPromise: Promise<IDBDatabase> | undefined;

function openMetadataDb(): Promise<IDBDatabase> {
  if (metadataDbPromise) return metadataDbPromise;
  metadataDbPromise = new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(METADATA_DB_NAME, METADATA_SCHEMA_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(METADATA_STORE_NAME)) {
        const store = db.createObjectStore(METADATA_STORE_NAME, { keyPath: 'key' });
        store.createIndex('cacheName', 'cacheName', { unique: false });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('Unable to open model metadata IndexedDB'));
    request.onblocked = () => reject(new Error('Model metadata IndexedDB upgrade was blocked'));
  }).catch((error) => {
    metadataDbPromise = undefined;
    throw error;
  });
  return metadataDbPromise as Promise<IDBDatabase>;
}

class IndexedDbModelMetadataStore implements Lc0ModelVerificationMetadataStore {
  async get(key: string): Promise<Lc0ModelVerificationMetadata | undefined> {
    const db = await openMetadataDb();
    const transaction = db.transaction(METADATA_STORE_NAME, 'readonly');
    const result = await requestResult(transaction.objectStore(METADATA_STORE_NAME).get(key));
    await transactionDone(transaction);
    return result as Lc0ModelVerificationMetadata | undefined;
  }

  async put(entry: Lc0ModelVerificationMetadata): Promise<void> {
    const db = await openMetadataDb();
    const transaction = db.transaction(METADATA_STORE_NAME, 'readwrite');
    transaction.objectStore(METADATA_STORE_NAME).put(entry);
    await transactionDone(transaction);
  }

  async delete(key: string): Promise<void> {
    const db = await openMetadataDb();
    const transaction = db.transaction(METADATA_STORE_NAME, 'readwrite');
    transaction.objectStore(METADATA_STORE_NAME).delete(key);
    await transactionDone(transaction);
  }

  async list(cacheName: string): Promise<Lc0ModelVerificationMetadata[]> {
    const db = await openMetadataDb();
    const transaction = db.transaction(METADATA_STORE_NAME, 'readonly');
    const store = transaction.objectStore(METADATA_STORE_NAME);
    const index = store.indexNames.contains('cacheName') ? store.index('cacheName') : undefined;
    const result = index
      ? await requestResult(index.getAll(IDBKeyRange.only(cacheName)))
      : (await requestResult(store.getAll())).filter((entry) => (entry as Lc0ModelVerificationMetadata).cacheName === cacheName);
    await transactionDone(transaction);
    return result as Lc0ModelVerificationMetadata[];
  }

  async clear(cacheName: string): Promise<void> {
    const entries = await this.list(cacheName);
    if (!entries.length) return;
    const db = await openMetadataDb();
    const transaction = db.transaction(METADATA_STORE_NAME, 'readwrite');
    const store = transaction.objectStore(METADATA_STORE_NAME);
    for (const entry of entries) store.delete(entry.key);
    await transactionDone(transaction);
  }
}

let defaultMetadataStore: Lc0ModelVerificationMetadataStore | undefined;

function browserMetadataStore(): Lc0ModelVerificationMetadataStore | undefined {
  if (typeof indexedDB === 'undefined') return undefined;
  defaultMetadataStore ??= new IndexedDbModelMetadataStore();
  return defaultMetadataStore;
}

async function ignoreMetadataFailure<T>(operation: (() => Promise<T>) | undefined): Promise<T | undefined> {
  if (!operation) return undefined;
  try {
    return await operation();
  } catch {
    // Cache Storage remains a correct, hash-validated fallback when IndexedDB
    // is disabled, blocked, full, or unavailable in a worker/browser mode.
    return undefined;
  }
}

const unreachable = Symbol('model metadata unreachable');
type ManifestLookup<T> = T | undefined | typeof unreachable;

async function fetchManifest<T>(url: string, cache: RequestCache, parse: (value: unknown) => T): Promise<ManifestLookup<T>> {
  const response = await fetch(url, { cache }).catch((): typeof unreachable => unreachable);
  if (response === unreachable) return unreachable;
  if (!response.ok) return undefined;
  try {
    return parse(await response.json());
  } catch {
    return undefined;
  }
}

const manifestFlights = new Map<string, Promise<ManifestLookup<Lc0ModelManifest>>>();

async function fetchModelManifest(manifestUrl: string): Promise<ManifestLookup<Lc0ModelManifest>> {
  const key = absoluteUrl(manifestUrl);
  const existing = manifestFlights.get(key);
  if (existing) return existing;
  const flight = fetchManifest(manifestUrl, 'no-cache', (value) => v.parse(Lc0ModelManifestSchema, value));
  manifestFlights.set(key, flight);
  try {
    return await flight;
  } finally {
    if (manifestFlights.get(key) === flight) manifestFlights.delete(key);
  }
}

export function modelFileName(modelUrl: string): string | undefined {
  const raw = new URL(absoluteUrl(modelUrl)).pathname.split('/').pop();
  try {
    return raw === undefined ? undefined : decodeURIComponent(raw).split('/').pop();
  } catch {
    return raw; // Exact URL pins and legacy non-UTF-8 URL octets remain valid.
  }
}

async function fetchManifestEntry(modelUrl: string, manifestUrl: string): Promise<ManifestLookup<Lc0ModelManifestEntry>> {
  const manifest = await fetchModelManifest(manifestUrl);
  if (manifest === unreachable) return unreachable;
  const absolute = absoluteUrl(modelUrl);
  const exact = manifest?.models?.find((entry) => entry.url === modelUrl || absoluteUrl(entry.url) === absolute);
  if (exact) return exact;
  const file = modelFileName(modelUrl);
  return manifest?.models?.find((entry) => entry.file === file);
}

function manifestArtifactUrl(entry: Lc0ModelManifestEntry | undefined, manifestUrl: string): string | undefined {
  if (!entry?.artifactUrl) return undefined;
  return new URL(entry.artifactUrl, new URL(manifestUrl, typeof location === 'undefined' ? 'http://localhost/' : location.href)).href;
}

function logicalUrlField(modelUrl: string, resolvedUrl: string): string | undefined {
  return absoluteUrl(resolvedUrl) === absoluteUrl(modelUrl) ? undefined : modelUrl;
}

interface ModelPinProvenance {
  logicalUrl: string;
  manifestUrl: string;
  channelUrl?: string;
  appManifestPin: boolean;
}

interface ResolvedModelArtifact {
  url: string;
  metadataUnreachable?: boolean;
  offline?: boolean;
  /** Encoded representation size when known, otherwise the raw artifact size. */
  downloadBytes?: number;
  expectedBytes?: number;
  expectedSha256?: string;
}

function cleanChannelUrl(raw: string | null | undefined): string | undefined {
  const trimmed = raw?.trim();
  if (!trimmed) return undefined;
  try {
    return new URL(trimmed, typeof location === 'undefined' ? 'http://localhost/' : location.href).href;
  } catch {
    return undefined;
  }
}

function configuredChannelUrl(): string | undefined {
  const globals = globalThis as { LC0_BROWSER_ARTIFACT_CHANNEL_URL?: string };
  return cleanChannelUrl(globals.LC0_BROWSER_ARTIFACT_CHANNEL_URL) ?? cleanChannelUrl(env.VITE_LC0_ARTIFACT_CHANNEL_URL);
}

function memoizedManifest<T>(cache: RequestCache, ttlMs: number, limit: number, parse: (value: unknown) => T) {
  const flights = new Map<string, Promise<ManifestLookup<T>>>();
  const recent = new Map<string, { value: T; expiresAt: number }>();
  return (url: string): Promise<ManifestLookup<T>> => {
    if (globalThis.navigator?.onLine === false) return Promise.resolve(unreachable);
    const hit = recent.get(url);
    if (hit && epochMs() < hit.expiresAt) return Promise.resolve(hit.value);
    if (hit) recent.delete(url);
    const existing = flights.get(url);
    if (existing) return existing;
    const flight = fetchManifest(url, cache, parse)
      .then((value) => {
        if (value !== undefined && value !== unreachable) {
          recent.set(url, { value, expiresAt: epochMs() + ttlMs });
          if (recent.size > limit) recent.delete(recent.keys().next().value!);
        }
        return value;
      })
      .finally(() => flights.delete(url));
    flights.set(url, flight);
    return flight;
  };
}

const fetchChannelManifest = memoizedManifest('no-cache', 30_000, 4, (value) => v.parse(Lc0ArtifactChannelManifestSchema, value));
const fetchReleaseManifest = memoizedManifest('force-cache', 60_000, 2, (value) => v.parse(Lc0ArtifactReleaseManifestSchema, value));

async function resolveChannelArtifactUrl(modelUrl: string, channelUrl: string | undefined): Promise<ManifestLookup<ResolvedModelArtifact>> {
  if (!channelUrl) return undefined;
  let logicalPath: string;
  try {
    logicalPath = new URL(modelUrl, typeof location === 'undefined' ? 'http://localhost/' : location.href).pathname;
  } catch {
    return undefined;
  }
  try {
    const channel = await fetchChannelManifest(channelUrl);
    if (!channel || channel === unreachable) return channel;
    const releasePath = channel.releaseManifestUrl ?? channel.releaseUrl;
    if (!releasePath) return undefined;
    const releaseUrl = new URL(releasePath, channelUrl).href;
    const release = await fetchReleaseManifest(releaseUrl);
    if (!release || release === unreachable) return release;
    const artifacts = release.artifacts ?? [];
    const exactArtifact = artifacts.find((entry) => entry.logicalUrl === logicalPath);
    const logicalFile = logicalPath.split('/').pop();
    const fallbackArtifacts = exactArtifact ? [] : artifacts.filter((entry) => !entry.logicalUrl && (entry.file === logicalFile || entry.name === logicalFile));
    const artifact = exactArtifact ?? (fallbackArtifacts.length === 1 ? fallbackArtifacts[0] : undefined);
    if (!artifact) return undefined;
    if (artifact.raw && artifact.representations?.length) {
      // Full model loads do not use Range, so prefer the immutable Brotli body.
      // Fetch transparently decodes it; integrity remains the decoded raw hash.
      const representation =
        artifact.representations.find((entry) => entry.encoding === 'br') ?? artifact.representations.find((entry) => entry.encoding === 'identity');
      if (!representation) return undefined;
      return {
        url: new URL(representation.url, releaseUrl).href,
        downloadBytes: representation.bytes,
        expectedBytes: artifact.raw.bytes,
        expectedSha256: artifact.raw.sha256,
      };
    }
    return artifact.artifactUrl
      ? {
          url: new URL(artifact.artifactUrl, releaseUrl).href,
          downloadBytes: artifact.bytes,
          expectedBytes: artifact.bytes,
          expectedSha256: artifact.sha256,
        }
      : undefined;
  } catch {
    return undefined;
  }
}

async function resolveArtifactUrl(
  modelUrl: string,
  manifest: { entry?: Lc0ModelManifestEntry; manifestUrl: string },
  channel: Promise<ManifestLookup<ResolvedModelArtifact>>,
): Promise<ResolvedModelArtifact> {
  const artifactUrl = manifestArtifactUrl(manifest.entry, manifest.manifestUrl);
  if (artifactUrl)
    return { url: artifactUrl, downloadBytes: manifest.entry?.bytes, expectedBytes: manifest.entry?.bytes, expectedSha256: manifest.entry?.sha256 };
  const channelArtifact = await channel;
  if (!channelArtifact || channelArtifact === unreachable)
    return {
      url: modelUrl,
      metadataUnreachable: channelArtifact === unreachable,
      downloadBytes: manifest.entry?.bytes,
      expectedBytes: manifest.entry?.bytes,
      expectedSha256: manifest.entry?.sha256,
    };
  // The asset host cannot replace pins supplied by the app-origin manifest.
  // Check outside resolveChannelArtifactUrl's unavailable-channel fallback catch:
  // contradictory metadata must fail closed, not silently choose another URL.
  const pinned = manifest.entry;
  if (
    (pinned?.sha256 !== undefined &&
      channelArtifact.expectedSha256 !== undefined &&
      pinned.sha256.toLowerCase() !== channelArtifact.expectedSha256.toLowerCase()) ||
    (pinned?.bytes !== undefined && channelArtifact.expectedBytes !== undefined && pinned.bytes !== channelArtifact.expectedBytes)
  )
    throw new Error(`LC0 channel artifact integrity mismatch for ${modelUrl}: release metadata disagrees with the model manifest`);
  return {
    ...channelArtifact,
    expectedBytes: pinned?.bytes ?? channelArtifact.expectedBytes,
    expectedSha256: pinned?.sha256 ?? channelArtifact.expectedSha256,
  };
}

export interface Lc0ModelBytesExpectation {
  expectedBytes?: number;
  expectedSha256?: string;
}

export interface Lc0ModelBytesCheck {
  ok: boolean;
  byteLength: number;
  /** Lowercase hex sha256, present only when it was computed or trusted from metadata. */
  sha256?: string;
  /** true when the sha256 was compared against an expected value. */
  sha256Checked: boolean;
  hashMs?: number;
  reason?: string;
}

/** Compute the lowercase-hex sha256 of model bytes using SubtleCrypto. */
export async function sha256Hex(bytes: ArrayBuffer | Uint8Array, subtle: SubtleCrypto | undefined = globalThis.crypto?.subtle): Promise<string> {
  if (!subtle) throw new Error('SubtleCrypto unavailable for sha256');
  const source = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const digest = await subtle.digest('SHA-256', source as unknown as BufferSource);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

/** Validate model bytes against the manifest's decoded byte length and SHA-256. */
export async function verifyLc0ModelBytes(
  bytes: ArrayBuffer,
  expectation: Lc0ModelBytesExpectation = {},
  allowUnverified = false,
): Promise<Lc0ModelBytesCheck> {
  const byteLength = bytes.byteLength;
  if (expectation.expectedBytes !== undefined && byteLength !== expectation.expectedBytes) {
    return { ok: false, byteLength, sha256Checked: false, reason: `byte length mismatch: got ${byteLength}, expected ${expectation.expectedBytes}` };
  }
  if (!expectation.expectedSha256) {
    return { ok: allowUnverified, byteLength, sha256Checked: false, reason: 'Model integrity metadata is unavailable. Please retry loading the model.' };
  }
  const subtle = globalThis.crypto?.subtle;
  if (!subtle)
    return { ok: allowUnverified, byteLength, sha256Checked: false, reason: 'SHA-256 verification is unavailable. Please retry in a secure browser context.' };
  const hashStarted = nowMs();
  const sha256 = await sha256Hex(bytes, subtle);
  const hashMs = nowMs() - hashStarted;
  if (sha256 !== expectation.expectedSha256.toLowerCase()) {
    return {
      ok: false,
      byteLength,
      sha256,
      sha256Checked: true,
      hashMs,
      reason: `sha256 mismatch: got ${sha256}, expected ${expectation.expectedSha256.toLowerCase()}`,
    };
  }
  return { ok: true, byteLength, sha256, sha256Checked: true, hashMs };
}

function metadataMatches(
  metadata: Lc0ModelVerificationMetadata | undefined,
  byteLength: number,
  expectation: Lc0ModelBytesExpectation,
  rehashAfterMs: number,
): metadata is Lc0ModelVerificationMetadata {
  if (!metadata || metadata.schemaVersion !== METADATA_SCHEMA_VERSION || metadata.runtimeVersion !== METADATA_RUNTIME_VERSION) return false;
  if (!expectation.expectedSha256 || metadata.sha256 !== expectation.expectedSha256.toLowerCase()) return false;
  if (metadata.observedBytes !== byteLength) return false;
  if (expectation.expectedBytes !== undefined && metadata.observedBytes !== expectation.expectedBytes) return false;
  return rehashAfterMs === Infinity || epochMs() - metadata.verifiedAt <= Math.max(0, rehashAfterMs);
}

export interface Lc0ModelDownloadState {
  url: string;
  downloadBytes?: number;
  cached: boolean;
}

/** Read-only UI probe: resolve the loader's exact artifact and require a current
 * verification record AND a Cache Storage key. Never download/read model bytes,
 * create a cache bucket, update LRU metadata, or weaken the inference loader.
 */
export async function inspectLc0ModelDownload(modelUrl: string, options: Lc0ModelLoadOptions = {}): Promise<Lc0ModelDownloadState> {
  const { resolved } = await resolveLoaderArtifact(modelUrl, options);
  const state: Lc0ModelDownloadState = { url: resolved.url, downloadBytes: resolved.downloadBytes, cached: false };
  const cacheName = options.cacheName ?? DEFAULT_CACHE_NAME;
  try {
    if (!cacheApiAvailable() || !/^[a-f0-9]{64}$/i.test(resolved.expectedSha256 ?? '') || !(await untilAborted(caches.has(cacheName), options.signal)))
      return state;
    const store = options.metadataStore ?? browserMetadataStore();
    const key = metadataKey(cacheName, resolved.url);
    const metadata = await untilAborted(ignoreMetadataFailure(store ? () => store.get(key) : undefined), options.signal);
    if (
      !metadata ||
      metadata.key !== key ||
      metadata.cacheName !== cacheName ||
      metadata.url !== absoluteUrl(resolved.url) ||
      !metadataMatches(metadata, metadata.observedBytes, resolved, resolved.offline ? Infinity : (options.rehashAfterMs ?? DEFAULT_REHASH_AFTER_MS))
    )
      return state;
    const cache = await untilAborted(caches.open(cacheName), options.signal);
    const keys = await untilAborted(cache.keys(new Request(resolved.url)), options.signal);
    return { ...state, cached: keys.length > 0 };
  } catch (error) {
    if (options.signal?.aborted) throw error;
    return state; // Missing/denied/stale verification is never a confirmed cache hit.
  }
}

declare const __SHIPPED_MODEL_PINS__: Record<string, Record<string, Lc0ModelBytesExpectation>>;

function shippedModelPin(provenance: ModelPinProvenance): Lc0ModelBytesExpectation | undefined {
  if (typeof __SHIPPED_MODEL_PINS__ === 'undefined') return undefined;
  const manifest = new URL(provenance.manifestUrl);
  if (provenance.manifestUrl !== absoluteUrl(manifest.pathname)) return undefined;
  return __SHIPPED_MODEL_PINS__[manifest.pathname]?.[new URL(provenance.logicalUrl).pathname];
}

async function resolveOfflineArtifact(
  provenance: ModelPinProvenance,
  options: Lc0ModelLoadOptions,
  expectation: Lc0ModelBytesExpectation | undefined,
  legacyPin: Lc0ModelBytesExpectation | undefined,
): Promise<ResolvedModelArtifact | undefined> {
  if (options.cache === false || options.forceReload || !cacheApiAvailable()) return undefined;
  const store = options.metadataStore ?? browserMetadataStore();
  if (!store) return undefined;
  const cacheName = options.cacheName ?? DEFAULT_CACHE_NAME;
  const records = await ignoreMetadataFailure(() => store.list(cacheName));
  const candidates = records?.filter((record) => {
    const pin = record.provenance;
    if (pin) {
      if (pin.logicalUrl !== provenance.logicalUrl || pin.manifestUrl !== provenance.manifestUrl || pin.channelUrl !== provenance.channelUrl) return false;
    } else {
      const pinnedLegacy = metadataMatches(record, record.observedBytes, legacyPin ?? {}, Infinity);
      const directLegacy =
        !legacyPin &&
        !options.requireManifestEntry &&
        record.url === provenance.logicalUrl &&
        provenance.manifestUrl === absoluteUrl(defaultManifestUrlForModel(provenance.logicalUrl));
      if (!pinnedLegacy && !directLegacy) return false;
    }
    if (options.requireManifestEntry && pin && !pin.appManifestPin) return false;
    return (
      record.key === metadataKey(cacheName, record.url) &&
      record.cacheName === cacheName &&
      /^[a-f0-9]{64}$/.test(record.sha256 ?? '') &&
      record.expectedSha256 === record.sha256 &&
      metadataMatches(
        record,
        record.observedBytes,
        {
          expectedSha256: expectation?.expectedSha256 ?? record.expectedSha256,
          expectedBytes: expectation?.expectedBytes ?? record.expectedBytes,
        },
        Infinity,
      )
    );
  });
  const record = candidates?.sort((a, b) => b.lastUsedAt - a.lastUsedAt)[0];
  if (!record) return undefined;
  return { url: record.url, expectedSha256: record.sha256, expectedBytes: record.observedBytes, offline: true };
}

async function resolveLoaderArtifact(modelUrl: string, options: Lc0ModelLoadOptions) {
  options.signal?.throwIfAborted();
  const started = nowMs();
  const manifestUrl = options.manifestUrl ?? (options.manifestEntry ? modelUrl : defaultManifestUrlForModel(modelUrl));
  const manifestFlight = options.manifestEntry ?? fetchManifestEntry(modelUrl, manifestUrl);
  const channelUrl = options.channelUrl === null ? undefined : (cleanChannelUrl(options.channelUrl) ?? configuredChannelUrl());
  const parallelChannel = options.requireManifestEntry || options.manifestEntry?.artifactUrl ? undefined : resolveChannelArtifactUrl(modelUrl, channelUrl);
  const lookup = await untilAborted(Promise.resolve(manifestFlight), options.signal);
  const entry = lookup === unreachable ? undefined : lookup;
  const manifestMs = nowMs() - started;
  const provenance: ModelPinProvenance = {
    logicalUrl: absoluteUrl(modelUrl),
    manifestUrl: absoluteUrl(manifestUrl),
    channelUrl,
    appManifestPin: /^[a-f0-9]{64}$/i.test(entry?.sha256 ?? ''),
  };
  const appPinMissing = options.requireManifestEntry && !provenance.appManifestPin;
  const resolved = appPinMissing
    ? undefined
    : await untilAborted(
        resolveArtifactUrl(
          modelUrl,
          { entry, manifestUrl },
          parallelChannel ?? resolveChannelArtifactUrl(modelUrl, entry?.artifactUrl ? undefined : channelUrl),
        ),
        options.signal,
      );
  if (resolved?.metadataUnreachable || (lookup === unreachable && (!resolved || resolved.url === modelUrl))) {
    const legacyPin = lookup === unreachable ? shippedModelPin(provenance) : provenance.appManifestPin ? resolved : undefined;
    const offline = await untilAborted(resolveOfflineArtifact(provenance, options, resolved, legacyPin), options.signal);
    if (offline) return { resolved: offline, provenance, manifestMs };
  }
  if (!resolved) throw new Error(`App-origin model integrity metadata is unavailable for ${modelUrl}. Please retry loading the model.`);
  return { resolved, provenance, manifestMs };
}

/** Whether Cache Storage has an entry for the loader's exact artifact, without
 * reading its body or consulting verification metadata. Not proof of integrity:
 * the loader still verifies the entry (metadata, else a rehash) when it reads it.
 */
export async function lc0ModelCacheEntryExists(modelUrl: string, options: Lc0ModelLoadOptions = {}): Promise<boolean> {
  const { resolved } = await resolveLoaderArtifact(modelUrl, options);
  const cacheName = options.cacheName ?? DEFAULT_CACHE_NAME;
  if (!cacheApiAvailable() || !(await untilAborted(caches.has(cacheName), options.signal))) return false;
  const cache = await untilAborted(caches.open(cacheName), options.signal);
  return (await untilAborted(cache.keys(new Request(resolved.url)), options.signal)).length > 0;
}

interface FetchModelBytesResult {
  bytes: ArrayBuffer;
  downloadMs: number;
  preallocated: boolean;
}

async function fetchModelBytes(
  request: Request,
  modelUrl: string,
  expectedBytes: number | undefined,
  onProgress: Lc0ModelLoadOptions['onProgress'],
): Promise<FetchModelBytesResult> {
  const started = nowMs();
  const response = await fetch(request);
  if (!response.ok) throw new Error(`LC0 model fetch failed for ${modelUrl}: ${response.status}`);
  if (!response.body) return { bytes: await response.arrayBuffer(), downloadMs: nowMs() - started, preallocated: false };

  const headerLength = Number(response.headers.get('content-length') ?? '');
  const encoded = !!response.headers.get('content-encoding');
  const total = !encoded && Number.isFinite(headerLength) && headerLength > 0 ? headerLength : expectedBytes;
  const reader = response.body.getReader();
  let target = total && Number.isSafeInteger(total) && total > 0 ? new Uint8Array(total) : new Uint8Array(0);
  let loaded = 0;
  onProgress?.(0, total);
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const required = loaded + value.byteLength;
    if (required > target.byteLength) {
      const grown = new Uint8Array(Math.max(required, target.byteLength ? target.byteLength * 2 : 64 * 1024));
      grown.set(target.subarray(0, loaded));
      target = grown;
    }
    target.set(value, loaded);
    loaded = required;
    onProgress?.(loaded, total);
  }
  const preallocated = Boolean(total && loaded === target.byteLength);
  const bytes = loaded === target.byteLength ? target.buffer : target.buffer.slice(0, loaded);
  return { bytes, downloadMs: nowMs() - started, preallocated };
}

function verificationMode(check: Lc0ModelBytesCheck): Lc0ModelVerificationMode {
  if (check.sha256Checked) return 'hashed';
  return check.byteLength >= 0 ? 'length-only' : 'unchecked';
}

function verifiedMetadata(
  key: string,
  cacheName: string,
  modelUrl: string,
  expectation: Lc0ModelBytesExpectation,
  check: Lc0ModelBytesCheck,
  provenance: ModelPinProvenance,
): Lc0ModelVerificationMetadata {
  const time = epochMs();
  return {
    key,
    schemaVersion: METADATA_SCHEMA_VERSION,
    runtimeVersion: METADATA_RUNTIME_VERSION,
    cacheName,
    url: absoluteUrl(modelUrl),
    provenance,
    expectedBytes: expectation.expectedBytes,
    expectedSha256: expectation.expectedSha256?.toLowerCase(),
    observedBytes: check.byteLength,
    sha256: check.sha256,
    verifiedAt: time,
    lastUsedAt: time,
  };
}

async function requestPersistentStorage(enabled: boolean | undefined): Promise<boolean | undefined> {
  if (!enabled || typeof navigator === 'undefined' || !navigator.storage) return undefined;
  try {
    if (await navigator.storage.persisted?.()) return true;
    if (!navigator.userActivation?.isActive) return undefined;
    return await navigator.storage.persist?.();
  } catch {
    return undefined;
  }
}

async function enforceModelCacheBounds(
  cache: Cache,
  cacheName: string,
  keepUrl: string,
  store: Lc0ModelVerificationMetadataStore | undefined,
  options: Lc0ModelLoadOptions,
): Promise<void> {
  const maxEntries = options.maxCacheEntries ?? DEFAULT_MAX_CACHE_ENTRIES;
  const maxBytes = options.maxCacheBytes ?? DEFAULT_MAX_CACHE_BYTES;
  if (maxEntries === Infinity && maxBytes === Infinity) return;

  const keys = await cache.keys();
  const records = (await ignoreMetadataFailure(store ? () => store.list(cacheName) : undefined)) ?? [];
  const byUrl = new Map(records.map((entry) => [entry.url, entry]));
  const candidates = keys.map((request, order) => {
    const url = absoluteUrl(request.url);
    const metadata = byUrl.get(url);
    return { request, url, order, bytes: metadata?.observedBytes ?? 0, lastUsedAt: metadata?.lastUsedAt ?? 0 };
  });
  let entries = candidates.length;
  let bytes = candidates.reduce((sum, entry) => sum + entry.bytes, 0);
  const oldestFirst = candidates.filter((entry) => entry.url !== absoluteUrl(keepUrl)).sort((a, b) => a.lastUsedAt - b.lastUsedAt || a.order - b.order);
  for (const entry of oldestFirst) {
    if (entries <= maxEntries && bytes <= maxBytes) break;
    if (await cache.delete(entry.request)) {
      entries -= 1;
      bytes -= entry.bytes;
      await ignoreMetadataFailure(store ? () => store.delete(metadataKey(cacheName, entry.url)) : undefined);
    }
  }
}

interface ModelLoadFlight {
  promise: Promise<Lc0ModelLoadResult>;
  progress: Set<NonNullable<Lc0ModelLoadOptions['onProgress']>>;
  latestProgress?: { loaded: number; total?: number };
}

const modelLoadFlights = new Map<string, ModelLoadFlight>();

function modelLoadFlightKey(modelUrl: string, options: Lc0ModelLoadOptions): string | undefined {
  // Injectable stores intentionally opt out so tests and isolated callers do not
  // accidentally share a load across different persistence domains.
  if (!options.cache || options.metadataStore || options.signal) return undefined;
  return JSON.stringify([
    absoluteUrl(modelUrl),
    options.cacheName ?? DEFAULT_CACHE_NAME,
    absoluteUrl(options.manifestUrl ?? defaultManifestUrlForModel(modelUrl)),
    options.manifestEntry ?? null,
    options.channelUrl ?? configuredChannelUrl() ?? null,
    options.allowUnverified ?? false,
    options.requireManifestEntry ?? false,
    options.forceReload ?? false,
    options.rehashAfterMs ?? DEFAULT_REHASH_AFTER_MS,
    options.requestPersistentStorage ?? false,
    options.minimumFreeBytesAfterCache ?? DEFAULT_CACHE_FREE_BYTES_RESERVE,
    options.maxCacheEntries ?? DEFAULT_MAX_CACHE_ENTRIES,
    options.maxCacheBytes ?? DEFAULT_MAX_CACHE_BYTES,
    options.cacheOnly ?? false,
    options.noDownload ?? false,
  ]);
}

/** Share concurrent same-realm model fetch/read/hash work without retaining bytes after settlement. */
export function loadLc0ModelForOrt(modelUrl: string, options: Lc0ModelLoadOptions = {}): Promise<Lc0ModelLoadResult> {
  const key = modelLoadFlightKey(modelUrl, options);
  if (!key) return loadLc0ModelForOrtUnshared(modelUrl, options);
  const existing = modelLoadFlights.get(key);
  if (existing) {
    if (options.onProgress) {
      existing.progress.add(options.onProgress);
      if (existing.latestProgress) options.onProgress(existing.latestProgress.loaded, existing.latestProgress.total);
    }
    return existing.promise;
  }
  const progress = new Set<NonNullable<Lc0ModelLoadOptions['onProgress']>>();
  if (options.onProgress) progress.add(options.onProgress);
  const entry = {} as ModelLoadFlight;
  const sharedOptions: Lc0ModelLoadOptions = {
    ...options,
    onProgress: (loaded, total) => {
      entry.latestProgress = { loaded, total };
      for (const callback of entry.progress) callback(loaded, total);
    },
  };
  entry.progress = progress;
  entry.promise = loadLc0ModelForOrtUnshared(modelUrl, sharedOptions);
  modelLoadFlights.set(key, entry);
  void entry.promise
    .finally(() => {
      if (modelLoadFlights.get(key) === entry) modelLoadFlights.delete(key);
      entry.progress.clear();
    })
    .catch(() => undefined);
  return entry.promise;
}

/**
 * Waits for `promise` but rejects as soon as `signal` aborts. The underlying
 * work is left running because metadata requests are shared through
 * single-flight maps, and one caller's abort must not cancel another's wait.
 */
export function untilAborted<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) {
    void promise.catch(() => undefined); // The shared operation may fail after this consumer has stopped waiting.
    return Promise.reject(signal.reason);
  }
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason);
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort));
  });
}

async function loadLc0ModelForOrtUnshared(modelUrl: string, options: Lc0ModelLoadOptions): Promise<Lc0ModelLoadResult> {
  options.signal?.throwIfAborted();
  const started = nowMs();
  const { resolved, provenance, manifestMs } = await resolveLoaderArtifact(modelUrl, options);
  const expectation: Lc0ModelBytesExpectation = { expectedBytes: resolved.expectedBytes, expectedSha256: resolved.expectedSha256 };
  if (!options.allowUnverified && !/^[a-f0-9]{64}$/i.test(expectation.expectedSha256 ?? '')) {
    throw new Error(`LC0 model integrity metadata is unavailable for ${modelUrl}. Please retry loading the model.`);
  }

  const offlineMiss = (): never => {
    refuseUnapprovedDownload(options, modelUrl);
    throw new Error(`No verified cached model available offline for ${modelUrl}. Reconnect to download the model.`);
  };
  if (!options.cache) {
    if (resolved.offline) return offlineMiss();
    return fetchUncachedVerifiedModel(modelUrl, resolved, options, started, manifestMs, 'disabled');
  }

  if (!cacheApiAvailable() || !expectation.expectedSha256) {
    return fetchUncachedVerifiedModel(modelUrl, resolved, options, started, manifestMs);
  }

  const cacheName = options.cacheName ?? DEFAULT_CACHE_NAME;
  const store = options.metadataStore ?? browserMetadataStore();
  const key = metadataKey(cacheName, resolved.url);
  const cacheKey = new Request(resolved.url);
  const fetchRequest = new Request(resolved.url, { cache: options.forceReload ? 'reload' : 'force-cache', signal: options.signal });
  let cache: Cache;
  let cached: Response | undefined;
  const storagePersistent = await requestPersistentStorage(options.requestPersistentStorage);
  options.signal?.throwIfAborted();
  try {
    cache = await caches.open(cacheName);
    cached = options.forceReload ? undefined : await cache.match(cacheKey);
  } catch {
    if (resolved.offline) return offlineMiss();
    return fetchUncachedVerifiedModel(modelUrl, resolved, options, started, manifestMs);
  }

  if (cached) {
    const cacheReadStarted = nowMs();
    let bytes: ArrayBuffer;
    try {
      bytes = await cached.arrayBuffer();
    } catch {
      if (resolved.offline) return offlineMiss();
      return fetchUncachedVerifiedModel(modelUrl, resolved, options, started, manifestMs);
    }
    options.signal?.throwIfAborted();
    const cacheReadMs = nowMs() - cacheReadStarted;
    const metadata = resolved.offline ? undefined : await ignoreMetadataFailure(store ? () => store.get(key) : undefined);
    options.signal?.throwIfAborted();
    if (metadataMatches(metadata, bytes.byteLength, expectation, options.rehashAfterMs ?? DEFAULT_REHASH_AFTER_MS)) {
      await ignoreMetadataFailure(store ? () => store.put({ ...metadata, provenance, lastUsedAt: epochMs() }) : undefined);
      options.signal?.throwIfAborted();
      return {
        model: bytes,
        url: resolved.url,
        logicalUrl: logicalUrlField(modelUrl, resolved.url),
        mode: 'cache',
        cacheStatus: 'hit',
        bytes: bytes.byteLength,
        expectedBytes: expectation.expectedBytes,
        sha256: metadata.sha256,
        expectedSha256: expectation.expectedSha256,
        sha256Valid: true,
        verification: 'metadata',
        cacheReadMs,
        hashMs: 0,
        storagePersistent,
        elapsedMs: nowMs() - started,
        telemetry: telemetry(started, 'cache-storage', { manifestMs, cacheReadMs, hashMs: 0 }),
      };
    }

    const check = await verifyLc0ModelBytes(bytes, expectation, options.allowUnverified && !resolved.offline);
    options.signal?.throwIfAborted();
    if (check.ok && check.sha256Checked) {
      if (!resolved.offline) {
        await ignoreMetadataFailure(store ? () => store.put(verifiedMetadata(key, cacheName, resolved.url, expectation, check, provenance)) : undefined);
      }
      options.signal?.throwIfAborted();
      return {
        model: bytes,
        url: resolved.url,
        logicalUrl: logicalUrlField(modelUrl, resolved.url),
        mode: 'cache',
        cacheStatus: 'hit',
        bytes: bytes.byteLength,
        expectedBytes: expectation.expectedBytes,
        sha256: check.sha256,
        expectedSha256: expectation.expectedSha256,
        sha256Valid: check.sha256Checked ? true : undefined,
        verification: verificationMode(check),
        cacheReadMs,
        hashMs: check.hashMs ?? 0,
        storagePersistent,
        elapsedMs: nowMs() - started,
        telemetry: telemetry(started, 'cache-storage', { manifestMs, cacheReadMs, hashMs: check.hashMs }),
      };
    }

    await cache.delete(cacheKey).catch(() => false);
    options.signal?.throwIfAborted();
    await ignoreMetadataFailure(store ? () => store.delete(key) : undefined);
    options.signal?.throwIfAborted();
    if (resolved.offline) return offlineMiss();
    if (!(await cacheQuotaAllows(expectation.expectedBytes, options))) {
      options.signal?.throwIfAborted();
      return {
        ...(await fetchUncachedVerifiedModel(modelUrl, resolved, options, started, manifestMs, 'quota-limited', storagePersistent)),
        revalidated: true,
        cacheReadMs,
      };
    }
    const reloadRequest = new Request(resolved.url, { cache: 'reload', signal: options.signal });
    const result = await fetchAndCacheModel(
      cache,
      cacheKey,
      reloadRequest,
      modelUrl,
      resolved.url,
      expectation,
      started,
      cacheName,
      key,
      store,
      options,
      storagePersistent,
      provenance,
      {
        manifestMs,
        cacheReadMs,
        hashMs: check.hashMs,
      },
    );
    return { ...result, revalidated: true };
  }

  if (resolved.offline) return offlineMiss();
  if (!(await cacheQuotaAllows(expectation.expectedBytes, options))) {
    options.signal?.throwIfAborted();
    return fetchUncachedVerifiedModel(modelUrl, resolved, options, started, manifestMs, 'quota-limited', storagePersistent);
  }

  return fetchAndCacheModel(
    cache,
    cacheKey,
    fetchRequest,
    modelUrl,
    resolved.url,
    expectation,
    started,
    cacheName,
    key,
    store,
    options,
    storagePersistent,
    provenance,
    {
      manifestMs,
    },
  );
}

/**
 * Download, verify and store a model in Cache Storage through the normal
 * loader. mode 'cache' means Cache Storage holds verified bytes (already, or
 * now); 'memory' means cache.put failed and `model` holds the verified bytes.
 * Rejects before downloading when Cache Storage or its quota cannot keep the model.
 */
export function prefetchLc0ModelToCache(modelUrl: string, options: Lc0ModelLoadOptions = {}): Promise<Lc0ModelLoadResult> {
  return loadLc0ModelForOrt(modelUrl, { ...options, cache: true, cacheOnly: true });
}

async function fetchUncachedVerifiedModel(
  modelUrl: string,
  resolved: ResolvedModelArtifact,
  options: Lc0ModelLoadOptions,
  started: number,
  manifestMs: number,
  cacheStatus: 'disabled' | 'unavailable' | 'quota-limited' = 'unavailable',
  storagePersistent?: boolean,
): Promise<Lc0ModelLoadResult> {
  options.signal?.throwIfAborted();
  refuseUnapprovedDownload(options, modelUrl);
  if (options.cacheOnly) throw new Error(`LC0 model cannot be cached here (${cacheStatus}): ${modelUrl}`);
  if (options.allowUnverified && !options.onProgress && !resolved.expectedSha256 && resolved.expectedBytes === undefined) {
    return {
      model: resolved.url,
      url: resolved.url,
      logicalUrl: logicalUrlField(modelUrl, resolved.url),
      mode: 'url',
      cacheStatus,
      verification: 'unchecked',
      storagePersistent,
      elapsedMs: nowMs() - started,
      telemetry: telemetry(started, 'url', { manifestMs }),
    };
  }
  const download = await fetchModelBytes(
    new Request(resolved.url, { signal: options.signal, ...(options.forceReload ? { cache: 'reload' } : {}) }),
    resolved.url,
    resolved.expectedBytes,
    options.onProgress,
  );
  options.signal?.throwIfAborted();
  const check = await verifyLc0ModelBytes(download.bytes, resolved, options.allowUnverified);
  options.signal?.throwIfAborted();
  if (!check.ok) throw new Error(`LC0 model validation failed for ${modelUrl}: ${check.reason}`);
  return {
    model: download.bytes,
    url: resolved.url,
    logicalUrl: logicalUrlField(modelUrl, resolved.url),
    mode: 'memory',
    cacheStatus,
    storagePersistent,
    bytes: download.bytes.byteLength,
    expectedBytes: resolved.expectedBytes,
    expectedSha256: resolved.expectedSha256,
    sha256: check.sha256,
    sha256Valid: check.sha256Checked ? true : undefined,
    verification: verificationMode(check),
    downloadMs: download.downloadMs,
    hashMs: check.hashMs ?? 0,
    elapsedMs: nowMs() - started,
    telemetry: telemetry(started, 'memory', { manifestMs, downloadMs: download.downloadMs, hashMs: check.hashMs, preallocatedDownload: download.preallocated }),
  };
}

async function fetchAndCacheModel(
  cache: Cache,
  cacheKey: Request,
  fetchRequest: Request,
  logicalModelUrl: string,
  fetchModelUrl: string,
  expectation: Lc0ModelBytesExpectation,
  started: number,
  cacheName: string,
  key: string,
  store: Lc0ModelVerificationMetadataStore | undefined,
  options: Lc0ModelLoadOptions,
  storagePersistent: boolean | undefined,
  provenance: ModelPinProvenance,
  inheritedTelemetry: Pick<Lc0ModelLoadTelemetry, 'manifestMs' | 'cacheReadMs' | 'hashMs'> = {},
): Promise<Lc0ModelLoadResult> {
  refuseUnapprovedDownload(options, logicalModelUrl);
  const download = await fetchModelBytes(fetchRequest, fetchModelUrl, expectation.expectedBytes, options.onProgress);
  options.signal?.throwIfAborted();
  const check = await verifyLc0ModelBytes(download.bytes, expectation, options.allowUnverified);
  options.signal?.throwIfAborted();
  if (!check.ok) throw new Error(`LC0 model validation failed for ${fetchModelUrl}: ${check.reason}`);

  const cacheWriteStarted = nowMs();
  let cacheWritable = check.sha256Checked;
  if (cacheWritable) {
    try {
      const bytes = new Uint8Array(download.bytes);
      let offset = 0;
      const body = new ReadableStream<Uint8Array<ArrayBuffer>>({
        pull(controller) {
          const end = Math.min(offset + 256 * 1024, bytes.length);
          if (end > offset) controller.enqueue(bytes.subarray(offset, end));
          offset = end;
          if (offset === bytes.length) controller.close();
        },
      });
      await cache.put(cacheKey, new Response(body));
    } catch {
      cacheWritable = false;
    }
  }
  options.signal?.throwIfAborted();
  const cacheWriteMs = nowMs() - cacheWriteStarted;
  if (cacheWritable) {
    await ignoreMetadataFailure(store ? () => store.put(verifiedMetadata(key, cacheName, fetchModelUrl, expectation, check, provenance)) : undefined);
    options.signal?.throwIfAborted();
    try {
      await enforceModelCacheBounds(cache, cacheName, fetchModelUrl, store, options);
    } catch {
      // Do not keep adding entries when optional storage cannot enforce its LRU.
      cacheWritable = false;
      await cache.delete(cacheKey).catch(() => false);
      await ignoreMetadataFailure(store ? () => store.delete(key) : undefined);
    }
    options.signal?.throwIfAborted();
  }
  const hashMs = check.hashMs ?? 0;
  return {
    model: download.bytes,
    url: fetchModelUrl,
    logicalUrl: logicalUrlField(logicalModelUrl, fetchModelUrl),
    mode: cacheWritable ? 'cache' : 'memory',
    cacheStatus: cacheWritable ? 'miss' : 'unavailable',
    bytes: download.bytes.byteLength,
    expectedBytes: expectation.expectedBytes,
    sha256: check.sha256,
    expectedSha256: expectation.expectedSha256,
    sha256Valid: check.sha256Checked ? true : undefined,
    verification: verificationMode(check),
    storagePersistent,
    downloadMs: download.downloadMs,
    hashMs,
    elapsedMs: nowMs() - started,
    telemetry: telemetry(started, 'network', {
      ...inheritedTelemetry,
      requestCache: fetchRequest.cache,
      downloadMs: download.downloadMs,
      hashMs: (inheritedTelemetry.hashMs ?? 0) + hashMs || undefined,
      cacheWriteMs,
      preallocatedDownload: download.preallocated,
    }),
  };
}

export interface Lc0ModelCacheClearResult {
  cleared: boolean;
  removedEntries: number;
}

/** Delete one cached model and its verification metadata. */
export async function clearLc0ModelCacheEntry(
  modelUrl: string,
  cacheName: string = DEFAULT_CACHE_NAME,
  metadataStore: Lc0ModelVerificationMetadataStore | undefined = browserMetadataStore(),
): Promise<boolean> {
  if (!cacheApiAvailable() || !(await caches.has(cacheName))) return false;
  const cache = await caches.open(cacheName);
  const removed = await cache.delete(new Request(modelUrl));
  await ignoreMetadataFailure(metadataStore ? () => metadataStore.delete(metadataKey(cacheName, modelUrl)) : undefined);
  return removed;
}

/** Delete the LC0 model Cache Storage bucket and matching IndexedDB metadata. */
export async function clearLc0ModelCache(
  cacheName: string = DEFAULT_CACHE_NAME,
  metadataStore: Lc0ModelVerificationMetadataStore | undefined = browserMetadataStore(),
): Promise<Lc0ModelCacheClearResult> {
  if (!cacheApiAvailable()) return { cleared: false, removedEntries: 0 };
  const has = await caches.has(cacheName);
  if (!has) {
    await ignoreMetadataFailure(metadataStore ? () => metadataStore.clear(cacheName) : undefined);
    return { cleared: false, removedEntries: 0 };
  }
  const cache = await caches.open(cacheName);
  const removedEntries = (await cache.keys()).length;
  const cleared = await caches.delete(cacheName);
  await ignoreMetadataFailure(metadataStore ? () => metadataStore.clear(cacheName) : undefined);
  return { cleared, removedEntries };
}

export function describeLc0ModelLoad(result: Lc0ModelLoadInfo): string {
  const mb = result.bytes === undefined ? '' : ` · ${(result.bytes / 1_000_000).toFixed(1)} MB`;
  const timing = ` · ${result.elapsedMs.toFixed(0)} ms`;
  if (result.cacheStatus === 'disabled') return `disabled${timing}`;
  if (result.cacheStatus === 'unavailable') return `unavailable${timing}`;
  if (result.cacheStatus === 'quota-limited') return `quota-limited${timing}`;
  const integrity =
    result.expectedSha256 === undefined
      ? ''
      : result.sha256Valid === true
        ? result.verification === 'metadata'
          ? ' · sha256 trusted'
          : ' · sha256 ok'
        : result.sha256Valid === false
          ? ' · sha256 BAD'
          : ' · sha256 unchecked';
  const revalidated = result.revalidated ? ' · revalidated' : '';
  return `${result.cacheStatus}${mb}${integrity}${revalidated}${timing}`;
}
