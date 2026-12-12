<script lang="ts">
import { onMount } from 'svelte';
import { showRouteControllerFailure } from '#lib/chunkLoadError.ts';
import BrowserCapabilities from '#lib/components/BrowserCapabilities.svelte';
import PhoneLargeNetPreference from '#lib/components/PhoneLargeNetPreference.svelte';
import RestoreNotice from '#lib/components/RestoreNotice.svelte';
import SiteHeader from '#lib/components/SiteHeader.svelte';
import SocialMeta from '#lib/components/SocialMeta.svelte';
import { afterNavigate } from '$app/navigation';

let mountedUrl: URL | null = null;
afterNavigate(({ to }) => {
  if (mountedUrl && to?.url.pathname === mountedUrl.pathname && to.url.search !== mountedUrl.search) location.reload();
});
const title = '0x88 Chess — analysis board';
const description =
  'Multi-engine chess analysis in your browser: compare Leela Chess Zero and Stockfish lines side by side, review games with accuracy scores, and explore openings from your own games.';
const devMode = typeof window !== 'undefined' && new URLSearchParams(window.location.search).has('dev');
onMount(() => {
  mountedUrl = new URL(location.href);
  let cleanup: () => void = () => undefined;
  let mounted = true;
  void import('../../../lc0/analysisBrowser')
    .then((module) => {
      if (!mounted) return;
      cleanup = module.mountAnalysisBrowser();
    })
    .catch((error) => {
      if (!mounted) return;
      console.error('[analysis] failed to load page controller', error);
      showRouteControllerFailure(document.getElementById('message'), error);
    });
  const multiPv = document.getElementById('multiPvInput') as HTMLInputElement | null;
  const dec = document.getElementById('multiPvDec');
  const inc = document.getElementById('multiPvInc');
  const clampPv = (v: number) => Math.min(10, Math.max(1, v));
  dec?.addEventListener('click', () => {
    if (multiPv) {
      multiPv.value = String(clampPv(Number(multiPv.value) - 1));
      multiPv.dispatchEvent(new Event('change', { bubbles: true }));
    }
  });
  inc?.addEventListener('click', () => {
    if (multiPv) {
      multiPv.value = String(clampPv(Number(multiPv.value) + 1));
      multiPv.dispatchEvent(new Event('change', { bubbles: true }));
    }
  });
  return () => {
    mounted = false;
    cleanup();
  };
});
</script>

<svelte:head>
  <title>{title}</title>
  <meta name="description" content={description} />
  <SocialMeta {title} {description} path="/app/analysis/" />
</svelte:head>

<SiteHeader pageTitle="Analysis" />
<main id="main" class="app-main analysis-workspace">
  <div class="board-column">
  <section class="panel board-panel" aria-label="Board">
    <div class="board-readout">
      <button id="evalSourceButton" class="eval-chip" type="button" aria-haspopup="menu" aria-expanded="false" aria-controls="evalSourceMenu" data-switchable="false"><span class="eval-prefix">Eval:</span><span id="evalSource" class="eval-source" aria-hidden="true">Preparing…</span><span id="evalScore" class="eval-score">—</span><span id="evalSpreadLabel" class="eval-spread-label" hidden></span><svg class="eval-caret" viewBox="0 0 16 16" aria-hidden="true"><path d="m4 6 4 4 4-4"/></svg></button>
      <span id="evalTurn" class="eval-turn" data-turn="w">White to move</span>
      <div id="evalSourceMenu" class="eval-menu" role="menu" aria-label="Engine shown on the eval bar" hidden></div>
    </div>
    <div class="board-wrap">
      <button class="evalbar" type="button" popovertarget="evalCompareDetails" aria-haspopup="dialog" aria-label="Evaluation from White’s view. Open engine evaluations"><span class="white" id="evalWhite"></span><span class="mid"></span><span class="eval-end w" aria-hidden="true">W</span><span class="eval-end b" aria-hidden="true">B</span><span id="evalSpread" class="eval-spread" hidden></span><span id="evalTicks" class="eval-ticks"></span></button>
      <div class="board-shell">
        <div id="ground"></div>
        <div id="keyboardBoard"></div>
      </div>
      <p id="boardInstructions" class="sr-only">Arrow keys explore squares. Enter or Space selects a piece, then a legal destination. Escape cancels selection. Tab leaves the board.</p>
      <p id="boardAnnouncement" class="sr-only" aria-live="polite"></p>
    </div>
    <div id="evalCompareDetails" class="eval-details" popover="auto" role="dialog" aria-labelledby="evalDetailsTitle" aria-describedby="evalDetailsSummary">
      <header><h2 id="evalDetailsTitle">Engine evaluations</h2>
        <button type="button" class="tool-button" popovertarget="evalCompareDetails" popovertargetaction="hide" aria-label="Close engine evaluations">×</button>
      </header>
      <p id="evalDetailsSummary" class="small"></p><div id="evalDetailList"></div>
    </div>
    <div class="board-toolbar">
    <div class="nav" aria-label="Move navigation">
      <button id="navStart" type="button" title="Start (Up)" aria-label="Go to first move"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 5v14M18 5l-8 7 8 7" /></svg></button>
      <button id="navBack" type="button" title="Back (Left)" aria-label="Go back one move"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m15 5-8 7 8 7" /></svg></button>
      <button id="navForward" type="button" title="Forward (Right)" aria-label="Go forward one move"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9 5 8 7-8 7" /></svg></button>
      <button id="navEnd" type="button" title="End (Down)" aria-label="Go to last move"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18 5v14M6 5l8 7-8 7" /></svg></button>
    </div>
    <button id="emptyLoadGame" class="tool-button empty-load-game" type="button" aria-controls="positionTools" aria-expanded="false" title="Load a game (PGN or FEN)" aria-label="Load a game (PGN or FEN)">Load</button>
    <div id="boardToolDisclosure" class="board-tool-disclosure">
    <button id="boardToolsButton" class="tool-button board-tools-trigger" type="button" aria-label="Board tools" title="Board tools" aria-controls="boardTools" aria-expanded="false">•••</button>
    <div id="boardTools" class="board-tools" role="group" aria-label="Board tools">
      <button id="flip" class="tool-button icon-only" type="button" title="Flip board" aria-label="Flip board"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 20V4m-4 4 4-4 4 4m4-4v16m-4-4 4 4 4-4" /></svg><span class="mobile-tool-label">Flip board</span></button>
      <div id="copyTools" class="copy-tools">
      <button id="copyMenuButton" class="tool-button" type="button" aria-label="Copy position or game" aria-expanded="false" aria-controls="copyMenu"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5H4v12h4"/></svg>Copy<svg class="copy-caret" viewBox="0 0 16 16" aria-hidden="true"><path d="m4 6 4 4 4-4"/></svg></button>
      <div id="copyMenu" class="copy-menu" role="group" aria-label="Copy position or game" hidden>
      <button id="quickCopyFen" class="tool-button copy-button" type="button" title="Copy this position's FEN" aria-label="Copy FEN"><svg class="copy-icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/></svg><svg class="copied-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 5 5 9-10"/></svg><span class="tool-label">FEN</span></button>
      <button id="quickCopyPgn" class="tool-button copy-button" type="button" title="Copy the game as PGN" aria-label="Copy PGN"><svg class="copy-icon" viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/></svg><svg class="copied-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 5 5 9-10"/></svg><span class="tool-label">PGN</span></button>
      <button id="copyLink" class="tool-button copy-button copy-link" type="button" title="Copy a link to this position (FEN only)" aria-label="Copy link"><svg class="copy-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m10 13 4-4m-5 7-1 1a4 4 0 0 1-6-6l4-4a4 4 0 0 1 6 0m0 1 1-1a4 4 0 0 1 6 6l-4 4a4 4 0 0 1-6 0"/></svg><svg class="copied-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 5 5 9-10"/></svg><span class="tool-label">Copy link</span></button>
      </div>
      </div>
      <button id="playFromHere" class="tool-button" type="button" title="Continue this position against Maia3 or an engine" aria-describedby="playFromHereReason">Play from here</button>
      <button id="openPosition" class="tool-button position-toggle" type="button" aria-label="Load a game or position" aria-controls="positionTools" aria-expanded="false" title="Load a game or position (PGN or FEN)"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 4v11m-4-4 4 4 4-4M5 19h14"/></svg><span class="tool-label">Load</span></button>
    </div>
    </div>
    </div>
    <p id="playFromHereReason" class="small" hidden></p>
    <details id="positionTools" class="position-tools">
      <summary hidden>Position input &amp; export</summary>
      <div class="position-tools-body">
        <div id="positionShareFallback" class="field" hidden><label for="positionShareUrl">Position link (FEN only)</label><input id="positionShareUrl" type="text" readonly /></div>
        <div class="row fen-row">
          <div class="field"><label for="fenInput">FEN</label>
            <input id="fenInput" type="text" spellcheck="false" autocomplete="off" placeholder="Paste a FEN" /></div>
          <button id="loadFen" type="button">Load FEN</button>
          <button id="copyFen" type="button">Copy FEN</button>
          <button id="reset" type="button">Reset</button>
        </div>
        <div class="pgn-heading"><label for="pgnInput">PGN</label><small>Variations supported</small></div>
        <textarea id="pgnInput" spellcheck="false" placeholder="Paste a PGN"></textarea>
        <div class="row pgn-actions">
          <button id="loadPgn" type="button">Load PGN</button>
          <button id="copyPgn" type="button">Copy PGN</button>
        </div>
      </div>
    </details>
  </section>
  </div>
  <section class="panel app-sidebar" aria-label="Analysis">
    <RestoreNotice area="analysis" />
    <header class="analysis-overview">
      <div class="position-status">
        <span id="analysisStatus" class="analysis-status" data-state="loading" role="status">Loading…</span>
        <button id="analyze" class="primary run-action" type="button" disabled><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg><span id="analyzeLabel">Analyze</span></button>
        <button id="stop" class="primary run-action stop-action" type="button" disabled><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="1"/></svg>Stop<span id="stopProgress" class="stop-progress"></span></button>
      </div>
      <div class="analyze-actions">
        <button id="manageEngines" class="manage-engines" type="button" aria-label="Manage engines" title="Manage engines: models, search budget, arrows" aria-haspopup="dialog" aria-controls="engineManager"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/></svg><span class="manage-label">Engines</span><span id="engineCount" class="engine-count">2</span></button>
        <button id="addEngine" class="add-engine-inline" type="button"><span class="add-engine-plus" aria-hidden="true">+</span><span class="add-engine-text"><strong>Add engine</strong><small id="addEngineHint">more available</small></span></button>
      </div>
    </header>
    <div id="message" aria-live="polite">Loading model…</div>
    <button id="restorePreviousAnalysis" type="button" hidden>Restore previous analysis</button>
    <p id="autosaveNotice" class="small" role="status" aria-live="polite"></p>
    <div id="pgnImportNotice" role="status" aria-live="polite"></div>
    <div class="runtime-warnings">
      <div id="runtimeWarning" class="runtime-warning" role="status" aria-live="polite" hidden></div>
      <div id="deviceLossWarning" class="runtime-warning" role="status" aria-live="polite" hidden></div>
      <div id="bigNetCpuWarning" class="runtime-warning" role="status" aria-live="polite" hidden></div>
    </div>
    <div id="downloadProgress" class="model-load-progress" hidden></div>
    <div id="analysisSearchProgress" class="search-progress-grid" hidden></div>
    <div id="analysisContent" class="analysis-content" data-view="moves">
    <div class="workbench-tabs" role="tablist" aria-label="Analysis views">
      <button id="movesTab" type="button" role="tab" aria-selected="true" aria-controls="historyPanel" data-view="moves">Moves</button>
      <button id="enginesTab" type="button" role="tab" aria-selected="false" aria-controls="enginesPanel" tabindex="-1" data-view="engines">Engines<span id="enginesTabCount" class="engine-count">2</span></button>
      <button id="reviewTab" type="button" role="tab" aria-selected="false" aria-controls="reviewPanel" tabindex="-1" data-view="review">Review</button>
      <button id="comparisonTab" type="button" role="tab" aria-selected="false" aria-controls="comparisonSection" tabindex="-1" data-view="comparison">Compare</button>
      <button id="humanTab" type="button" role="tab" aria-selected="false" aria-controls="humanPanel" tabindex="-1" data-view="human" title="What rated humans play here (Maia3)">Human<span class="tab-badge">Maia3</span></button>
    </div>
    <!-- DOM order keeps the mobile active panel after its tab; desktop CSS retains engine-first layout. -->
    <div id="enginesPanel" class="engine-strip" role="tabpanel" aria-labelledby="enginesTab" tabindex="-1">
      <div id="comparisonInsight" class="comparison-insight" aria-label="Engine comparison insight" hidden></div>
      <!-- Scrollable results must be reachable without a pointer. -->
      <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
      <div id="engineSummaries" class="engine-summaries" tabindex="0" role="region" aria-label="Engines and their best lines; scroll for more engines"></div>
      <div id="engineLegend" class="legend" hidden></div>
    </div>
    <div id="historyPanel" class="history-panel" role="tabpanel" aria-labelledby="movesTab" tabindex="0">
      <p id="openingName" class="opening-name" hidden></p>
      <div id="movelist" class="movelist move-panel" aria-label="Move history"></div>
      <details id="openingExplorer" class="opening-explorer">
        <summary>Opening explorer <span>Local PGN collections</span></summary>
        <div class="explorer-body">
          <div class="collection-toolbar">
            <div class="field"><label for="pgnDbSelect">Collection to explore</label><select id="pgnDbSelect"><option value="">New collection</option></select></div>
            <details id="collectionMenu" class="collection-menu"><summary>Collection actions</summary>
              <div class="collection-actions" role="group" aria-label="Collection actions">
                <button id="loadPgnDb" type="button">Load selected collection</button>
                <button id="newPgnCollection" type="button">New collection</button>
                <button id="renamePgnDb" type="button">Rename collection…</button>
                <button id="duplicatePgnDb" type="button">Duplicate collection</button>
                <button id="exportPgnDbCollection" type="button">Download selected PGN</button>
                <button id="exportPgnDbSelected" type="button">Back up selected collection (JSON)</button>
                <button id="exportPgnDb" type="button">Back up all collections (JSON)</button>
                <button id="importPgnDb" type="button">Restore JSON backup</button>
                <button id="deletePgnDb" type="button">Delete selected collection…</button>
              </div>
            </details>
          </div>
          <div class="field collection-name"><label for="pgnDbName">Collection name</label><input id="pgnDbName" type="text" maxlength="80" autocomplete="off" placeholder="My games" /><button id="confirmPgnDbName" type="button" hidden>Save collection name</button></div>
          <p id="pgnDbInfo" class="small" role="status">Checking local storage…</p>
          <p id="openingSummary" class="small">Import a PGN batch to explore it from the board position.</p>
          <table id="opening" class="opening"><thead><tr><th scope="col">Move</th><th scope="col" class="num">Games</th><th scope="col">Results</th></tr></thead><tbody></tbody></table>
          <details id="openingComparison" class="explorer-comparison"><summary>Compare with predictions</summary>
            <div class="row"><label for="explorerRating">Maia3 rating</label><select id="explorerRating"><option>1100</option><option>1300</option><option selected>1500</option><option>1700</option><option>1900</option><option>2200</option></select></div>
            <p class="small">Observed frequency is from this collection. Maia3 predicts human moves, not the best move. Engine recommendations use the current analysis.</p>
            <p id="explorerComparisonInfo" class="small">Load Maia3 in the Human tab to add model probabilities.</p>
            <div id="explorerComparisonRows"></div>
          </details>
          <details id="collectionImport" class="collection-import"><summary>Import PGN</summary>
            <p class="small">Paste games or choose a .pgn file. Up to 200 games, 1 MiB per batch and 32 KiB per game. Nothing is uploaded.</p>
            <label for="importGamesFile">PGN file</label><input id="importGamesFile" type="file" accept=".pgn,application/x-chess-pgn,text/plain" />
            <label for="importGamesInput">PGN batch</label><textarea id="importGamesInput" spellcheck="false" placeholder="Paste PGN games, including their headers"></textarea>
            <div class="row"><button id="savePgnDb" type="button">Import and save</button><button id="importGames" type="button">Explore without saving</button><button id="downloadPgn" type="button">Download PGN</button></div>
          </details>
          <progress id="importProgress" aria-label="PGN import progress" hidden></progress>
          <p id="importInfo" class="small" role="status"></p>
          <p class="explorer-note small">Games are counted once per mainline position, using the first continuation if it repeats. Results show White / draw / Black / unknown. Collections stay in this browser; back them up before clearing site data.</p>
          <input id="importPgnDbFile" type="file" accept="application/json,.json" hidden />
          <div hidden><button id="searchPgnDbPosition" type="button">Search position</button><div id="pgnDbList"></div><div id="pgnDbSearchResults"></div></div>
        </div>
      </details>
    </div>
    <div id="reviewPanel" class="review-panel" role="tabpanel" aria-labelledby="reviewTab" tabindex="0">
      <section id="retryEntry" class="retry-area" aria-labelledby="retryTitle" hidden>
        <h2 id="retryTitle">Retry your mistakes</h2>
        <p class="review-hint">Try up to five positions without engine advice. Your game stays unchanged.</p>
        <div class="retry-start"><div class="field"><label for="retrySide">Which side did you play?</label><select id="retrySide"><option value="">Choose a side</option><option value="w">White</option><option value="b">Black</option></select></div><button id="retryStart" type="button">Retry mistakes</button></div>
        <p id="retryEntryStatus" class="review-hint" role="status"></p>
      </section>
      <section id="retryActive" class="retry-area" aria-labelledby="retryActiveTitle" hidden>
        <div class="retry-heading"><h2 id="retryActiveTitle">Retry your mistakes</h2><button id="retryExit" type="button">Return to review</button></div>
        <p id="retryCounts" class="retry-counts"></p>
        <p id="retryStatus" class="retry-status" role="status"></p>
        <p id="retrySolution" class="retry-solution"></p>
        <div class="review-actions"><button id="retrySkip" type="button">Skip</button><button id="retryReveal" type="button">Reveal</button><button id="retryNext" class="primary" type="button" hidden>Next position</button></div>
        <div id="retryHuman" class="retry-human" hidden><label for="retryRating">Human rating</label><select id="retryRating"><option>1100</option><option>1300</option><option selected>1500</option><option>1700</option><option>1900</option><option>2200</option></select><button id="retryHumanShow" type="button">Show human likelihood</button><p id="retryHumanStatus" class="review-hint" role="status"></p></div>
        <details class="review-explanation"><summary>How alternatives are checked</summary><p>The review’s best move is accepted immediately. Other moves are checked locally by the same reviewer at the review depth, comparing both resulting positions. A move is accepted if its estimated score is within 2 percentage points of the best move, from your side’s perspective. Shallow checks can be uncertain. Human likelihood does not determine correctness.</p></details>
      </section>
      <div id="reviewStandard">
      <div class="review-settings">
        <div class="field"><label for="reviewEngine">Reviewer</label><select id="reviewEngine"><option value="sf:lite">Stockfish Lite</option></select></div>
        <div class="field"><label for="reviewDepth">Depth per position</label><select id="reviewDepth"><option value="8">8 · Quick</option><option value="12" selected>12 · Standard</option><option value="16">16 · Deeper</option></select></div>
      </div>
      <div class="review-actions">
        <button id="reviewGame" class="primary" type="button">Review game</button>
        <button id="reviewStop" type="button" disabled>Cancel review</button>
      </div>
      <p id="reviewStatus" class="review-status" role="status">Load a PGN or play moves, then review the mainline. Choose a CPU reviewer here; add other engines in Engines.</p>
      <progress id="reviewProgress" aria-label="Game review progress" hidden></progress>
      <div id="reviewResults" hidden>
        <p class="review-metric-label">Approximate accuracy</p>
        <div id="reviewSummary" hidden></div>
        <details class="review-explanation"><summary>How this review is measured</summary><p>Accuracy is a simple mean of move scores from estimated winning-chance loss, excluding forced moves. It is not a calibrated result prediction or the same game score as Lichess or Chess.com. Inaccuracies lose at least 5 percentage points, mistakes 10, and blunders 20. Shallow searches can change these labels.</p></details>
        <p class="review-metric-label review-graph-heading">White advantage <span id="reviewGraphSource"></span></p>
        <div id="reviewChart" class="review-chart" role="slider" tabindex="0" aria-label="Game evaluation graph" aria-describedby="reviewGraphHint" aria-valuemin="0" aria-valuemax="1" aria-valuenow="0" hidden></div>
        <p id="reviewSelection" class="review-selection"></p>
        <p id="reviewGraphHint" class="review-hint">Click the graph or use arrow keys to explore. Home and End jump to either end.</p>
      </div>
      <div id="reviewMoments" hidden>
        <div class="review-moments-heading"><h2 id="reviewMomentsTitle">Key moments</h2><nav id="reviewMomentNav" aria-label="Key moments"><button id="reviewPrevious" type="button" aria-label="Previous key moment" disabled>Previous</button><button id="reviewNext" type="button" aria-label="Next key moment" disabled>Next</button></nav></div>
        <p id="reviewMomentsEmpty" class="review-hint" hidden>No inaccuracies, mistakes or blunders found at this depth.</p>
        <ol id="reviewCritical" class="review-critical" aria-label="Largest losses, ranked by size" hidden></ol>
      </div>
      <div id="reviewExportArea" hidden>
        <div class="review-exports"><button id="reviewCopyPgn" type="button" hidden>Copy reviewed PGN</button><button id="reviewDownloadPgn" type="button" hidden>Download PGN</button></div>
        <p class="review-hint">Exports the reviewed mainline with engine evals and error NAGs. Variations and existing notes are not included.</p>
      </div>
        <section id="criticalMomentsArea" class="critical-moments-area" aria-labelledby="criticalMomentsTitle" hidden>
          <h2 id="criticalMomentsTitle">Compare critical moments</h2>
          <p id="criticalStatus" class="review-hint" role="status"></p>
          <div class="review-actions">
            <button id="criticalCompare" type="button">Compare critical moments</button>
            <button id="criticalCancel" type="button" hidden>Cancel comparison</button>
          </div>
          <div id="criticalConsent" class="critical-consent" hidden>
            <h3>Allow extra engine work?</h3>
            <label class="critical-maia-option"><input id="criticalMaia" type="checkbox" /> Include Maia3 human-move probabilities</label>
            <div class="field"><label for="criticalRating">Maia rating for both players</label><select id="criticalRating"><option value="600">600</option><option value="1100">1100</option><option value="1500" selected>1500</option><option value="1900">1900</option><option value="2200">2200</option><option value="2600">2600</option></select></div>
            <p id="criticalConsentText"></p>
            <div class="review-actions"><button id="criticalStart" type="button">Allow and compare</button><button id="criticalDecline" type="button">Not now</button></div>
          </div>
          <div id="criticalEngineProgress" class="critical-engine-progress"></div>
          <p id="criticalSource" class="review-hint"></p>
          <p class="review-hint">Engine evaluations favor White when positive. Lc0 converts its expected score to pawns; that scale differs from Stockfish’s evaluation. Different top moves do not by themselves establish an error. Maia predicts human choices, not accuracy.</p>
          <div id="criticalReport"></div>
        </section>
      </div>
    </div>
    <div id="comparisonSection" class="section-block comparison-panel" role="tabpanel" aria-labelledby="comparisonTab" tabindex="0">
      <h2 class="sr-only">Comparison</h2>
      <div id="engineConsensus" class="compare-summary">No analysis yet.</div>
      <p class="compare-help">Agreement means the same recommended move. Eval spread is the gap between highest and lowest evaluations, in pawns from White’s perspective. A ✓ marks the most-supported move.</p>
      <table id="engineCompare" class="engine-compare"><thead><tr><th scope="col">Engine</th><th scope="col">Best</th><th scope="col">White’s eval</th><th scope="col" id="deltaBaseline">Δ</th></tr></thead><tbody></tbody></table>
    </div>
    <div id="humanPanel" class="section-block human-panel" role="tabpanel" aria-labelledby="humanTab" tabindex="0">
      <h2 class="sr-only">Human moves (Maia3)</h2>
      <p class="human-intro">What players at each rating actually choose here, from the Maia3 human-move model. Runs locally after a one-time download.</p>
      <div class="row">
        <button id="maia3Enable" type="button">Load Maia3 (~28MB, cached)</button>
        <span id="maia3PanelStatus" class="small"></span>
      </div>
      <div id="maia3Grid" class="maia3-grid" hidden></div>
      <div id="maia3Caption" class="small" hidden>What rated humans actually play here (Maia3 move predictions; score = expected points for White in a human game at that rating, not an engine eval). ✓ = matches the current best engine move.</div>
    </div>
    </div>
    <dialog id="pvPreview" class="pv-preview engine-manager" aria-labelledby="pvPreviewTitle" aria-describedby="pvPreviewNote">
      <header class="manager-heading"><h2 id="pvPreviewTitle">Engine line</h2><button id="closePvPreview" type="button" aria-label="Close line preview">✕</button></header>
      <p id="pvPreviewDetail" class="small"></p>
      <div id="pvComparison" class="pv-comparison" role="group" aria-label="Compare moves" hidden>
        <button type="button" id="pvPlayed" aria-pressed="true">Played</button>
        <button type="button" id="pvBetter" aria-pressed="false">Better</button>
      </div>
      <div class="pv-board-shell" aria-hidden="true"><div id="pvPreviewBoard"></div></div>
      <p id="pvPreviewPosition" class="pv-position" role="status"></p>
      <div class="pv-navigation" aria-label="Line preview navigation">
        <button id="pvStart" type="button" aria-label="Preview starting position" title="Start (Home)">Start</button>
        <button id="pvBack" type="button" aria-label="Preview previous move" title="Previous (Left)">Previous</button>
        <button id="pvForward" type="button" aria-label="Preview next move" title="Next (Right)">Next</button>
        <button id="pvEnd" type="button" aria-label="Preview last move" title="End (End)">End</button>
      </div>
      <div id="pvPreviewMoves" class="pv-preview-moves" role="group" aria-label="Preview a position in the line"></div>
      <p id="pvPreviewNote" class="small"></p>
      <div id="pvInsertActions" class="row pv-insert-actions"><button id="pvInsertHere" type="button">Insert to here</button><button id="pvInsertLine" class="primary" type="button">Insert line</button></div>
    </dialog>
    <dialog id="engineManager" class="engine-manager" aria-labelledby="engineManagerTitle">
      <header class="manager-heading"><h2 id="engineManagerTitle">Manage engines</h2><button id="closeEngineManager" type="button" aria-label="Close engine settings">✕</button></header>
      <div id="engineSetup" class="engine-setup">
      <p id="engineSetupSummary">Lc0 · Small</p>
      <p class="small">Compare engines on the same position. Set each engine's model and search budget below.</p>
      <div class="analyze-controls">
        <label class="toggle" for="autoAnalyze" title="Analyze automatically after the position changes">
          <input type="checkbox" id="autoAnalyze" checked />
          <span class="toggle-track"><span class="toggle-thumb"></span></span>
          <span class="toggle-label">Auto analysis</span>
        </label>
        <div class="stepper">
          <button id="multiPvDec" type="button" class="stepper-btn" aria-label="Decrease lines">&minus;</button>
          <label class="stepper-field" for="multiPvInput">
            <span class="stepper-label">Lines</span>
            <input id="multiPvInput" type="number" min="1" max="10" step="1" value="3" />
          </label>
          <button id="multiPvInc" type="button" class="stepper-btn" aria-label="Increase lines">+</button>
        </div>
      </div>
      <label class="arrow-preference" for="showAllLineArrows"><input id="showAllLineArrows" type="checkbox" /> <span>Show arrows for all lines<small>Solid = best move (#1); faint = alternatives (#2+). Colours match engine rows. Hover or focus a line to isolate its arrow.</small></span></label>
      <div id="engineList" class="engine-list">
        <div class="engine-list-loading">Preparing engine controls…</div>
      </div>
      <PhoneLargeNetPreference />
      <div class="row add-engine-row">
        <button id="addEngineInManager" type="button">+ Add engine</button>
      </div>
      <details class="advanced-settings saved-setups">
        <summary>Saved engine setups</summary>
        <p class="small">Keep named engine choices and search budgets on this device. Selecting a setup loads it.</p>
        <div class="field"><label for="engineProfileSelect">Load setup</label>
          <select id="engineProfileSelect"><option value="">manual / default</option></select></div>
      <div class="row profile-row">
        <div class="field"><label for="engineProfileName">Setup name</label>
          <input id="engineProfileName" type="text" spellcheck="false" autocomplete="off" placeholder="My comparison setup" /></div>
        <button id="saveEngineProfile" type="button">Save setup</button>
        <button id="deleteEngineProfile" type="button">Delete setup</button>
        <button id="exportEngineProfiles" type="button">Export setups</button>
        <button id="importEngineProfiles" type="button">Import setups</button>
        <input id="importEngineProfilesFile" type="file" accept="application/json,.json" style="display:none" />
      </div>
      <div id="engineProfileSummary" class="profile-summary small">Manual engine setup.</div>
      <p id="engineProfileFeedback" class="small" role="status"></p>
      </details>
    {#if devMode}
    <details class="advanced-settings">
      <summary>Developer engine settings</summary>
      <div class="row">
        <div class="field"><label for="lc0RuntimeSelect">LC0 backend</label>
          <select id="lc0RuntimeSelect"><option value="onnx">ORT ONNX</option></select></div>
      </div>
      <details class="runtime-details"><summary>Engine runtime details</summary>
        <dl class="status-inline">
          <div><dt>Backend</dt><dd id="backend">—</dd></div>
          <div><dt>LC0 audit</dt><dd id="runtimeAudit">—</dd></div>
        </dl>
        <div id="recklessRuntimeInfo" class="small">Reckless: detecting runtime…</div>
      </details>
    </details>
    {:else}
    <!-- Hidden but in DOM so analysisBrowser.ts can find them when dev mode is off -->
    <div hidden>
      <select id="lc0RuntimeSelect"><option value="onnx">ORT ONNX</option></select>
      <span id="backend"></span>
      <span id="runtimeAudit"></span>
      <div id="recklessRuntimeInfo"></div>
    </div>
    {/if}
      <div class="capabilities-slot"><BrowserCapabilities /></div>
      </div>
    </dialog>
    <!-- Online history import remains parked; local PGN import is in Moves. -->
    <details class="section-block" hidden>
      <summary>Opening explorer</summary>
      <div class="row">
        <div class="field"><label for="importSite">Site</label>
          <select id="importSite"><option value="lichess">Lichess</option><option value="chesscom">Chess.com</option></select></div>
        <div class="field" style="flex:1 1 120px"><label for="importUser">Username</label>
          <input id="importUser" type="text" spellcheck="false" autocomplete="off" placeholder="your username" /></div>
        <div class="field"><label for="importMax">Max</label>
          <input id="importMax" type="number" min="1" max="300" step="1" value="40" /></div>
        <div class="field"><label for="importColor">Color</label>
          <select id="importColor"><option value="">both</option><option value="white">white</option><option value="black">black</option></select></div>
        <button id="fetchGames" type="button">Fetch games</button>
      </div>
    </details>
  </section>
</main>

<style>
  .analysis-workspace{
    --muted:color-mix(in srgb, var(--ink) 78%, var(--panel));
    --muted-2:var(--muted); --text-soft:var(--muted);
    --border-input:color-mix(in srgb, var(--ink) 52%, var(--panel));
    --border-input-hover:var(--border-input);
    --engine-color:var(--accent); /* overridden inline per engine row */
    --engine-chip-color:var(--engine-color); /* darker Analysis-only avatar fills are set inline */
    --analysis-header-height:64px; /* measured locally by the page controller */
    --selection-bg:color-mix(in srgb, var(--ink) 12%, var(--panel-inset));
    --result-highlight:color-mix(in srgb, var(--ink) 13%, var(--panel));
    --board-size:min(704px, max(280px, calc(100svh - 200px)), calc(100vw - 450px));
    /* Pay for the new rail gutter in column width, not the board's height. */
    grid-template-columns:calc(var(--board-size) + 78px) minmax(0, 470px); gap:16px; align-items:start;
    max-width:1312px; padding:16px 24px 32px; font-size:14px; font-variant-numeric:tabular-nums;
  }
  /* Reserve the second toolbar row in narrower or shorter workspaces. */
  @media (max-width:1239px), (max-height:899px){
    .analysis-workspace{--board-size:min(704px, max(280px, calc(100svh - 240px)), calc(100vw - 450px))}
  }
  .board-column{min-width:0}
  .board-panel{min-width:0; padding:8px; container-type:inline-size}
  .board-wrap{display:grid; grid-template-columns:56px 1fr; gap:6px; position:relative}
  .board-toolbar{display:flex; align-items:stretch; gap:12px; margin:8px 0 0 42px; height:40px}
  /* Desktop: the panel shares the board column's baseline (board + toolbar), so there is no dead block under it. */
  .analysis-workspace .app-sidebar{position:static; display:flex; flex-direction:column; min-width:0; height:calc(var(--board-size) + 98px); min-height:560px; max-height:none; overflow:hidden; container-type:inline-size}
  .analysis-workspace .app-sidebar>*{flex:0 0 auto}
  /* Compact headers and PVs fit four engines; expanded lines and larger sets may scroll. */
  .analysis-workspace .engine-strip{order:0; flex:0 1 auto; min-height:0}
  :global(.analysis-workspace .sr-only){position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden; clip-path:inset(50%); white-space:nowrap; border:0}
  .board-shell{position:relative; min-width:0}
  :global(.analysis-workspace #ground coords){font-size:12px; font-weight:700; opacity:1}
  :global(.analysis-workspace #keyboardBoard){position:absolute; inset:0; z-index:5; pointer-events:none}
  :global(.analysis-workspace .keyboard-row){display:contents}
  :global(.analysis-workspace .keyboard-square){position:absolute; width:12.5%; height:12.5%; padding:0; min-height:0; border:0; border-radius:0; background:transparent; pointer-events:none}
  :global(.analysis-workspace .keyboard-square:focus-visible){outline:3px solid #fff; outline-offset:-4px; box-shadow:inset 0 0 0 6px #225ca0; background:#fff2}
  .analysis-workspace .section-block>summary{font:650 13px/1.3 var(--sans); letter-spacing:0; text-transform:none; color:var(--ink)}
  .analysis-workspace .section-block>summary::before{font-size:12px}
  .board-tools{display:flex; align-items:stretch; gap:6px; flex:0 0 auto}
  .board-tools:global([hidden]){display:none}
  .board-tool-disclosure{display:contents}
  .tool-button.board-tools-trigger, .mobile-tool-label, .tool-button.empty-load-game{display:none}
  .tool-button{display:inline-flex; align-items:center; justify-content:center; gap:6px; height:100%; min-height:0; padding:0 11px; border-radius:7px; border:1px solid var(--border-input); background:transparent; color:var(--ink); font:600 13px var(--sans); white-space:nowrap}
  .tool-button:hover:not(:disabled){background:var(--panel-2); color:var(--ink)}
  .tool-button.icon-only{width:40px; padding:0}
  .copy-tools{position:relative; display:flex}
  .copy-tools>.tool-button{width:100%}
  .copy-caret{width:12px!important; flex-basis:12px!important}
  .copy-menu{position:absolute; bottom:calc(100% + 6px); left:0; z-index:20; width:180px; padding:5px; border:1px solid var(--border-input); border-radius:8px; background:var(--panel); box-shadow:0 8px 24px #0003}
  .copy-menu:not([hidden]){display:grid; gap:2px}
  .copy-menu .copy-button{justify-content:flex-start; width:100%; min-height:44px; height:auto; padding:8px 10px; border-color:transparent}
  .copy-button{min-width:72px}
  .copy-button .copied-icon{display:none}
  .copy-button:global([data-copied=true]){border-color:var(--accent); color:var(--accent-soft-text)}
  .copy-button:global([data-copied=true]) .copy-icon{display:none}
  .copy-button:global([data-copied=true]) .copied-icon{display:block}
  .position-toggle:global([aria-expanded=true]){border-color:var(--accent)}
  .tool-button svg, .analysis-overview svg{width:16px; height:16px; flex:0 0 16px; fill:none; stroke:currentColor; stroke-width:1.9; stroke-linecap:round; stroke-linejoin:round}
  .nav svg{width:20px; height:20px; fill:none; stroke:currentColor; stroke-width:2.3; stroke-linecap:round; stroke-linejoin:round}
  .analysis-workspace :global(button:focus-visible), .analysis-workspace :global(summary:focus-visible), .analysis-workspace :global(select:focus-visible), .analysis-workspace :global(input:focus-visible){outline:2px solid var(--accent); outline-offset:2px}
  .analysis-workspace .app-sidebar>.analysis-content{display:flex; flex-direction:column; flex:1 1 auto; min-width:0; min-height:0}
  .engine-manager{width:min(600px, calc(100vw - 24px)); max-height:85dvh; padding:20px; color:var(--ink); background:var(--panel); border:1px solid var(--border-input); border-radius:12px; box-shadow:0 20px 80px #0008}
  .engine-manager::backdrop{background:#0009}
  .pv-preview{width:min(440px, calc(100vw - 24px))}
  .pv-preview:has(.pv-comparison:not([hidden])){max-height:92dvh}
  .pv-comparison:not([hidden]){display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:6px; margin-top:12px}
  .pv-comparison button{min-height:40px; font-size:13px; padding:6px}
  .pv-comparison button[aria-pressed=true]{background:var(--selection-bg); border-color:var(--accent); font-weight:650}
  .pv-comparison:not([hidden]) + .pv-board-shell{width:min(100%, 310px, max(208px, 92dvh - 450px))}
  .pv-board-shell{width:min(100%, 310px); aspect-ratio:1; margin:12px auto; border-radius:4px; overflow:hidden}
  #pvPreviewBoard{position:relative; width:100%; height:100%}
  .pv-position{margin:10px 0; font-size:13px; color:var(--ink)}
  .pv-navigation{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:6px}
  .pv-navigation button{min-height:40px; padding:4px; font-size:13px}
  .pv-preview :global(button[aria-disabled=true]){opacity:.45; cursor:default}
  .pv-preview-moves{display:flex; flex-wrap:wrap; gap:4px; max-height:112px; overflow:auto; margin:12px 0; padding:2px}
  .pv-preview-moves :global(button){min-height:32px; padding:4px 8px; border-color:transparent; background:transparent; color:var(--ink); font-size:14px}
  .pv-preview-moves :global(button[aria-current]){background:var(--selection-bg); border-color:var(--accent); font-weight:650}
  .pv-insert-actions{justify-content:flex-end}
  .manager-heading{display:flex; align-items:center; justify-content:space-between; gap:12px}
  .manager-heading h2{font:650 20px var(--sans); color:var(--ink); text-transform:none; letter-spacing:0; margin:0}
  .engine-setup>p{margin:12px 0}
  .engine-setup>p:first-child{font-weight:650}
  .capabilities-slot{margin-top:16px}
  .capabilities-slot :global(.capabilities){margin:0}
  .arrow-preference{display:flex; align-items:flex-start; gap:8px; margin:0 0 16px; padding:12px; border:1px solid var(--rule); border-radius:8px; color:var(--ink); font-size:14px}
  .arrow-preference input{margin-top:4px; accent-color:var(--accent)}
  .arrow-preference small{display:block; margin-top:3px; font-size:13px; color:var(--muted)}
  :global(.engine-logo-frame){display:inline-grid; place-items:center; width:40px; height:28px; flex:0 0 40px; padding:2px; box-sizing:border-box; border-radius:5px; background:#ede8dd; box-shadow:inset 0 0 0 1px #0000001f; overflow:hidden}
  :global(.engine-logo-frame.wordmark){padding:3px; background:#fff}
  :global(.engine-logo-frame .engine-logo), :global(.engine-logo-frame .engine-logo-placeholder){display:block; width:100%; height:100%; border-radius:3px; object-fit:contain}
  :global(.engine-logo-initial){font:700 13px/1 var(--sans); color:#3b352b}
  :global(.analysis-workspace .engine-row){align-items:center}
  :global(.analysis-workspace .engine-row select), :global(.analysis-workspace .engine-row .row-strength){font-size:14px}
  :global(.analysis-workspace .engine-row .row-rm){min-height:36px}
  :global(.analysis-workspace .engine-row .row-unit){font-size:12px}
  :global(.analysis-workspace .engine-row .row-strength){flex-basis:76px; width:76px}
  .evalbar{
    --eval-pct:50%; --low:0%; --high:100%; --pos:50%; --tick-color:var(--muted);
    width:20px; margin-left:36px; padding:0; min-height:0; border:1px solid #8a8172; border-radius:3px;
    overflow:visible; background:#2b2722; position:relative; flex:0 0 auto; cursor:pointer;
    box-sizing:border-box; anchor-name:--eval-rail;
  }
  .evalbar:hover{background:#2b2722; border-color:#8a8172}
  .evalbar:focus-visible{outline:2px solid var(--accent); outline-offset:3px
  }
  .evalbar .white{
    position:absolute; left:0; right:0; bottom:0; height:var(--eval-pct);
    background:#f4f1e8; border-radius:inherit; transition:height .25s, width .25s;
  }
  .eval-spread{position:absolute; left:-8px; bottom:var(--low); width:5px; height:calc(var(--high) - var(--low)); box-sizing:border-box; color:var(--warn); border:solid currentColor; border-width:2px 0 2px 2px}
  .eval-spread-label{color:var(--warn); border-inline-start:1px solid var(--border-input); padding-inline-start:7px; margin-inline-start:1px; font:650 12px/20px var(--sans); white-space:nowrap}
  .eval-spread-label[hidden], .eval-spread[hidden]{display:none}
  .eval-end{display:none}
  .eval-ticks{position:absolute; inset:0; pointer-events:none; z-index:3}
  .eval-ticks :global(.eval-tick){position:absolute; left:-2px; right:0; bottom:var(--pos); height:3px; transform:translateY(50%); background:var(--tick-color); outline:.5px solid #746c60}
  .eval-ticks :global(.eval-engine-label){position:absolute; right:calc(100% + 12px); bottom:clamp(6px,var(--pos),calc(100% - 6px)); transform:translateY(50%); color:color-mix(in srgb,var(--tick-color) 65%,var(--ink)); font:650 10px/12px var(--mono); font-variant-numeric:slashed-zero}
  .eval-ticks :global(.eval-engine-label.selected){font-weight:800}
  .eval-ticks :global(.eval-chosen-mark){position:absolute; left:-3px; right:-1px; bottom:var(--pos); height:4px; transform:translateY(50%); background:var(--tick-color); outline:1px solid #746c60; z-index:4}
  .eval-ticks :global(.eval-chosen-mark)::before{content:''; position:absolute; right:100%; top:-3px; border:5px solid transparent; border-left-color:var(--tick-color); transform:translateX(2px)}
  .eval-details{--details-top:140px; --details-left:40px; position:fixed; inset: auto; top:50dvh; transform:translateY(-50%); left:min(var(--details-left,40px),calc(100vw - 330px)); margin:0; width:min(300px,calc(100vw - 24px)); max-height:min(480px,calc(100dvh - 16px)); padding:10px; overflow:hidden; background:var(--panel); color:var(--ink); border:1px solid var(--border-input); border-radius:9px; box-shadow:0 12px 44px #0006}
  .eval-details:popover-open{display:flex; flex-direction:column}
  .eval-details header{display:flex; flex-shrink:0; align-items:center; justify-content:space-between; gap:12px}
  #evalDetailList{min-height:0; overflow-y:auto; scrollbar-gutter:stable; scrollbar-color:var(--muted) var(--panel-inset)}
  #evalDetailList::-webkit-scrollbar{width:8px}
  #evalDetailList::-webkit-scrollbar-thumb{background:var(--muted); border-radius:4px}
  #evalDetailList::-webkit-scrollbar-track{background:var(--panel-inset)}
  .eval-details h2{margin:0; color:var(--ink); font:650 16px var(--sans); text-transform:none; letter-spacing:0}
  .eval-details header button{height:32px; width:32px; padding:0; font-size:22px}
  .eval-details p{flex-shrink:0; margin:8px 0}
  .eval-details :global(.eval-detail-row){display:grid; grid-template-columns:28px minmax(0,1fr) auto; gap:8px; align-items:center; padding:8px 0; border-bottom:1px solid var(--rule)}
  .eval-details :global(.eval-detail-row strong){display:block; overflow-wrap:anywhere; font:600 13px var(--sans)}
  .eval-details :global(.eval-detail-row small){display:block; margin-top:2px; color:var(--muted); font:400 12px/1.4 var(--sans)}
  .eval-details :global(.eval-detail-row>b){font:700 14px var(--mono)}
  .eval-details :global(.eval-detail-tag){display:grid; place-items:center; height:24px; border-radius:4px; background:var(--engine-color); color:#fff; font:700 10px var(--mono); font-variant-numeric:slashed-zero}
  .board-readout{position:relative; display:flex; align-items:center; justify-content:space-between; gap:8px; min-height:34px; padding:0 0 6px}
  .eval-turn{display:inline-flex; align-items:center; gap:6px; color:var(--muted); font:500 13px var(--sans); white-space:nowrap}
  .eval-turn::before{content:''; width:9px; height:9px; border:1px solid #999; border-radius:50%; background:#f4efe4}
  .eval-turn:global([data-turn=b])::before{background:#252522}
  /* Readable source switcher outside the fill; the bar itself stays flush to the board. */
  .eval-chip{display:inline-flex; align-items:center; gap:7px; min-height:28px; padding:0 8px; border:1px solid var(--border-input); border-radius:6px; background:var(--panel-inset); color:var(--ink); font:600 13px var(--sans)}
  .eval-chip:hover:not(:disabled){background:var(--panel-2); color:var(--ink); border-color:var(--accent)}
  .eval-prefix{color:var(--muted); font-weight:400}
  .eval-caret{width:12px; height:12px; fill:none; stroke:currentColor; stroke-width:2.2; stroke-linecap:round; stroke-linejoin:round}
  .eval-menu{position:absolute; left:0; top:100%; z-index:20; width:min(280px, 100%); padding:4px; border:1px solid var(--border-input); border-radius:9px; background:var(--panel); box-shadow:0 14px 40px #0008}
  .eval-menu[hidden]{display:none}
  :global(.eval-menu-title){margin:4px 8px 4px; font:600 13px var(--sans); color:var(--muted)}
  :global(.eval-menu-item){display:grid; grid-template-columns:22px minmax(0,1fr) auto; align-items:center; gap:9px; width:100%; min-height:38px; padding:0 9px; border:0; border-radius:6px; background:transparent; color:var(--ink); text-align:left; font:600 14px var(--sans)}
  :global(.eval-menu-item:hover:not(:disabled)), :global(.eval-menu-item:focus-visible){background:var(--panel-2); color:var(--ink)}
  :global(.eval-menu-item[aria-checked=true]){background:var(--result-highlight); }
  :global(.eval-menu-item:disabled){opacity:.5}
  :global(.eval-menu-name){overflow:hidden; text-overflow:ellipsis; white-space:nowrap}
  :global(.eval-menu-score){font:700 14px var(--mono); font-variant-numeric:tabular-nums}
  .eval-source{display:block; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font:600 13px/22px var(--sans)}
  .eval-source:global([data-short]:not([data-short='']))::before{content:attr(data-short); display:inline-grid; vertical-align:middle; place-items:center; width:22px; height:22px; margin-right:6px; border-radius:4px; background:var(--engine-color); color:#fff; font:700 10px var(--mono); font-variant-numeric:slashed-zero}
  .eval-score{color:var(--ink); font:750 14px/1 var(--mono); font-variant-numeric:tabular-nums; white-space:nowrap}
  .evalbar .mid{
    position:absolute; left:0; right:0; top:50%;
    height:1px; background:#a77a23;
  }
  .nav{display:flex; flex:1 1 auto; gap:6px; min-width:0}
  .nav button{
    flex:1 1 0; height:100%; min-height:0; min-width:0; padding:0; border-radius:7px;
    border:1px solid var(--border-input-hover); background:var(--panel-2);
    color:var(--ink); font-size:14px; cursor:pointer;
    display:flex; align-items:center; justify-content:center;
  }
  .nav button:hover:not(:disabled){border-color:var(--border-input-hover); background:var(--card); color:var(--ink)}
  /* Same frame in every state; disabled only dims the glyph. */
  .nav button:disabled{opacity:1; cursor:default; color:var(--ink)}
  .nav button:disabled svg{opacity:.3}
  .row{margin-top:10px}
  .engine-list{margin-top:0}
  .engine-list-loading{
    padding:8px 0; color:var(--muted); font-size:12px;
  }
  :global(.runtime-warning){
    margin-top:7px; padding:7px 9px; border:1px solid color-mix(in srgb, var(--warn) 45%, var(--rule));
    border-radius:6px; background:var(--warn-soft); color:var(--warn); font-size:12px; line-height:1.4;
  }
  .field{margin-top:10px}
  .position-tools{border:0; overflow:hidden}
  .position-tools[open]{margin-top:10px; border:1px solid var(--rule); border-radius:var(--radius-sm); background:var(--panel-inset)}
  .position-tools>summary{
    padding:11px 13px; cursor:pointer; list-style:none; user-select:none;
    font-size:13px; font-weight:650; color:var(--muted);
  }
  .position-tools>summary::-webkit-details-marker{display:none}
  .position-tools>summary::before{content:"+"; display:inline-block; width:14px; color:var(--accent); font-size:13px}
  .position-tools[open]>summary::before{content:"−"}
  .position-tools-body{padding:2px 13px 13px; border-top:1px solid var(--rule)}
  .fen-row .field{flex:1 1 100%; margin-top:10px}
  .pgn-heading{display:flex; justify-content:space-between; align-items:center; margin:14px 0 6px}
  .pgn-heading label{font-size:13px; color:var(--muted)}
  .pgn-heading small{color:var(--muted); font-size:12px}
  .pgn-actions{margin-top:8px}
  input[type=number]:not(.stepper-field input){width:80px}
  :global(.compare-summary){
    margin-top:0; padding:8px 10px; border:0;
    border-radius:var(--radius-sm);
    background:var(--accent-soft); font-size:14px; line-height:1.5; color:var(--ink);
  }
  :global(table.engine-compare){width:100%; border-collapse:collapse; font-size:14px; margin-top:8px}
  :global(table.engine-compare th), :global(table.engine-compare td){
    text-align:left; padding:6px 5px;
    border-bottom:1px solid var(--rule); vertical-align:middle;
  }
  :global(table.engine-compare thead th){color:var(--muted); font-weight:500; font-size:12px}
  :global(table.engine-compare tbody th){color:var(--ink); font-weight:550; font-size:13px}
  :global(.compare-move){font:650 14px var(--sans); padding:6px; min-height:36px; color:var(--ink); background:var(--panel-inset)}
  :global(table.engine-compare .mono){font-family:var(--mono); white-space:nowrap}
  :global(table.engine-compare tbody tr:hover){background:var(--accent-soft)}
  :global(.model-load-progress), :global(.search-progress-grid){
    margin-top:8px; padding:8px; border:1px solid var(--rule);
    border-radius:var(--radius-sm); background:var(--panel-inset);
  }
  :global(.model-load-progress progress), :global(.search-progress-grid progress){
    width:100%; height:9px; accent-color:var(--accent);
  }
  :global(.loading-progress-row), :global(.search-progress-row){display:grid; gap:3px; margin:4px 0}
  :global(.dl-label), :global(.search-progress-text){font-size:12px; font-variant-numeric:tabular-nums; color:var(--muted)}
  :global(.model-load-progress){min-width:0; overflow-wrap:anywhere}
  :global(.search-activity-row){
    min-width:0; min-height:20px; display:grid; grid-template-columns:7px minmax(0,1fr);
    align-items:center; gap:8px;
  }
  :global(.search-activity-mark){
    width:7px; height:7px; border-radius:1px; background:var(--accent);
    box-shadow:0 0 0 2px color-mix(in srgb, var(--accent) 16%, transparent);
  }
  :global(.search-activity-row .search-progress-text){
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  }
  .app-sidebar #message, .app-sidebar #pgnImportNotice{
    margin:6px 12px; padding:4px 8px; max-height:44px; overflow:auto;
    border:0; border-radius:var(--radius-sm);
    background:var(--panel-inset); color:var(--text-soft);
    font-size:12px; line-height:1.5; overflow-wrap:anywhere;
  }
  .app-sidebar #message:empty, .app-sidebar #pgnImportNotice:empty{display:none}
  .app-sidebar :global(#message[data-routine=true]){position:absolute; width:1px; height:1px; margin:-1px; padding:0; overflow:hidden; clip-path:inset(50%)}
  .app-sidebar :global(.model-load-progress){margin:6px 12px 0}
  /* Per-engine progress lives in the summary rows (meter + stats) and on the Stop button. */
  .app-sidebar #analysisSearchProgress{display:none}
  .analyze-controls{display:flex; justify-content:space-between; align-items:center; gap:8px; padding:10px 12px}
  .toggle{
    display:inline-flex; align-items:center; gap:6px; cursor:pointer; user-select:none;
  }
  .toggle input{position:absolute; opacity:0; width:0; height:0}
  .toggle-track{
    width:32px; height:18px; border-radius:99px; flex:0 0 auto;
    background:var(--border-input); border:1px solid var(--border-input);
    transition:background .15s, border-color .15s;
    display:inline-flex; align-items:center; padding:1px;
  }
  .toggle-thumb{
    width:12px; height:12px; border-radius:50%; background:#fff;
    transition:transform .15s; box-shadow:0 1px 2px rgba(0,0,0,.15);
    transform:translateX(0);
  }
  .toggle input:checked + .toggle-track{background:var(--accent); border-color:var(--accent)}
  .toggle input:checked + .toggle-track .toggle-thumb{transform:translateX(14px)}
  .toggle input:focus-visible + .toggle-track{box-shadow:var(--focus-ring)}
  .toggle-label{font-size:12px; color:var(--text-soft); font-weight:500}
  .stepper{
    display:inline-flex; align-items:center; gap:0;
    border:1px solid var(--border-input); border-radius:var(--radius-sm);
    background:var(--panel); overflow:hidden; height:36px;
  }
  .stepper-btn{
    flex:0 0 30px; height:100%; padding:0; border:none; border-radius:0;
    background:var(--panel-inset); color:var(--text-soft); font-size:17px; font-weight:600;
    cursor:pointer; transition:background .12s, color .12s;
    display:flex; align-items:center; justify-content:center;
  }
  .stepper-btn:hover:not(:disabled){background:var(--accent-soft); color:var(--accent-deep)}
  .stepper-field{
    display:flex; flex-direction:column; align-items:center; justify-content:center;
    padding:0 8px; min-width:44px; border-inline:1px solid var(--border-input);
    height:100%; background:var(--panel);
  }
  .stepper-label{font-size:12px; color:var(--muted); line-height:1; font-weight:500}
  .stepper-field input{
    width:28px; text-align:center; border:none; background:transparent;
    padding:0; font-family:var(--mono); font-size:14px; font-weight:700; color:var(--ink);
    appearance:textfield;
    -moz-appearance:textfield;
  }
  .stepper-field input::-webkit-inner-spin-button,
  .stepper-field input::-webkit-outer-spin-button{ -webkit-appearance:none; margin:0 }
  .stepper-field input:focus{box-shadow:none; outline:none}
  .saved-setups{margin-top:16px}
  .saved-setups>summary{font-weight:650}
  .saved-setups .field select{width:100%}
  .profile-row{align-items:end; margin-top:12px}
  .profile-row .field{flex:1 1 100%}
  #engineProfileFeedback:empty{display:none}
  .profile-row input[type=text]{min-width:130px}
  :global(.profile-summary){
    margin-top:6px; padding:7px 8px;
    border:1px dashed var(--rule); border-radius:6px; background:var(--card);
  }
  /* #engineLegend: shown when opening-book stats exist (not covered by the capture harness). */
  :global(.legend){display:flex; flex-wrap:wrap; gap:12px; margin-top:8px; font-size:12px; color:var(--muted)}
  :global(.legend .key){display:inline-flex; align-items:center; gap:5px}
  :global(.legend .dot){width:11px; height:11px; border-radius:3px; display:inline-block}
  :global(.variation){margin:4px 8px 4px 28px; padding-left:8px; border-left:2px solid var(--border-input)}
  :global(.variation-label){font:12px var(--sans); color:var(--muted)}
  :global(.maia3-grid){margin-top:8px; font-size:13px}
  :global(.maia3-grid .maia3-row){
    display:flex; align-items:center; gap:8px;
    padding:3px 0; border-bottom:1px solid var(--rule);
  }
  :global(.maia3-grid .maia3-elo){font-family:var(--mono); width:48px; color:var(--muted)}
  :global(.maia3-grid .maia3-score){font-family:var(--mono); width:44px}
  :global(.maia3-grid .maia3-move){
    display:inline-flex; align-items:center; gap:4px;
    margin-right:10px; font-family:var(--mono);
  }
  :global(.maia3-grid .maia3-bar){
    display:inline-block; height:8px;
    background:#5a6e2a; border-radius:2px; opacity:0.75;
  }
  .add-engine-row{margin-top:3px; align-items:center}
  .add-engine-row button{
    flex:0 0 auto; width:auto; min-height:0; padding:4px 1px; border:0; background:transparent;
    color:var(--ink); font-size:14px; font-weight:650;
  }
  .add-engine-row button:hover{background:transparent; color:var(--ink)}
  :global(.pgn-db-list), :global(.pgn-db-results){display:grid; gap:6px; margin-top:8px}
  :global(.pgn-db-list .empty), :global(.pgn-db-results .empty){
    padding:7px 8px; border:1px dashed var(--rule);
    border-radius:6px; background:var(--card);
  }
  :global(.pgn-db-card){display:grid; grid-template-columns:1fr auto; gap:3px 8px; text-align:left; background:var(--card)}
  :global(.pgn-db-card.selected){border-color:var(--accent); box-shadow:0 0 0 1px var(--accent) inset}
  :global(.pgn-db-card .name){font-weight:700; color:var(--ink)}
  :global(.pgn-db-card .meta), :global(.pgn-db-hit .meta){color:var(--muted); font-size:12px}
  :global(.pgn-db-hit){padding:7px 8px; border:1px solid var(--rule); border-radius:6px; background:var(--card)}
  :global(.pgn-db-hit .name){font-weight:700; color:var(--ink)}
  :global(.pgn-db-hit .moves){font-family:var(--mono); color:var(--ink); margin-top:3px; overflow-wrap:anywhere}
  :global(table.opening){width:100%; border-collapse:collapse; font-size:13px; margin-top:8px}
  :global(table.opening th), :global(table.opening td){text-align:left; padding:5px 8px; border-bottom:1px solid var(--rule)}
  :global(table.opening th){color:var(--muted); font-weight:600; font-size:13px}
  :global(table.opening td.num), :global(table.opening th.num){text-align:right; font-family:var(--mono)}
  :global(table.opening tr.mv){cursor:pointer}
  :global(table.opening tr.mv:hover td){background:var(--accent-soft)}
  :global(table.opening .san){font-family:var(--mono); font-weight:700}
  :global(.wdlbar){
    display:flex; height:14px; border-radius:3px; overflow:hidden;
    min-width:120px; border:1px solid var(--rule);
  }
  :global(.wdlbar .w){background:#f4f1e8}
  :global(.wdlbar .d){background:#b9b3a4}
  :global(.wdlbar .b){background:#3a3a3a}
  .analysis-overview{display:flex; flex-wrap:wrap; align-items:center; gap:4px 8px; min-height:52px; padding:6px 10px 6px 14px; background:var(--panel-inset); border-bottom:1px solid var(--rule)}
  #autosaveNotice:empty{display:none}
  .position-status{display:flex; align-items:center; justify-content:space-between; gap:8px; flex:1 0 max-content; min-width:0; max-inline-size:100%}
  .analysis-status{display:block; min-width:0; overflow:hidden; text-overflow:ellipsis; color:var(--muted); font:500 12.5px/1.3 var(--sans); white-space:nowrap}
  .analysis-status::before{display:inline-block; margin-right:5px; vertical-align:middle}
  .position-status .run-action{flex:0 0 auto}
  .analysis-status::before{content:''; width:6px; height:6px; flex:0 0 auto; border-radius:50%; background:currentColor; opacity:.7}
  :global(.analysis-status[data-state=running]){color:var(--ink)}
  :global(.analysis-status[data-state=running])::before{width:8px; height:8px; border:2px solid color-mix(in srgb, var(--accent) 30%, transparent); border-top-color:var(--accent); background:transparent; opacity:1; animation:analysis-spin .8s linear infinite}
  :global(.analysis-status[data-state=done])::before{content:'✓'; width:auto; height:auto; background:none; opacity:1; font-size:12px; font-weight:800}
  @keyframes -global-analysis-spin{to{transform:rotate(360deg)}}
  .analyze-actions{display:flex; flex-wrap:wrap; justify-content:flex-end; gap:8px; min-width:0; margin-inline-start:auto}
  .analysis-overview button{display:inline-flex; align-items:center; justify-content:center; gap:6px; height:38px; max-width:100%; padding:0 9px; border-radius:8px; font-size:13px; white-space:nowrap}
  .manage-engines{background:transparent; color:var(--ink); border-color:var(--border-input)}
  .engine-count{display:inline-grid; place-items:center; min-width:20px; height:20px; padding:0 5px; border-radius:10px; background:var(--panel-2); font:700 12px/1 var(--sans); font-variant-numeric:tabular-nums}
  .manage-engines:hover:not(:disabled){background:var(--panel); color:var(--ink)}
  .run-action{min-width:0; font-weight:650}
  .run-action svg{fill:currentColor; stroke:none}
  #analyze:disabled{opacity:.55}
  /* Done: the primary action steps down to a quiet outlined "Re-analyze"; the ✓ Done label carries the state. */
  .analysis-overview:global([data-status=done]) #analyze{background:transparent; color:var(--muted); border:1px solid transparent; font-weight:500; padding-inline:4px}
  .analysis-overview:global([data-status=done]) #analyze:hover:not(:disabled){background:var(--panel-2); border-color:var(--accent)}
  .analysis-overview:global([data-status=done]) #analyze svg{display:none}
  .stop-action{position:relative; overflow:hidden; isolation:isolate; --progress:0%; min-width:max-content}
  .stop-action::before{content:''; position:absolute; inset:0 auto 0 0; width:var(--progress); background:#0000002e; z-index:-1; transition:width .2s}
  /* Keep the slot the same width for an empty label, “searching”, and 0–100%. */
  .stop-progress{flex:0 0 auto; min-width:5em; font:600 12px var(--sans); font-variant-numeric:tabular-nums; text-align:end; opacity:.85}
  /* The slot is a min-width, not a flex-basis: WebKit counts min-width when sizing the button, while a fixed basis
     overflowed it on iPhone and clipped the icon and label. Desktop keeps the empty slot so the first progress update
     cannot widen Stop and wrap the engine controls. */
  .analysis-overview #stop:disabled, .analysis-overview:has(#stop:not(:disabled)) #analyze{display:none}

  .engine-strip{display:flex; flex-direction:column; min-width:0}
  .engine-summaries{flex:0 1 auto; min-height:0; overflow:auto; overscroll-behavior:contain; scrollbar-width:thin}
  .analysis-workspace .analysis-content>:is(.history-panel, .comparison-panel, .human-panel, .review-panel){min-height:208px}
  :global(.comparison-insight){border-bottom:1px solid var(--rule)}
  :global(.comparison-insight[hidden]){display:none}
  :global(.insight-action){display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:2px 12px; width:100%; min-height:48px; padding:6px 12px; border:0; border-radius:0; background:transparent; color:var(--ink); text-align:left; line-height:1.3}
  :global(.insight-action:hover:not(:disabled)){background:var(--result-highlight)}
  :global(.insight-headline){display:flex; align-items:center; gap:7px; width:100%; font:650 17px/1.3 var(--sans)}
  :global(.insight-headline strong){font-weight:650}
  :global(.insight-compare){margin-left:auto; color:var(--muted); font:500 12px var(--sans); white-space:nowrap}
  :global(.insight-groups){display:flex; flex-wrap:wrap; align-items:center; gap:6px 12px; width:100%; margin-top:3px}
  :global(.insight-group){display:inline-flex; align-items:center; gap:4px; font:600 13px var(--sans)}
  :global(.insight-group .engine-avatar){width:22px; height:20px; flex-basis:22px; font-size:11px}
  :global(.insight-spread){font:13px/1.3 var(--sans); font-variant-numeric:tabular-nums; color:var(--muted); white-space:nowrap}
  :global(.insight-spread[data-level=wide]){color:var(--muted)}
  /* One block per engine: header row, then its principal variation indented under the name. */
  :global(.engine-card){position:relative; border-bottom:1px solid var(--rule)}
  :global(.engine-card.arrow-focus){background:var(--result-highlight)}
  :global(.engine-card.open){background:color-mix(in srgb, var(--engine-color) 6%, var(--panel))}
  :global(.engine-summary){display:grid; grid-template-columns:minmax(0,1fr) auto 52px auto 30px; align-items:center; gap:4px; min-height:32px; padding:0 4px 0 9px}
  :global(.engine-summary-name){display:flex; align-items:center; gap:8px; padding:0; min-width:0; min-height:32px; border:0; border-radius:0; background:transparent; text-align:left; color:var(--ink)}
  :global(.engine-summary-name:hover:not(:disabled)){background:transparent; color:var(--ink)}
  :global(.engine-summary-name:hover strong){text-decoration:underline; text-underline-offset:3px; text-decoration-color:var(--muted)}
  :global(.engine-summary-text){display:flex; align-items:baseline; gap:8px; min-width:0}
  :global(.engine-summary-name strong){font:650 13.5px/1.2 var(--sans); white-space:nowrap}
  :global(.engine-summary-name small){font:12px/1.2 var(--sans); font-variant-numeric:tabular-nums; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; min-width:0}
  :global(.engine-summary-score){display:inline-flex; align-items:center; justify-content:flex-end; gap:6px; min-width:62px; font:700 17px/1 var(--mono); font-variant-numeric:tabular-nums; letter-spacing:-.02em; text-align:right; color:var(--ink)}
  :global(.engine-summary .compare-move){height:28px; min-height:0; padding:0 4px; border:0; border-radius:4px; background:color-mix(in srgb, var(--engine-color) 15%, var(--panel)); font:750 15px var(--sans); text-align:center; color:var(--ink)}
  :global(.engine-summary .compare-move:hover){background:color-mix(in srgb, var(--engine-color) 28%, var(--panel)); text-decoration:underline; text-underline-offset:3px}
  :global(.compare-move-empty){font:700 17px/1 var(--mono); text-align:center; color:var(--muted)}
  :global(.engine-gear){grid-column:5; display:grid; place-items:center; width:30px; height:30px; min-height:0; padding:0; border:0; border-radius:6px; background:transparent}
  :global(.engine-gear:hover:not(:disabled)){background:var(--panel-2)}
  :global(.engine-settings-icon){width:16px; height:16px; fill:none; stroke:var(--muted); stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round}
  :global(.engine-gear:hover .engine-settings-icon), :global(.engine-gear:focus-visible .engine-settings-icon){stroke:var(--ink)}
  :global(.engine-summary-meter){position:absolute; left:0; bottom:-1px; height:2px; width:var(--progress); background:var(--engine-color); transition:width .2s}
  :global(.engine-summary-meter.indeterminate){width:100%; opacity:.55; animation:analysis-pulse 1.4s ease-in-out infinite}
  @keyframes -global-analysis-pulse{50%{opacity:.15}}
  :global(.engine-avatar){display:inline-grid; place-items:center; width:22px; height:22px; flex:0 0 22px; border-radius:5px; background:var(--engine-chip-color); color:#fff; font:700 10px/1 var(--mono); font-variant-numeric:slashed-zero; letter-spacing:-.4px; box-shadow:inset 0 0 0 1px #ffffff26}
  .analysis-overview .add-engine-inline{flex:0 0 auto; gap:5px; border:1px solid var(--accent); background:var(--accent-soft); color:var(--ink); text-align:left}
  #addEngineHint{display:none}
  .add-engine-inline:hover:not(:disabled){border-color:var(--accent); background:var(--accent-soft); color:var(--ink)}
  .add-engine-plus{display:inline-grid; place-items:center; width:18px; height:18px; flex:0 0 18px; color:var(--accent); font:700 19px/1 var(--sans)}
  .add-engine-text{display:flex; align-items:baseline; gap:6px; min-width:0}
  .add-engine-text strong{font:650 14px/1.3 var(--sans); white-space:nowrap}
  .add-engine-text small{font:13px/1.35 var(--sans); color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
  .add-engine-text small::before{content:'· '}

  /* Compact controls leave the row for whole-move PV tokens; Preview retains the full line. */
  :global(.engine-lines){list-style:none; margin:0; padding:0 0 2px}
  :global(.result-line){position:relative; display:grid; grid-template-columns:minmax(0,1fr) auto; align-items:center; min-height:26px}
  :global(.result-line.alt-line){border-top:1px dashed var(--rule-soft)}
  :global(.result-line:has(.pv-move:hover)), :global(.result-line:focus-within), :global(.result-line.previewing){background:var(--result-highlight)}
  :global(.line-play){display:flex; align-items:center; gap:2px; width:100%; min-width:0; min-height:26px; padding:0 2px 0 10px; border:0; border-radius:0; background:transparent; color:var(--ink); text-align:left}
  :global(.line-play:hover:not(:disabled)){background:transparent; color:var(--ink)}
  :global(.line-rank){flex:0 0 12px; font:600 13px var(--mono); color:var(--muted); text-align:center}
  :global(.engine-lines .score){flex:0 0 50px; font:700 13.5px var(--mono); font-variant-numeric:tabular-nums; color:var(--ink); text-align:right}
  :global(.engine-lines .pv){flex:1 1 auto; min-width:0; display:flex; flex-wrap:wrap; align-content:flex-start; height:28px; overflow:hidden; font:14px/1.6 var(--sans); color:var(--ink)}
  :global(.pv-ellipsis){flex:0 0 12px; visibility:hidden; color:var(--muted)}
  :global(.pv-clipped .pv-ellipsis){visibility:visible}
  :global(.engine-lines .pv-move){flex:0 0 auto; min-height:28px; padding:2px 2px; border:0; border-radius:4px; background:transparent; color:var(--ink); font:inherit; white-space:nowrap}
  :global(.engine-lines .pv-move:hover){background:var(--selection-bg)}
  :global(.line-actions){display:flex; align-items:center}
  :global(.line-preview){display:grid; place-items:center; width:30px; min-height:28px; padding:2px; border:0; background:transparent; color:var(--muted)}
  :global(.line-preview svg){width:16px; height:16px; fill:none; stroke:currentColor; stroke-width:1.8; stroke-linejoin:round}
  :global(.line-preview:hover){background:var(--panel-2); color:var(--ink)}
  :global(.engine-lines .pv-move:first-child){font-weight:700}
  :global(.engine-lines .pv-num){color:var(--muted); font-weight:400; font-variant-numeric:tabular-nums}
  :global(.line-toggle){grid-column:4; display:inline-flex; align-items:center; justify-content:center; min-width:0; min-height:30px; margin:0; padding:0 4px; border:0; border-radius:5px; background:transparent; color:var(--muted); font:500 12px var(--sans); font-variant-numeric:tabular-nums; white-space:nowrap}
  :global(.line-toggle:hover:not(:disabled)){background:var(--panel-2); color:var(--ink)}
  :global(.engine-lines .line-error), :global(.engine-lines .pending-line){display:block; min-height:24px; padding:2px 10px 0 39px; font-size:13px}
  :global(.line-error-text){display:block; color:var(--warn); white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
  :global(.pending-text){color:var(--muted)}
  :global(.legend){display:flex; flex-wrap:wrap; gap:12px; margin-top:8px; padding:6px 12px 0; font-size:13px; color:var(--muted)}
  :global(.legend[hidden]){display:none}
  :global(.legend .key){display:inline-flex; align-items:center; gap:5px}
  :global(.legend .dot){width:11px; height:11px; border-radius:3px; display:inline-block}

  /* Tabs: Moves is the default; the lines block above is always on screen at desktop widths. */
  .workbench-tabs{order:2; flex:0 0 auto; display:flex; align-items:center; gap:2px; min-height:38px; padding:0 6px; border-top:1px solid var(--rule); border-bottom:1px solid var(--rule); background:var(--panel-inset)}
  .workbench-tabs [role=tab]{display:inline-flex; align-items:center; gap:5px; min-height:37px; padding:0 9px; border:0; border-radius:0; border-bottom:2px solid transparent; background:transparent; color:var(--muted); font-size:13px; font-weight:550; white-space:nowrap}
  .workbench-tabs [role=tab]:hover:not(:disabled){background:transparent; color:var(--ink)}
  .workbench-tabs [role=tab][aria-selected=true]{color:var(--ink); border-bottom-color:var(--accent); font-weight:650}
  #enginesTab{display:none}
  .tab-badge{padding:1px 4px; border:1px solid var(--accent-tint-border); border-radius:3px; color:var(--accent-soft-text); font-size:11px; font-weight:600}
  .history-panel, .analysis-workspace .comparison-panel, .analysis-workspace .human-panel, .analysis-workspace .review-panel{order:3; flex:1 1 0; min-height:0}
  .history-panel{display:none; flex-direction:column; min-width:0; padding:0; overflow:hidden}
  @media (min-width:768px){
    .analysis-workspace .analysis-content>.history-panel:has(:global(.move-pair)){flex-shrink:0; min-height:clamp(144px, calc(var(--board-size) - 362px), 338px)}
    .history-panel:has(.opening-explorer[open]){min-height:0!important}
  }
  .opening-explorer{flex:0 0 auto; border-top:1px solid var(--rule); min-height:0}
  .opening-explorer>summary{padding:10px 12px; color:var(--ink); font-weight:600; cursor:pointer}
  .opening-explorer>summary span{font-weight:400; font-size:12px; color:var(--muted); margin-left:8px}
  .opening-explorer[open]{flex:1 1 auto; overflow:auto}
  /* Explorer is a Moves subview: give it the panel without altering the default layout. */
  :global(.analysis-content[data-view=moves]:has(#openingExplorer[open])) :is(.engine-strip, .add-engine-inline){display:none}
  .history-panel:has(.opening-explorer[open]) :is(#movelist, #openingName){display:none}
  .explorer-body{padding:0 12px 12px}
  .explorer-body .small{font-size:13px; line-height:1.5; margin:8px 0; overflow-wrap:anywhere}
  .collection-toolbar{display:flex; align-items:end; gap:8px; flex-wrap:wrap}
  .collection-toolbar>.field{flex:1 1 170px; min-width:0}
  .collection-toolbar select{width:100%; min-width:0}
  .collection-menu{flex:1 1 130px}
  .collection-menu>summary{padding:8px; border:1px solid var(--border-input); border-radius:6px; cursor:pointer; font-size:13px}
  .collection-menu[open]{flex-basis:100%}
  .collection-actions{display:grid; grid-template-columns:1fr 1fr; gap:4px; padding-top:6px}
  .collection-actions button{font-size:13px; min-height:40px; text-align:left; padding:6px 8px}
  .collection-name{display:none; margin-top:10px}
  .explorer-body:has(#collectionImport[open]) .collection-name{display:block}
  #confirmPgnDbName{margin-top:8px}
  .collection-import, .explorer-comparison{margin-top:12px; border-top:1px solid var(--rule); padding-top:10px}
  .collection-import>summary, .explorer-comparison>summary{cursor:pointer; font-weight:600; color:var(--ink)}
  .collection-import textarea{width:100%; min-height:100px; margin:6px 0}
  .collection-import input[type=file]{width:100%; margin:6px 0 12px; font-size:13px}
  .collection-import .row{gap:6px; flex-wrap:wrap}
  .collection-import button{font-size:13px; min-height:40px; padding:6px 10px}
  .explorer-comparison .row{margin-top:10px}
  .explorer-comparison :global(.prediction-row){padding:8px 0; border-bottom:1px solid var(--rule); font-size:13px; line-height:1.6}
  :global(table.opening .continuation){min-height:40px; padding:4px 8px; font:650 14px var(--mono); background:transparent; color:var(--ink)}
  :global(table.opening .result-counts){display:block; margin-top:3px; font-size:12px; color:var(--muted); white-space:nowrap}
  :global(table.opening .wdlbar){min-width:80px; height:10px}
  :global(.wdlbar .u){background:repeating-linear-gradient(45deg,var(--panel) 0 3px,var(--muted) 3px 4px)}
  #importProgress{width:100%; margin-top:10px}
  :global(.analysis-content[data-view=moves]) .history-panel{display:flex}
  .analysis-workspace .comparison-panel{border:0; padding:8px 12px; overflow:auto; overscroll-behavior:contain}
  .analysis-workspace .human-panel{border:0; padding:4px 12px 10px; overflow:auto; overscroll-behavior:contain}
  :global(.analysis-content:not([data-view=comparison])) .comparison-panel, :global(.analysis-content:not([data-view=human])) .human-panel{display:none}
  .review-panel{display:none; min-width:0; padding:12px; overflow:auto; overscroll-behavior:contain; scrollbar-width:thin}
  :global(.analysis-content[data-view=review]) .review-panel{display:block}
  /* Review gets the full sidebar below the tabs, rather than competing with PV cards. */
  :global(.analysis-content[data-view=review]) .engine-strip, :global(.analysis-content[data-view=review]) .add-engine-inline{display:none}
  .retry-area{margin-bottom:14px; padding-bottom:12px; border-bottom:1px solid var(--rule)}
  .retry-area h2{font:600 15px var(--sans); margin:0 0 8px; text-transform:none; letter-spacing:0}
  .retry-start, .retry-heading{display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px}
  .retry-start label, .retry-human label{display:block; font-size:13px; margin-bottom:4px; color:var(--muted)}
  .retry-area button, .retry-area select{font-size:13px; min-height:40px; padding:5px 10px}
  .retry-counts{font:13px var(--sans); color:var(--muted); margin:12px 0}
  .retry-status{font:600 15px/1.5 var(--sans); margin:12px 0}
  .retry-solution{font:600 14px/1.5 var(--sans)}
  .retry-human{margin-top:16px}
  .retry-human select{margin-right:6px}
  :global(.analysis-workspace[data-retrying]) .analysis-overview, :global(.analysis-workspace[data-retrying]) .add-engine-inline, :global(.analysis-workspace[data-retrying]) #message, :global(.analysis-workspace[data-retrying]) #pgnImportNotice{display:none}
  :global(.analysis-workspace[data-retrying]) .evalbar, :global(.analysis-workspace[data-retrying]) #evalSourceButton{visibility:hidden}
  :global(.analysis-workspace[data-retrying]) .board-tools>:not(#flip){display:none}
  :global(.analysis-workspace[data-retrying]) .review-panel{flex:0 0 auto; min-height:0; max-height:none}
  :global(.analysis-workspace[data-retrying]) .app-sidebar{height:auto}
  :global(.analysis-workspace[data-retrying]) #retryActive{margin-bottom:0; padding-bottom:0; border-bottom:0}
  .review-settings{display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:10px}
  .review-settings select{width:100%; min-width:0; font-size:13px; min-height:36px; padding:4px 6px}
  .review-settings label{font-size:13px; color:var(--muted); margin-bottom:4px; display:block}
  .review-actions, .review-exports{display:flex; flex-wrap:wrap; gap:8px; margin-top:10px}
  .review-actions button, .review-exports button{min-height:36px; padding:5px 12px; font-size:13px}
  #reviewStop:disabled{display:none}
  .review-actions:has(#reviewStop:not(:disabled)) #reviewGame{display:none}
  .review-status{font:13px/1.5 var(--sans); color:var(--muted); margin:10px 0}
  #reviewProgress{width:100%; height:6px; accent-color:var(--accent)}
  .review-metric-label{font:600 13px var(--sans); margin:14px 0 8px}
  :global(.review-summary){display:grid; grid-template-columns:1fr 1fr; gap:12px; padding-bottom:10px; border-bottom:1px solid var(--rule)}
  :global(.review-side){display:grid; align-content:start; gap:4px}
  :global(.review-side strong){font:600 13px var(--sans)}
  :global(.review-accuracy){font:650 24px/1.15 var(--sans); letter-spacing:-.02em; color:var(--ink)}
  :global(.review-counts){font:12px/1.6 var(--sans); color:var(--muted)}
  .review-graph-heading{display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 10px}
  #reviewGraphSource{font:400 12px var(--sans); color:var(--muted)}
  .review-explanation{margin-top:8px; font:12px/1.5 var(--sans); color:var(--muted)}
  .review-explanation summary{cursor:pointer}
  .review-explanation p{margin:6px 0}
  .review-chart{width:100%; min-width:0; cursor:crosshair; border-radius:4px; background:var(--panel-inset)}
  .review-chart:focus-visible{outline:2px solid var(--accent); outline-offset:2px}
  .review-chart :global(svg){display:block; width:100%; height:auto}
  .review-selection{min-height:2.8em; margin:6px 0 2px; font:600 12px/1.4 var(--sans)}
  .review-hint{margin:4px 0 8px; color:var(--muted); font:12px/1.5 var(--sans)}
  .review-moments-heading{display:flex; justify-content:space-between; align-items:center; gap:8px; margin-top:14px}
  .review-moments-heading h2{font:600 14px var(--sans); margin:0; text-transform:none; letter-spacing:0}
  .review-moments-heading nav{display:flex; gap:4px}
  .review-moments-heading button{font-size:12px; padding:4px 8px; min-height:32px}
  :global(.review-critical){padding:0; margin:8px 0; list-style:none}
  :global(.review-critical li){display:flex; gap:4px; align-items:center; border-bottom:1px solid var(--rule)}
  :global(.review-critical button){display:flex; align-items:center; gap:8px; flex:1; min-width:0; min-height:38px; padding:6px 8px; border:0; border-radius:0; background:transparent; text-align:left; font:13px var(--sans); color:var(--ink)}
  :global(.review-critical button[data-why]){flex:none; color:var(--accent-soft-text); font-weight:600; border-radius:4px}
  :global(.review-critical button:hover), :global(.review-critical button[aria-current=step]){background:var(--selection-bg)}
  :global(.review-critical strong){font-weight:650; margin-right:auto}
  :global(.review-loss){font-size:12px; color:var(--muted); white-space:nowrap}
  :global(.review-badge){font-size:12px; font-weight:600}
  :global(.mv-class){font:700 12px var(--sans); margin-left:3px}
  :global(.mv-class.blunder), :global(.review-badge.blunder){color:var(--warn)}
  :global(.mv-class.mistake), :global(.review-badge.mistake){color:var(--warn)}
  :global(.mv-class.inaccuracy), :global(.review-badge.inaccuracy){color:var(--accent-soft-text)}
  .critical-moments-area{margin-top:18px; padding-top:16px; border-top:1px solid var(--rule)}
  .critical-moments-area h2{font:600 15px var(--sans); margin:0 0 8px; text-transform:none; letter-spacing:0}
  .critical-consent{margin:12px 0; padding:12px; border:1px solid var(--rule); border-radius:8px; background:var(--panel-inset); font:13px/1.5 var(--sans)}
  .critical-consent h3{font:600 14px var(--sans); margin:0 0 10px}
  .critical-consent p{margin:10px 0}
  .critical-maia-option{display:flex; align-items:center; gap:8px; margin-bottom:10px}
  .critical-consent .field{display:flex; flex-wrap:wrap; gap:8px; align-items:center}
  .critical-consent select{min-height:34px; padding:4px 8px}
  .critical-engine-progress :global(>div){display:grid; gap:4px; margin:12px 0; font:12px/1.5 var(--sans)}
  .critical-engine-progress :global(span){color:var(--muted)}
  .critical-engine-progress :global(progress){width:100%; height:5px; accent-color:var(--accent)}
  #criticalReport :global(.critical-moment){padding:14px 0; border-top:1px solid var(--rule); font:13px/1.5 var(--sans)}
  #criticalReport :global(h3){margin:0 0 6px; font:600 15px var(--sans)}
  #criticalReport :global(h3 button){font:inherit; padding:4px 8px; min-height:36px; text-align:left}
  #criticalReport :global(p){margin:6px 0}
  #criticalReport :global(.critical-baseline){color:var(--muted); font-size:12px}
  #criticalReport :global(.critical-agreement){font-weight:600; margin:10px 0}
  #criticalReport :global(.critical-engine){display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:3px 8px; margin:10px 0}
  #criticalReport :global(.critical-engine small){grid-column:1/-1; color:var(--muted); font-size:12px}
  #criticalReport :global(.critical-human){margin:12px 0; font-size:12px}
  #criticalReport :global(.critical-links){display:flex; flex-wrap:wrap; gap:6px; margin:10px 0}
  #criticalReport :global(.critical-links button){min-height:36px; padding:5px 10px; font-size:12px}
  #criticalReport :global(.critical-provenance){font-size:12px; color:var(--muted); overflow-wrap:anywhere}
  #criticalReport :global(.critical-provenance summary){cursor:pointer}
  #criticalReport :global(.critical-provenance ul){padding-left:18px}
  .compare-help{margin:0 0 12px; font:13px/1.5 var(--sans); color:var(--muted)}
  .human-intro{margin:6px 0 0; font-size:13px; line-height:1.45; color:var(--text-soft)}

  .opening-name{flex:0 0 auto; margin:0; padding:7px 12px; border-bottom:1px solid var(--rule); color:var(--muted); font:13px/1.4 var(--sans)}
  .opening-name[hidden]{display:none}
  .opening-name :global(strong){margin-right:6px; color:var(--ink); font:600 12px var(--mono)}
  .history-panel :global(.movelist){flex:1 1 auto; min-height:0; max-height:none}
  :global(.movelist){font:14px/1.4 var(--sans); overflow:auto; scroll-snap-type:y proximity; background:var(--panel); scroll-padding:8px; overscroll-behavior:contain; scrollbar-width:thin; padding:0}
  :global(.move-pair){display:grid; grid-template-columns:36px repeat(2,minmax(0,130px)); align-items:stretch; scroll-snap-align:start}
  :global(.move-pair:nth-child(even)){background:color-mix(in srgb, var(--ink) 6%, var(--panel))}
  :global(.move-pair:has(.mv.current)){background:color-mix(in srgb, var(--accent) 14%, var(--panel))}
  :global(.move-number), :global(.missing-ply){display:grid; place-items:center; color:var(--muted); font-size:13px; font-variant-numeric:tabular-nums; background:var(--panel-inset); border-right:1px solid var(--rule-soft)}
  :global(.missing-ply){background:transparent; border:0}
  :global(.history-empty){display:grid; gap:10px; margin:0; padding:18px 16px; font:13.5px/1.55 var(--sans); color:var(--muted)}
  :global(.history-empty p){margin:0}
  :global(.history-empty label){color:var(--ink); font-weight:600}
  .analysis-workspace .app-sidebar:has(:global(.history-empty)){height:auto}
  .analysis-workspace .analysis-content>.history-panel:has(:global(.history-empty)){flex:0 0 auto; min-height:0}
  .history-panel :global(.movelist:has(.history-empty)){flex:0 0 auto}
  :global(.history-empty strong){color:var(--ink); font-weight:650}
  :global(.quick-pgn){width:100%; min-height:72px; resize:vertical; padding:8px 10px; border:1px solid var(--border-input); border-radius:7px; background:var(--panel-inset); color:var(--ink); font:13px/1.45 var(--mono)}
  :global(.quick-pgn::placeholder){font-family:var(--sans); color:var(--muted)}
  :global(.quick-pgn-actions){display:flex; align-items:center; gap:14px}
  :global(.quick-pgn-hint){font-size:13px; color:var(--muted)}
  :global(.quick-pgn-load){min-height:44px; padding:0 18px; border:1px solid var(--accent); border-radius:7px; background:var(--accent); color:var(--on-accent); font:650 14px var(--sans)}
  .app-sidebar:has(.analysis-overview:not(:global([data-status=done]))) :global(.quick-pgn-load){background:var(--panel-inset); border-color:var(--border-input); color:var(--ink)}
  /* Rare long SAN + large eval pairs wrap the score rather than spilling into the next ply. */
  :global(.movelist .mv){display:flex; flex-wrap:wrap; align-items:center; align-content:center; justify-content:flex-start; gap:0 9px; cursor:pointer; min-height:24px; padding:0 9px; border:0; border-radius:0; text-align:left; background:transparent; color:var(--ink); font:inherit}
  :global(.movelist .mv:hover:not(.current)){background:var(--accent-soft) !important; color:var(--ink)}
  /* Fill plus a complete inset outline: selection never depends on hue or a left stripe. */
  :global(.movelist .mv.current){background:color-mix(in srgb, var(--accent) 42%, var(--panel)) !important; box-shadow:inset 0 0 0 2px var(--border-input); color:var(--ink); font-weight:700}
  :global(.movelist .mv-eval){margin-left:0; white-space:nowrap; font:13px var(--mono); font-variant-numeric:tabular-nums; color:var(--muted); font-weight:400}
  :global(.movelist .mv.current .mv-eval){color:inherit; opacity:.85}
  /* Container rules keep headers deliberate even when height-capped boards change the column split. */
  @container (max-width:450px){
    :global(.engine-summary-text){display:grid; gap:2px}
    :global(.engine-summary-name){min-height:44px}
  }
  @media (min-width:768px){
    @container (max-width:450px){
      /* Don't reserve an empty second row beneath pending scores and moves. */
      :global(.engine-summary){grid-template-columns:minmax(0,1fr) auto 52px 30px}
      :global(.engine-summary:has(.line-toggle)){grid-template-rows:32px 24px}
      :global(.engine-summary:has(.line-toggle) .engine-summary-name){grid-column:1; grid-row:1 / 3}
      :global(.engine-summary-score){grid-column:2; grid-row:1}
      :global(.engine-summary .compare-move), :global(.compare-move-empty){grid-column:3; grid-row:1}
      :global(.line-toggle){grid-column:2 / 4; grid-row:2; justify-self:end; min-height:24px}
      :global(.engine-gear){grid-column:4}
      :global(.engine-summary:has(.line-toggle) .engine-gear){grid-row:1 / 3}
    }
  }
  @media (min-width:601px) and (max-width:767px){
    .board-panel{width:min(100%, max(320px, calc(100svh - 360px))); justify-self:center}
  }
  @media (max-width:767px){
    /* Phone: Stop sits on its own row, so an empty slot would only push the icon and label off-center. */
    .stop-progress:empty{display:none}
    .analysis-workspace{grid-template-columns:1fr; max-width:680px; padding:12px; gap:10px}
    .board-column{display:contents}
    .board-panel, .analysis-workspace .app-sidebar{grid-column:1; grid-row:auto}
    .analysis-workspace .app-sidebar{--restore-row:0; display:grid; grid-template-columns:minmax(0,1fr); height:auto; min-height:0; max-height:none; overflow:visible}
    .analysis-workspace .app-sidebar:has(:global(#analysisRestoreNotice:not([hidden]))){--restore-row:1}
    .analysis-workspace .app-sidebar>*{grid-column:1 / -1}
    .board-toolbar{height:44px}
    /* Let the toolbar wrap within its own grid row, without moving the sticky tabs. */
    .analysis-overview{display:grid; grid-row:calc(1 + var(--restore-row)); grid-template-columns:minmax(0,1fr) auto auto auto; gap:4px 5px; padding:4px 5px 4px 7px}
    .analyze-actions, .position-status, .analysis-workspace .app-sidebar>.analysis-content{display:contents}
    .analysis-workspace .engine-strip{display:none; grid-column:1 / -1; grid-row:calc(3 + var(--restore-row))}
    .analysis-workspace :global(.analysis-content[data-view=engines] > .engine-strip){display:flex}
    .analysis-status{grid-column:1; grid-row:1}
    .analysis-overview button{grid-row:1; height:44px}
    .eval-chip, :global(.compare-move){min-height:44px}
    :global(.engine-summary .compare-move){height:44px}
    :global(.engine-lines .pv){height:44px}
    :global(.engine-lines .pv-move), :global(.line-preview){min-width:44px; min-height:44px}
    .manage-engines{grid-column:2}
    .manage-label, .manage-engines .engine-count{display:none}
    .run-action{grid-column:4; justify-self:end}
    .add-engine-inline{grid-column:3}
    /* Budget about 316px for the controls and spacing, plus 101px for the spinner and status. */
    @container (max-width:420px){
      .analysis-overview:has(#stop:not(:disabled)){grid-template-columns:minmax(0,1fr) auto auto}
      .analysis-overview:has(#stop:not(:disabled)) .run-action{grid-column:2 / -1}
      .analysis-overview:has(#stop:not(:disabled)) :is(.manage-engines, .add-engine-inline){grid-row:2}
    }
    .workbench-tabs{grid-column:1 / -1; grid-row:calc(2 + var(--restore-row)); position:sticky; top:var(--analysis-header-height); z-index:10}
    #enginesTab{display:inline-flex}
    .analysis-workspace .analysis-content>:is(.history-panel, .comparison-panel, .human-panel, .review-panel){min-height:0; grid-column:1 / -1; grid-row:calc(3 + var(--restore-row)); flex:0 0 auto}
    .analysis-workspace .review-panel{max-height:340px}
    /* Keep the existing mobile engine actions in their first row while Review is open. */
    :global(.analysis-content[data-view=review]) .add-engine-inline{display:flex}
    .app-sidebar #message{grid-column:1 / -1; grid-row:calc(4 + var(--restore-row))}
    .app-sidebar #pgnImportNotice{grid-column:1 / -1; grid-row:calc(5 + var(--restore-row))}
    .app-sidebar .runtime-warnings{grid-column:1 / -1; grid-row:calc(6 + var(--restore-row))}
    .app-sidebar #downloadProgress{grid-column:1 / -1; grid-row:calc(7 + var(--restore-row))}
    .app-sidebar #restorePreviousAnalysis{grid-column:1 / -1; grid-row:calc(8 + var(--restore-row)); justify-self:start; margin:4px 12px}
    .app-sidebar #autosaveNotice{grid-column:1 / -1; grid-row:calc(9 + var(--restore-row)); margin:4px 12px}
    .engine-summaries{max-height:none; overflow:visible}
    .history-panel :global(.movelist){max-height:260px}
    .analysis-workspace .comparison-panel, .analysis-workspace .human-panel{max-height:none}
    :global(.movelist .mv){min-height:32px}
  }
  /* Follow the board's actual width, including short desktop windows. */
  @container (max-width:700px){
    .board-toolbar{display:grid; grid-template-columns:1fr; height:auto; gap:4px}
    .nav{height:44px}
    .board-tools{display:grid; grid-template-columns:44px minmax(0,1fr) auto minmax(0,1fr); gap:6px; height:44px}
    .tool-button, .tool-button.icon-only{width:auto; padding:0 8px; gap:5px; font-size:12.5px}
    .copy-button{min-width:0}
  }
  @media (max-width:600px){
    .analysis-workspace{padding:6px 4px 32px; gap:8px}
    .board-panel{padding:0; border:0; background:transparent}
    .board-readout{min-height:44px; padding:0; gap:4px}
    .eval-turn{display:none}
    .eval-chip{min-width:0; max-width:200px; gap:5px; padding:0 5px}
    .eval-score, .eval-caret{flex-shrink:0}
    .eval-source{font-size:0}
    .eval-source:global([data-short]:not([data-short='']))::before{margin-right:0}
    .eval-turn{font-size:12px; gap:4px}
    .eval-prefix{display:none}
    .board-wrap{grid-template-columns:1fr; gap:0}
    /* Share the existing header row: a real 44px target, a 16px track, and no
       width/height tax on the board. The source menu remains independent. */
    .evalbar{position:absolute; right:12px; top:-44px; width:calc(100% - 220px); height:44px; margin:0; border:0; background:transparent}
    .evalbar:hover{background:transparent}
    .evalbar::before{content:''; position:absolute; inset:14px 0; background:#2b2722; border:1px solid #8a8172; border-radius:3px}
    .board-wrap>.board-shell{width:100%; justify-self:center}
    .eval-end{display:block; position:absolute; top:50%; transform:translateY(-50%); color:var(--muted); font:650 10px/12px var(--sans)}
    .eval-end.w{left:-12px}
    .eval-end.b{right:-12px}
    .evalbar .white{top:15px; bottom:15px; left:1px; right:auto; height:auto; width:calc(var(--eval-pct) - 1px)}
    .evalbar .mid{top:15px; bottom:15px; left:50%; width:1px; height:auto}
    .eval-ticks{top:15px; bottom:15px}
    .eval-spread{left:var(--low); bottom:auto; top:0; width:calc(var(--high) - var(--low)); height:4px; border-width:2px 2px 0}
    .eval-ticks :global(.eval-tick){left:var(--pos); right:auto; bottom:0; top:-2px; width:3px; height:auto; transform:translateX(-50%)}
    .eval-ticks :global(.eval-engine-label){left:clamp(12px,var(--pos),calc(100% - 12px)); right:auto; bottom:auto; top:calc(100% + 1px); transform:translateX(-50%); font-size:9px; line-height:10px}
    .eval-ticks :global(.eval-chosen-mark){left:var(--pos); right:auto; bottom:-1px; top:-2px; width:4px; height:auto; transform:translateX(-50%)}
    .eval-ticks :global(.eval-chosen-mark)::before{right:auto; left:-3px; top:-7px; border:5px solid transparent; border-top-color:var(--tick-color); transform:none}
    .eval-details{top:var(--details-top,140px); transform:none; left:8px; right:8px; width:auto; max-height:190px; padding:8px 10px; overflow:auto}
    .eval-details:popover-open{display:block}
    #evalDetailList{overflow:visible; scrollbar-gutter:auto}
    @supports (top:anchor(bottom)){
      .eval-details{position-anchor:--eval-rail; top:calc(anchor(bottom) + 6px)}
    }
    .eval-details header{position:relative; height:32px; padding-right:44px}
    .eval-details header button{position:absolute; top:-8px; right:-6px; width:44px; height:44px}
    .eval-details h2{font-size:14px}
    .eval-details p{margin:0; font-size:11px; line-height:14px}
    .eval-details :global(.eval-detail-row){padding:3px 0}
    .eval-details :global(.eval-detail-row small){font-size:11px; line-height:12px}
    .board-panel :global(#ground){border-radius:3px}
    .board-toolbar{display:grid; grid-template-columns:minmax(0,1fr) 48px; height:44px; gap:6px; margin:6px 0 0}
    :global(.analysis-workspace[data-empty-game]) .board-toolbar{grid-template-columns:minmax(0,1fr) 54px 48px}
    :global(.analysis-workspace[data-empty-game]:not([data-retrying])) .empty-load-game{display:flex; min-height:44px; justify-content:center}
    .nav{gap:4px; height:44px}
    .nav button{min-width:0; padding:4px}
    .board-tool-disclosure{display:block; position:relative}
    .tool-button.board-tools-trigger{display:flex; width:48px!important; height:44px; font-size:18px!important; letter-spacing:1px}
    .mobile-tool-label{display:inline}
    .board-tools{position:absolute; z-index:25; bottom:calc(100% + 6px); right:0; display:grid; grid-template-columns:1fr; gap:3px; width:230px; height:auto; padding:6px; border:1px solid var(--border-input); border-radius:8px; background:var(--panel); box-shadow:0 8px 24px #0004}
    .board-tools .tool-button{justify-content:flex-start; height:auto; min-height:44px; width:100%; border-color:transparent; font-size:14px}
    .board-tools .copy-tools{display:block}
    .board-tools .copy-menu{position:static; width:auto; margin-left:14px; box-shadow:none; border:0; border-radius:0; border-top:1px solid var(--rule)}
    .board-tools #openPosition .tool-label::after{content:' game or position'}
    .tool-button, .tool-button.icon-only{width:auto; padding:0 8px; gap:5px; font-size:12.5px}
    .copy-button{min-width:0}
    .copy-button svg{width:14px; height:14px; flex-basis:14px}
    .analysis-status{font-size:12px; color:var(--muted)}
    .analysis-overview button{padding:0 8px; gap:5px}
    .engine-count{min-width:18px; height:18px; padding:0 4px}
    .add-engine-plus{width:14px; flex-basis:14px}
    .add-engine-text strong{font-size:13px}
    .opening-name{white-space:nowrap; overflow:hidden; text-overflow:ellipsis; padding:7px 9px}
    .history-panel :global(.movelist){max-height:256px}
    /* Four recent pairs fit beside the navigation without a second page scroll. */
    .history-panel :global(.movelist:has(.move-pair)){max-height:120px}
    :global(.movelist .mv){min-height:30px}
    :global(.move-pair){grid-template-columns:32px repeat(2,minmax(0,1fr))}
    .app-sidebar #message, .app-sidebar #pgnImportNotice{margin:4px 10px}
    :global(.analysis-workspace #ground coords){font-size:11px}
    :global(.insight-action){min-height:44px; padding:2px 10px; gap:0}
    :global(.insight-headline){font-size:16px}
    :global(.insight-spread){font-size:13px}
    /* The following engine rows already identify each move's supporters. */
    :global(.insight-groups){display:none}
    :global(.engine-summary){grid-template-columns:minmax(0,1fr) auto 44px auto 36px; gap:3px; min-height:44px; padding:0 0 0 7px}
    :global(.engine-summary-name){min-height:38px; gap:7px}
    :global(.engine-summary-text){display:grid; gap:2px}
    :global(.engine-summary-name strong){font-size:13px}
    :global(.engine-summary-name small){font-size:13px}
    :global(.engine-summary-score){min-width:56px; font-size:16px; gap:4px}
    :global(.engine-gear){width:36px; height:44px}
    .workbench-tabs{padding:0 2px; gap:0}
    .workbench-tabs [role=tab]{flex:1 1 0; justify-content:center; padding:0 4px; min-height:44px; font-size:13px}
    #enginesTab .engine-count{display:none}
    .review-panel{padding:10px}
    .review-settings select, .review-actions button, .review-exports button, .review-moments-heading button, :global(.review-critical button){min-height:40px}
    .tab-badge{display:none}
    :global(.engine-summary){padding-top:0}
    :global(.engine-lines){padding-bottom:0}
    :global(.line-play){min-height:26px; padding-left:8px}
    :global(.result-line){min-height:26px}
    :global(.line-toggle){min-height:44px; min-width:68px; font-size:11.5px}
    :global(.line-preview), :global(.engine-lines .pv-move){padding-block:1px}
    :global(.engine-lines .line-error), :global(.engine-lines .pending-line){padding-left:36px}
    .position-tools :is(button, input), .pgn-actions button{min-height:44px}
    .analysis-workspace .section-block{padding:8px 10px}
    :global(.analysis-workspace .engine-row){flex-wrap:wrap}
    :global(.analysis-workspace .engine-row .row-unit){display:block}
    :global(.analysis-workspace .engine-row .row-fam){flex-basis:calc(100% - 40px)}
    .engine-manager{padding:14px}
    :global(table.engine-compare th), :global(table.engine-compare td){padding-inline:3px}
    :global(table.engine-compare tbody th){font-size:12px}
  }
  /* Retry overrides the mobile engine-action grid without moving its controls elsewhere. */
  :global(.analysis-workspace[data-retrying]) #addEngine,
  :global(.analysis-workspace[data-retrying] #analysisRestoreNotice),
  :global(.analysis-workspace[data-retrying]) .nav{display:none!important}
  :global(.analysis-workspace[data-retrying]) .board-toolbar{display:flex; justify-content:flex-end; height:40px}
  :global(.analysis-workspace[data-retrying]) .board-tool-disclosure{display:contents}
  :global(.analysis-workspace[data-retrying]) #boardToolsButton{display:none}
  :global(.analysis-workspace[data-retrying]) .board-tools{display:flex; position:static; width:auto; height:40px; padding:0; border:0; background:transparent; box-shadow:none}
  :global(.analysis-workspace[data-retrying]) #flip{width:40px}
  :global(.analysis-workspace[data-retrying]) .mobile-tool-label{display:none}
  :global(.analysis-workspace[data-retrying]) .app-sidebar{display:flex; flex-direction:column}
  :global(.analysis-workspace[data-retrying]) #analysisContent{display:flex; flex-direction:column}
  :global(.analysis-workspace[data-retrying]) .workbench-tabs{flex:none}
  @media (max-width:360px){
    .eval-turn{font-size:11px}
    .eval-source:global([data-short]:not([data-short='']))::before{display:none}
    .analysis-overview button{padding-inline:6px}
    .workbench-tabs [role=tab]{font-size:12px; padding-inline:4px}
  }
  @media (prefers-reduced-motion: reduce){
    .evalbar .white{transition:none}
  }
</style>
