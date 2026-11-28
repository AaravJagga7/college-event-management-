"""
================================================================================
RVCE 8th Mile Event Intelligence & MLOps Platform - Interactive Web UI
================================================================================
Clean, executive dashboard matching the official student event management design:
  - Top KPI Summary Cards with double-circle teal icons & subtext
  - Registrations Timeline Bar Chart with toolbar controls
  - Years of Graduation & Account Types Distribution Donut Charts with callout labels
  - Live "Switch to Text View" toggle
  - Working "Copy" buttons with clipboard toasts
  - Integrated Real-Time Triple-Task AI Predictor & Kubeflow Model Telemetry
================================================================================
"""

UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>RVCE 8th Mile — AI Event Intelligence Dashboard</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    body {
      font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background-color: #f0f2f5;
      color: #334155;
    }
    
    .font-mono { font-family: 'JetBrains Mono', monospace; }
    
    /* Clean Card Styling matching uploaded design */
    .dashboard-card {
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 8px;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
      transition: all 0.2s ease;
    }
    .dashboard-card:hover {
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    }
    
    /* Circular Icon Badge matching screenshot double-ring */
    .icon-badge {
      width: 58px;
      height: 58px;
      border-radius: 50%;
      border: 2px solid #5eead4;
      padding: 3px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #f0fdfa;
      flex-shrink: 0;
    }
    .icon-badge-inner {
      width: 100%;
      height: 100%;
      border-radius: 50%;
      border: 1.5px solid #2dd4bf;
      display: flex;
      align-items: center;
      justify-content: center;
      color: #0d9488;
      font-size: 20px;
    }

    /* Olive-green pill button from screenshot */
    .btn-olive {
      background-color: #557a2b;
      color: #ffffff;
      font-size: 13px;
      font-weight: 600;
      padding: 6px 14px;
      border-radius: 4px;
      transition: background-color 0.15s ease;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .btn-olive:hover {
      background-color: #476724;
    }

    /* Royal Blue Copy button from screenshot */
    .btn-copy {
      background-color: #0284c7;
      color: #ffffff;
      font-size: 12px;
      font-weight: 600;
      padding: 4px 14px;
      border-radius: 4px;
      transition: background-color 0.15s ease;
    }
    .btn-copy:hover {
      background-color: #0369a1;
    }

    /* Toast Notification */
    #toast {
      visibility: hidden;
      min-width: 260px;
      background-color: #1e293b;
      color: #fff;
      text-align: center;
      border-radius: 6px;
      padding: 12px 18px;
      position: fixed;
      z-index: 100;
      right: 30px;
      bottom: 30px;
      font-size: 14px;
      box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    #toast.show {
      visibility: visible;
      animation: fadein 0.3s, fadeout 0.5s 2.5s;
    }
    @keyframes fadein { from { bottom: 10px; opacity: 0; } to { bottom: 30px; opacity: 1; } }
    @keyframes fadeout { from { bottom: 30px; opacity: 1; } to { bottom: 10px; opacity: 0; } }
  </style>
</head>
<body class="p-4 md:p-6 lg:p-8">

  <!-- ======================================================================== -->
  <!-- MAIN DASHBOARD CONTAINER -->
  <!-- ======================================================================== -->
  <div class="max-w-[1400px] mx-auto bg-white rounded-xl shadow-sm border border-slate-200 p-5 md:p-6">

    <!-- Top Title & Controls Header (Exact Match to Screenshot) -->
    <div class="border-b border-slate-100 pb-4 mb-5 flex flex-wrap items-center justify-between gap-3">
      <div>
        <h1 class="text-sm md:text-base font-semibold text-slate-700">
          Dashboard <span class="font-normal text-slate-500">(RVCE 8th Mile Festival — <span id="dataRange">loading…</span>)</span>
          <span id="provenancePill" class="hidden ml-1 align-middle inline-flex items-center gap-1 text-[11px] font-semibold text-amber-800 bg-amber-50 px-1.5 py-0.5 rounded border border-amber-200"><i class="fa-solid fa-flask text-[10px]"></i> Synthetic dataset</span>
        </h1>
        <div class="mt-2.5 flex flex-wrap items-center gap-2">
          <button onclick="toggleTextView()" id="toggleViewBtn" class="btn-olive">
            <i class="fa-solid fa-list-check text-xs"></i>
            <span>Switch to Text View</span>
          </button>
          
          <button onclick="togglePredictorModal()" class="text-xs font-semibold px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded border border-slate-300 transition flex items-center gap-1.5">
            <i class="fa-solid fa-wand-magic-sparkles text-teal-600"></i>
            <span>Live AI Proposal Simulator</span>
          </button>

          <a href="/docs" target="_blank" class="text-xs font-semibold px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded border border-slate-300 transition flex items-center gap-1.5">
            <i class="fa-solid fa-code text-teal-600"></i>
            <span>API Docs</span>
          </a>
        </div>
      </div>

      <!-- Live Service Telemetry Status Badge -->
      <div class="flex items-center gap-2 bg-slate-50 border border-slate-200 px-3 py-2 rounded-lg text-xs">
        <span id="registryDot" class="w-2.5 h-2.5 rounded-full bg-slate-300"></span>
        <span class="text-slate-600">lakeFS Registry: <strong id="registryStatus" class="text-slate-500">checking…</strong></span>
        <span class="text-slate-300">|</span>
        <span class="text-slate-500">P95 SLA:</span>
        <span class="font-mono font-bold text-teal-700" id="liveP95">—</span>
      </div>
    </div>

    <!-- ======================================================================== -->
    <!-- GRAPHICAL VIEW (DEFAULT) -->
    <!-- ======================================================================== -->
    <div id="graphicalView" class="space-y-6">

      <!-- 1. TOP 5 KPI SUMMARY METRIC TILES (EXACT ROW MATCH TO SCREENSHOT) -->
      <div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-4">
        
        <!-- Tile 1: BOOKINGS -->
        <div class="dashboard-card p-4 flex items-center justify-between">
          <div class="icon-badge">
            <div class="icon-badge-inner">
              <i class="fa-solid fa-calendar-check"></i>
            </div>
          </div>
          <div class="text-right">
            <div class="text-[11px] font-bold tracking-wider text-slate-500 uppercase">BOOKINGS</div>
            <div class="text-2xl md:text-3xl font-extrabold text-slate-800 mt-0.5" id="kpiBookings">—</div>
            <div class="text-[11px] text-slate-400 mt-1" id="kpiBookingsSub">&nbsp;</div>
          </div>
        </div>

        <!-- Tile 2: REGISTRATIONS -->
        <div class="dashboard-card p-4 flex items-center justify-between">
          <div class="icon-badge">
            <div class="icon-badge-inner">
              <i class="fa-solid fa-ticket-simple"></i>
            </div>
          </div>
          <div class="text-right">
            <div class="text-[11px] font-bold tracking-wider text-slate-500 uppercase">REGISTRATIONS</div>
            <div class="text-2xl md:text-3xl font-extrabold text-slate-800 mt-0.5" id="kpiRegistrations">—</div>
            <div class="text-[11px] text-slate-400 mt-1" id="kpiRegistrationsSub">&nbsp;</div>
          </div>
        </div>

        <!-- Tile 3: ACCEPTED -->
        <div class="dashboard-card p-4 flex items-center justify-between">
          <div class="icon-badge">
            <div class="icon-badge-inner">
              <i class="fa-solid fa-check"></i>
            </div>
          </div>
          <div class="text-right">
            <div class="text-[11px] font-bold tracking-wider text-slate-500 uppercase">ACCEPTED</div>
            <div class="text-2xl md:text-3xl font-extrabold text-slate-800 mt-0.5" id="kpiAccepted">—</div>
            <div class="text-[11px] text-slate-400 mt-1" id="kpiAcceptedSub">&nbsp;</div>
          </div>
        </div>

        <!-- Tile 4: REJECTED -->
        <div class="dashboard-card p-4 flex items-center justify-between">
          <div class="icon-badge">
            <div class="icon-badge-inner">
              <i class="fa-solid fa-ban"></i>
            </div>
          </div>
          <div class="text-right">
            <div class="text-[11px] font-bold tracking-wider text-slate-500 uppercase">REJECTED</div>
            <div class="text-2xl md:text-3xl font-extrabold text-slate-800 mt-0.5" id="kpiRejected">—</div>
            <div class="text-[11px] text-slate-400 mt-1" id="kpiRejectedSub">&nbsp;</div>
          </div>
        </div>

        <!-- Tile 5: OVER CAPACITY -->
        <div class="dashboard-card p-4 flex items-center justify-between">
          <div class="icon-badge">
            <div class="icon-badge-inner">
              <i class="fa-solid fa-people-group"></i>
            </div>
          </div>
          <div class="text-right">
            <div class="text-[11px] font-bold tracking-wider text-slate-500 uppercase">OVER CAPACITY</div>
            <div class="text-2xl md:text-3xl font-extrabold text-slate-800 mt-0.5" id="kpiOvercap">—</div>
            <div class="text-[11px] text-slate-400 mt-1" id="kpiOvercapSub">&nbsp;</div>
          </div>
        </div>

      </div>

      <!-- 2. THREE ANALYTICS CARDS (EXACT MATCH TO LOWER HALF OF SCREENSHOT) -->
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">

        <!-- Card 1: Registrations Timeline Bar Chart -->
        <div class="dashboard-card p-5 flex flex-col justify-between">
          <div>
            <div class="flex items-center justify-between mb-1">
              <h2 class="text-base font-bold text-slate-800">Registrations</h2>
              <button onclick="copyCardData('Registrations', document.getElementById('regCopy').innerText)" class="btn-copy">
                Copy
              </button>
            </div>
            
            <p class="text-xs text-slate-500 flex items-center gap-1.5 mb-4">
              <span id="regCopy">Bookings took place over</span>
              <span class="inline-flex items-center gap-1 font-semibold text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded border border-emerald-200">
                <i class="fa-regular fa-calendar text-[11px]"></i> <span id="activeDays">—</span> days
              </span>
            </p>
          </div>

          <!-- Bar Chart Container -->
          <div class="relative w-full h-[220px]">
            <canvas id="registrationsBarChart"></canvas>
            <!-- Chart mini toolbar from screenshot -->
            <div class="absolute top-1 right-1 flex flex-col gap-1 bg-white/90 p-1 rounded shadow-sm border border-slate-200 text-[10px] text-slate-400">
              <button title="Pan" class="hover:text-slate-700 p-0.5"><i class="fa-solid fa-arrows-up-down-left-right"></i></button>
              <button title="Zoom" class="hover:text-slate-700 p-0.5"><i class="fa-solid fa-magnifying-glass-plus"></i></button>
              <button title="Reset" class="hover:text-slate-700 p-0.5"><i class="fa-solid fa-house"></i></button>
            </div>
          </div>

          <div class="pt-3 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-400">
            <span>Peak Day: <strong class="text-slate-700" id="peakDay">—</strong></span>
            <span>Median fill: <strong class="text-teal-600" id="medianFill">—</strong></span>
          </div>
        </div>

        <!-- Card 2: Years Of Graduation Donut Chart -->
        <div class="dashboard-card p-5 flex flex-col justify-between">
          <div>
            <div class="flex items-center justify-between mb-1">
              <h2 class="text-base font-bold text-slate-800">Event Categories</h2>
              <button onclick="copyCardData('Event Categories', document.getElementById('catLegend').innerText)" class="btn-copy">
                Copy
              </button>
            </div>
            
            <p class="text-xs text-slate-500 flex items-center gap-1.5 mb-4">
              Bookings span
              <span class="inline-flex items-center gap-1 font-semibold text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded border border-emerald-200">
                <i class="fa-solid fa-masks-theater text-[11px]"></i> <span id="catCount">—</span> Categories
              </span>
            </p>
          </div>

          <!-- Pie / Donut Chart Container -->
          <div class="relative w-full h-[220px] flex items-center justify-center">
            <canvas id="categoryDonutChart"></canvas>
          </div>

          <div id="catLegend" class="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between text-[11px] text-slate-500 gap-1"></div>
        </div>

        <!-- Card 3: Account Types Donut Chart -->
        <div class="dashboard-card p-5 flex flex-col justify-between">
          <div>
            <div class="flex items-center justify-between mb-1">
              <h2 class="text-base font-bold text-slate-800">Faculty Designations</h2>
              <button onclick="copyCardData('Faculty Designations', document.getElementById('desigLegend').innerText)" class="btn-copy">
                Copy
              </button>
            </div>
            
            <p class="text-xs text-slate-500 flex items-center gap-1.5 mb-4">
              Requested by
              <span class="inline-flex items-center gap-1 font-semibold text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded border border-emerald-200">
                <i class="fa-solid fa-user-group text-[11px]"></i> <span id="facultyCount">—</span> Faculty
              </span>
            </p>
          </div>

          <!-- Pie / Donut Chart Container -->
          <div class="relative w-full h-[220px] flex items-center justify-center">
            <canvas id="designationDonutChart"></canvas>
          </div>

          <div id="desigLegend" class="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between text-[11px] text-slate-500 gap-1"></div>
        </div>

      </div>

      <!-- 3. FESTIVAL MLOPS & MODEL REGISTRY SUMMARY BANNER -->
      <div class="bg-gradient-to-r from-slate-900 to-teal-950 text-white rounded-lg p-4 md:p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div class="flex items-center gap-2">
            <span class="px-2 py-0.5 rounded bg-teal-500/20 text-teal-300 font-mono text-xs font-semibold border border-teal-500/30">
              LAKEFS MODEL REGISTRY
            </span>
            <span class="text-xs text-slate-300" id="bannerChampion">Champion: —</span>
          </div>
          <h3 class="text-sm md:text-base font-bold text-white mt-1">
            Triple-Task Champion Suite: Attendance, Booking Approval &amp; Budget Optimization
          </h3>
          <p class="text-xs text-slate-300 mt-0.5">
            <span id="bannerGates">Loading gate status…</span>
          </p>
        </div>
        
        <div class="flex items-center gap-3">
          <button onclick="togglePredictorModal()" class="px-4 py-2 bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold text-xs rounded-lg shadow-sm transition">
            <i class="fa-solid fa-play mr-1.5"></i> Test Event Proposal
          </button>
          <a href="/registry/kubeflow" target="_blank" class="px-3.5 py-2 bg-slate-800 hover:bg-slate-700 text-white text-xs font-semibold rounded-lg border border-slate-700 transition">
            View KFMR JSON
          </a>
        </div>
      </div>

      <!-- 4. MODEL LIFECYCLE: CHAMPION / CHALLENGER / DRIFT / RETRAINING / LINEAGE / GOVERNANCE -->
      <div id="mlopsLifecycle" class="space-y-4">
        <div class="flex items-center justify-between">
          <h2 class="text-base font-bold text-slate-800">Model Lifecycle <span class="font-normal text-slate-500 text-sm">(Booking Approval · lakeFS Registry)</span></h2>
          <span id="mlopsSource" class="text-[11px] text-slate-400 font-mono"></span>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <!-- Champion + model card -->
          <div class="dashboard-card p-5 flex flex-col">
            <div class="flex items-center justify-between mb-1">
              <h2 class="text-base font-bold text-slate-800">Current Champion</h2>
              <button onclick="copyCardData('Champion', document.getElementById('champSummary').innerText)" class="btn-copy">Copy</button>
            </div>
            <p class="text-xs text-slate-500 flex items-center gap-1.5 mb-3">
              Serving
              <span id="champVersionPill" class="inline-flex items-center gap-1 font-semibold text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded border border-emerald-200">
                <i class="fa-solid fa-trophy text-[11px]"></i> <span id="champVersion">—</span>
              </span>
            </p>
            <div id="champSummary" class="grid grid-cols-3 gap-2 text-center font-mono">
              <div class="p-2 bg-slate-50 rounded border border-slate-200"><div class="text-[10px] text-slate-400 uppercase font-sans">ROC-AUC</div><div class="text-base font-bold text-slate-800" id="champAuc">--</div></div>
              <div class="p-2 bg-slate-50 rounded border border-slate-200"><div class="text-[10px] text-slate-400 uppercase font-sans">F1</div><div class="text-base font-bold text-slate-800" id="champF1">--</div></div>
              <div class="p-2 bg-slate-50 rounded border border-slate-200"><div class="text-[10px] text-slate-400 uppercase font-sans">Accuracy</div><div class="text-base font-bold text-slate-800" id="champAcc">--</div></div>
            </div>
            <div class="pt-3 mt-3 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-400">
              <span>Commit: <strong class="text-slate-700 font-mono" id="champCommit">—</strong></span>
              <button onclick="document.getElementById('modelCardBox').classList.toggle('hidden')" class="text-teal-700 font-semibold hover:underline">View Model Card</button>
            </div>
            <pre id="modelCardBox" class="hidden mt-3 max-h-[320px] overflow-y-auto p-3 bg-slate-50 border border-slate-200 rounded font-mono text-[10.5px] leading-relaxed whitespace-pre-wrap text-slate-700"></pre>
          </div>

          <!-- Champion vs challenger -->
          <div class="dashboard-card p-5 flex flex-col">
            <div class="flex items-center justify-between mb-1">
              <h2 class="text-base font-bold text-slate-800">Champion vs Challenger</h2>
              <span id="gateBadge" class="px-2 py-0.5 rounded text-[11px] font-bold bg-slate-100 text-slate-500 border border-slate-200">NO GATE RUN</span>
            </div>
            <p class="text-xs text-slate-500 mb-3" id="gateReason">beats_champion: same held-out set, ROC-AUC ≥ +0.01, latency &amp; size ≤ +10%</p>
            <div class="relative w-full h-[170px]"><canvas id="comparisonChart"></canvas></div>
            <table class="w-full text-[11px] mt-3 font-mono">
              <thead><tr class="text-slate-400 text-left border-b border-slate-100"><th class="py-1 font-sans">Metric</th><th>Champion</th><th>Challenger</th><th>Δ</th><th></th></tr></thead>
              <tbody id="comparisonRows"></tbody>
            </table>
          </div>

          <!-- Drift & performance trend -->
          <div class="dashboard-card p-5 flex flex-col">
            <div class="flex items-center justify-between mb-1">
              <h2 class="text-base font-bold text-slate-800">Drift &amp; Performance</h2>
              <button onclick="copyCardData('Drift', document.getElementById('driftFooter').innerText)" class="btn-copy">Copy</button>
            </div>
            <p class="text-xs text-slate-500 flex items-center gap-1.5 mb-3">
              Retrain when drift share &gt;
              <span class="inline-flex items-center gap-1 font-semibold text-emerald-700 bg-emerald-50 px-1.5 py-0.5 rounded border border-emerald-200">
                <i class="fa-solid fa-wave-square text-[11px]"></i> <span id="driftThreshold">—</span>
              </span>
            </p>
            <div class="relative w-full h-[200px]"><canvas id="driftTrendChart"></canvas></div>
            <div id="driftFooter" class="pt-3 border-t border-slate-100 flex items-center justify-between text-[11px] text-slate-400">
              <span>Latest drift: <strong class="text-slate-700" id="driftLatest">—</strong></span>
              <span>Accuracy: <strong class="text-teal-600" id="accLatest">—</strong></span>
              <span>Labelled: <strong class="text-slate-700" id="labelCoverage">—</strong></span>
            </div>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <!-- Retraining history -->
          <div class="dashboard-card p-5">
            <h2 class="text-base font-bold text-slate-800 mb-3">Retraining History</h2>
            <table class="w-full text-[11px]">
              <thead><tr class="text-slate-400 text-left border-b border-slate-100"><th class="py-1">When</th><th>Trigger</th><th>Status</th></tr></thead>
              <tbody id="retrainRows"><tr><td colspan="3" class="py-2 text-slate-400">No sensor-triggered retraining yet.</td></tr></tbody>
            </table>
          </div>

          <!-- Lineage -->
          <div class="dashboard-card p-5">
            <div class="flex items-center justify-between mb-3">
              <h2 class="text-base font-bold text-slate-800">Lineage</h2>
              <button onclick="copyCardData('Lineage', document.getElementById('lineageList').innerText)" class="btn-copy">Copy</button>
            </div>
            <dl id="lineageList" class="text-[11px] space-y-1.5 font-mono text-slate-700"></dl>
          </div>

          <!-- Governance -->
          <div class="dashboard-card p-5">
            <h2 class="text-base font-bold text-slate-800 mb-3">Governance · Audit Log</h2>
            <div class="max-h-[230px] overflow-y-auto">
              <table class="w-full text-[11px]">
                <thead><tr class="text-slate-400 text-left border-b border-slate-100"><th class="py-1">When</th><th>Action</th><th>Actor</th><th>Reason</th></tr></thead>
                <tbody id="auditRows"><tr><td colspan="4" class="py-2 text-slate-400">No governance events yet.</td></tr></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

    </div>

    <!-- ======================================================================== -->
    <!-- TEXT VIEW (TOGGLED VIA OLIVE BUTTON) -->
    <!-- ======================================================================== -->
    <div id="textView" class="hidden space-y-6">
      <div class="border border-slate-200 rounded-lg p-5 bg-slate-50 font-mono text-xs text-slate-800 leading-relaxed overflow-x-auto">
        <div class="flex items-center justify-between border-b border-slate-200 pb-3 mb-4">
          <span class="font-bold text-slate-900 text-sm">=== EXECUTIVE TEXT AUDIT SUMMARY (RVCE 8TH MILE) ===</span>
          <button onclick="copyTextSummary()" class="btn-copy">Copy All Text</button>
        </div>
        <pre id="rawTextContent">Loading live summary…</pre>
      </div>
    </div>

  </div>

  <!-- ======================================================================== -->
  <!-- MODAL: LIVE AI PROPOSAL SIMULATOR -->
  <!-- ======================================================================== -->
  <div id="predictorModal" class="hidden fixed inset-0 z-50 bg-slate-900/60 backdrop-blur-sm flex items-center justify-center p-4">
    <div class="bg-white rounded-xl shadow-2xl max-w-2xl w-full border border-slate-200 overflow-hidden">
      <div class="px-5 py-4 border-b border-slate-100 flex items-center justify-between bg-slate-50">
        <h3 class="font-bold text-slate-800 text-sm md:text-base flex items-center gap-2">
          <i class="fa-solid fa-wand-magic-sparkles text-teal-600"></i>
          Test Live Festival Proposal (Instant AI Inference)
        </h3>
        <button onclick="togglePredictorModal()" class="text-slate-400 hover:text-slate-600">
          <i class="fa-solid fa-xmark text-lg"></i>
        </button>
      </div>

      <div class="p-5 space-y-4 max-h-[75vh] overflow-y-auto text-xs text-slate-700">
        <!-- Preset quick buttons -->
        <div>
          <label class="font-bold text-slate-600 block mb-1.5">Scenario Presets:</label>
          <div class="flex flex-wrap gap-1.5">
            <button onclick="loadScenario('ashtrang')" class="px-2.5 py-1 bg-teal-50 hover:bg-teal-100 text-teal-800 rounded border border-teal-200 font-medium">Ashtrang Cultural Night</button>
            <button onclick="loadScenario('hackathon')" class="px-2.5 py-1 bg-sky-50 hover:bg-sky-100 text-sky-800 rounded border border-sky-200 font-medium">24hr Tech Hackathon</button>
            <button onclick="loadScenario('clash')" class="px-2.5 py-1 bg-rose-50 hover:bg-rose-100 text-rose-800 rounded border border-rose-200 font-medium">High-Clash Risk Venue</button>
          </div>
        </div>

        <form id="simForm" onsubmit="runLiveSimulation(event)" class="grid grid-cols-1 sm:grid-cols-2 gap-3.5 pt-2">
          <div>
            <label class="block font-semibold mb-1">Event Category</label>
            <select id="inpCategory" class="w-full border border-slate-300 rounded p-1.5 bg-white text-xs">
              <option value="cultural">Cultural Festival</option>
              <option value="technical">Technical Workshop / Hackathon</option>
              <option value="academic">Academic Lecture</option>
              <option value="sports">Inter-College Sports</option>
              <option value="fun_club">Fun Club Gaming</option>
            </select>
          </div>

          <div>
            <label class="block font-semibold mb-1">Room Capacity</label>
            <input type="number" id="inpCapacity" value="350" min="50" max="2500" class="w-full border border-slate-300 rounded p-1.5 text-xs">
          </div>

          <div>
            <label class="block font-semibold mb-1">Duration (Minutes)</label>
            <input type="number" id="inpDuration" value="120" min="30" max="480" class="w-full border border-slate-300 rounded p-1.5 text-xs">
          </div>

          <div>
            <label class="block font-semibold mb-1">Lead Time (Days)</label>
            <input type="number" id="inpLeadDays" value="14" min="0" max="180" class="w-full border border-slate-300 rounded p-1.5 text-xs">
          </div>

          <div>
            <label class="block font-semibold mb-1">Earlier Room Clashes</label>
            <input type="number" id="inpClashes" value="0" min="0" max="10" class="w-full border border-slate-300 rounded p-1.5 text-xs">
          </div>

          <div>
            <label class="block font-semibold mb-1">Faculty Rank</label>
            <select id="inpFaculty" class="w-full border border-slate-300 rounded p-1.5 bg-white text-xs">
              <option value="Professor">Professor (Head)</option>
              <option value="Associate Professor">Associate Professor</option>
              <option value="Assistant Professor">Assistant Professor</option>
            </select>
          </div>

          <div class="sm:col-span-2 pt-2">
            <button type="submit" class="w-full py-2 bg-teal-600 hover:bg-teal-700 text-white font-bold rounded shadow transition">
              Run Real-Time Prediction
            </button>
          </div>
        </form>

        <!-- Prediction Result Output Box -->
        <div id="simResult" class="hidden mt-4 p-4 rounded-lg border border-slate-200 bg-slate-50 space-y-2">
          <div class="font-bold text-slate-800 text-sm flex items-center justify-between border-b border-slate-200 pb-2">
            <span>Triple-Task Prediction Results:</span>
            <span id="resBadge" class="px-2 py-0.5 rounded text-[11px] font-bold"></span>
          </div>
          <div class="grid grid-cols-3 gap-2 text-center pt-1 font-mono">
            <div class="p-2 bg-white rounded border border-slate-200">
              <div class="text-[10px] text-slate-400 uppercase font-sans">Predicted Turnout</div>
              <div class="text-base font-bold text-slate-800 mt-0.5" id="resAttendance">--</div>
            </div>
            <div class="p-2 bg-white rounded border border-slate-200">
              <div class="text-[10px] text-slate-400 uppercase font-sans">Approval Probability</div>
              <div class="text-base font-bold text-slate-800 mt-0.5" id="resProb">--</div>
            </div>
            <div class="p-2 bg-white rounded border border-slate-200">
              <div class="text-[10px] text-slate-400 uppercase font-sans">Allocated Budget</div>
              <div class="text-base font-bold text-slate-800 mt-0.5" id="resBudget">--</div>
            </div>
          </div>
        </div>

      </div>
    </div>
  </div>

  <!-- Toast Notification Container -->
  <div id="toast">Copied to clipboard!</div>

  <!-- ======================================================================== -->
  <!-- JAVASCRIPT LOGIC & CHARTS -->
  <!-- ======================================================================== -->
  <script>
    // 1. Toast function
    function showToast(msg) {
      const t = document.getElementById("toast");
      t.innerText = msg;
      t.className = "show";
      setTimeout(() => { t.className = t.className.replace("show", ""); }, 3000);
    }

    // 2. Copy card data handler
    function copyCardData(cardTitle, dataText) {
      navigator.clipboard.writeText(`[${cardTitle}] ${dataText}`).then(() => {
        showToast(`Copied ${cardTitle} data!`);
      });
    }

    // 3. Copy text summary
    function copyTextSummary() {
      const text = document.getElementById("rawTextContent").innerText;
      navigator.clipboard.writeText(text).then(() => {
        showToast("Copied text audit summary to clipboard!");
      });
    }

    // 4. Toggle Graphical / Text View
    function toggleTextView() {
      const gView = document.getElementById("graphicalView");
      const tView = document.getElementById("textView");
      const btn = document.getElementById("toggleViewBtn");

      if (tView.classList.contains("hidden")) {
        tView.classList.remove("hidden");
        gView.classList.add("hidden");
        btn.innerHTML = '<i class="fa-solid fa-chart-pie text-xs"></i> <span>Switch to Graphical View</span>';
      } else {
        tView.classList.add("hidden");
        gView.classList.remove("hidden");
        btn.innerHTML = '<i class="fa-solid fa-list-check text-xs"></i> <span>Switch to Text View</span>';
      }
    }

    // 5. Toggle Predictor Modal
    function togglePredictorModal() {
      const modal = document.getElementById("predictorModal");
      modal.classList.toggle("hidden");
    }

    // 6. Preset Scenario Loader
    function loadScenario(type) {
      if (type === 'ashtrang') {
        document.getElementById("inpCategory").value = "cultural";
        document.getElementById("inpCapacity").value = "500";
        document.getElementById("inpDuration").value = "180";
        document.getElementById("inpLeadDays").value = "21";
        document.getElementById("inpClashes").value = "0";
      } else if (type === 'hackathon') {
        document.getElementById("inpCategory").value = "technical";
        document.getElementById("inpCapacity").value = "250";
        document.getElementById("inpDuration").value = "480";
        document.getElementById("inpLeadDays").value = "14";
        document.getElementById("inpClashes").value = "0";
      } else if (type === 'clash') {
        document.getElementById("inpCategory").value = "fun_club";
        document.getElementById("inpCapacity").value = "100";
        document.getElementById("inpDuration").value = "90";
        document.getElementById("inpLeadDays").value = "1";
        document.getElementById("inpClashes").value = "3";
      }
    }

    // 7. Live Simulation API Caller
    async function runLiveSimulation(e) {
      e.preventDefault();
      const payload = {
        month: 11,
        day_of_week: 4,
        is_saturday: 0,
        week_of_year: 46,
        is_exam_season: 0,
        hour: 15,
        is_afternoon: 1,
        duration_min: parseInt(document.getElementById("inpDuration").value),
        lead_days: parseInt(document.getElementById("inpLeadDays").value),
        type_level: 2,
        designation_level: 2,
        room_no: 101,
        room_capacity: parseInt(document.getElementById("inpCapacity").value),
        faculty_event_count: 25,
        room_usage_count: 60,
        earlier_clash_count: parseInt(document.getElementById("inpClashes").value),
        cat_academic: document.getElementById("inpCategory").value === "academic" ? 1 : 0,
        cat_cultural: document.getElementById("inpCategory").value === "cultural" ? 1 : 0,
        cat_fun_club: document.getElementById("inpCategory").value === "fun_club" ? 1 : 0,
        cat_sports: document.getElementById("inpCategory").value === "sports" ? 1 : 0,
        cat_technical: document.getElementById("inpCategory").value === "technical" ? 1 : 0
      };

      try {
        const res = await fetch("/predict/all", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        
        document.getElementById("simResult").classList.remove("hidden");
        document.getElementById("resAttendance").innerText = `${data.attendance.predicted_registrations} students`;
        document.getElementById("resProb").innerText = `${(data.approval.probability_accept * 100).toFixed(1)}%`;
        document.getElementById("resBudget").innerText = `₹${Math.round(data.budget.predicted_budget_inr).toLocaleString()}`;
        
        const badge = document.getElementById("resBadge");
        if (data.approval.recommendation === "APPROVE") {
          badge.className = "px-2 py-0.5 rounded text-[11px] font-bold bg-emerald-100 text-emerald-800 border border-emerald-300";
          badge.innerText = "APPROVED";
        } else {
          badge.className = "px-2 py-0.5 rounded text-[11px] font-bold bg-rose-100 text-rose-800 border border-rose-300";
          badge.innerText = "CLASH / REJECT";
        }
      } catch (err) {
        showToast("Error running inference");
      }
    }

    // ========================================================================
    // 8. MODEL LIFECYCLE SECTION (/api/mlops/*)
    // ========================================================================
    const esc = (v) => String(v ?? "").replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
    const fmt = (v, d = 4) => (typeof v === "number" ? v.toFixed(d) : "—");
    const short = (v) => (v ? esc(String(v).slice(0, 12)) : "—");
    const when = (t) => {
      if (!t) return "—";
      const d = typeof t === "number" ? new Date(t * (t < 1e12 ? 1000 : 1)) : new Date(t);
      return isNaN(d) ? esc(t) : d.toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"});
    };
    const pill = (text, tone) => {
      const tones = {
        ok: "bg-emerald-50 text-emerald-700 border-emerald-200",
        bad: "bg-rose-50 text-rose-700 border-rose-200",
        info: "bg-sky-50 text-sky-700 border-sky-200",
        muted: "bg-slate-100 text-slate-600 border-slate-200"
      };
      return `<span class="inline-block px-1.5 py-0.5 rounded border font-semibold ${tones[tone] || tones.muted}">${esc(text)}</span>`;
    };
    async function getJson(path) {
      try { const r = await fetch(path); return r.ok ? await r.json() : null; } catch (e) { return null; }
    }

    async function loadMlopsLifecycle() {
      const [champ, cmp, trends, retrain, lineage, gov] = await Promise.all([
        getJson("/api/mlops/champion"), getJson("/api/mlops/comparison"), getJson("/api/mlops/trends"),
        getJson("/api/mlops/retraining"), getJson("/api/mlops/lineage"), getJson("/api/mlops/governance")
      ]);
      renderChampion(champ); renderComparison(cmp); renderTrends(trends);
      renderRetraining(retrain); renderLineage(lineage); renderGovernance(gov);
      document.getElementById("mlopsSource").innerText = trends ? `trends: ${trends.source}` : "";
    }

    function renderChampion(data) {
      const c = data && data.champion;
      if (!c) { document.getElementById("champVersion").innerText = "no champion yet"; return; }
      document.getElementById("champVersion").innerText = `${c.model_name} ${c.version}`;
      document.getElementById("champAuc").innerText = fmt(c.metrics.roc_auc, 3);
      document.getElementById("champF1").innerText = fmt(c.metrics.f1, 3);
      document.getElementById("champAcc").innerText = typeof c.metrics.accuracy === "number" ? `${(c.metrics.accuracy * 100).toFixed(1)}%` : "—";
      document.getElementById("champCommit").innerText = c.commit_id.slice(0, 12);
      document.getElementById("modelCardBox").textContent = data.model_card || "";
    }

    function renderComparison(data) {
      const gate = data && data.gate;
      if (!gate) return;
      const badge = document.getElementById("gateBadge");
      badge.className = `px-2 py-0.5 rounded text-[11px] font-bold border ${gate.passed ? "bg-emerald-100 text-emerald-800 border-emerald-300" : "bg-rose-100 text-rose-800 border-rose-300"}`;
      badge.innerText = gate.bootstrap ? "BOOTSTRAP PASS" : (gate.passed ? "GATE PASSED" : "GATE FAILED");
      document.getElementById("gateReason").innerText = `${gate.challenger_version || ""} vs ${gate.champion_version || "—"}: ${(gate.reasons || []).join("; ")}`;
      document.getElementById("comparisonRows").innerHTML = (gate.rows || []).map((r) => `
        <tr class="border-b border-slate-50"><td class="py-1 font-sans text-slate-600">${esc(r.metric)}</td>
        <td>${esc(r.champion ?? "—")}</td><td>${esc(r.challenger)}</td><td>${esc(r.delta ?? "—")}</td>
        <td>${r.status === "PASS" ? pill("PASS", "ok") : r.status === "FAIL" ? pill("FAIL", "bad") : ""}</td></tr>`).join("");
      const q = (gate.rows || []).filter((r) => ["roc_auc", "f1", "accuracy", "precision", "recall"].includes(r.metric));
      new Chart(document.getElementById("comparisonChart").getContext("2d"), {
        type: "bar",
        data: {
          labels: q.map((r) => r.metric),
          datasets: [
            {label: "Champion", data: q.map((r) => r.champion), backgroundColor: "#2f3542", borderRadius: 2, barPercentage: 0.7},
            {label: "Challenger", data: q.map((r) => r.challenger), backgroundColor: "#4ecdc4", borderRadius: 2, barPercentage: 0.7}
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: {legend: {display: true, labels: {boxWidth: 10, font: {size: 10}}}},
          scales: {x: {grid: {display: false}, ticks: {font: {size: 9}, color: "#64748b"}},
                   y: {min: 0.5, max: 1, ticks: {font: {size: 9}, color: "#94a3b8"}, grid: {color: "#f1f5f9"}}}
        }
      });
    }

    function renderTrends(data) {
      if (!data) return;
      const thr = data.thresholds || {};
      document.getElementById("driftThreshold").innerText = fmt(thr.drift_share_threshold, 2);
      const pts = (data.points || []).filter((p) => typeof p.drift_share === "number");
      if (!pts.length) { document.getElementById("driftLatest").innerText = "no monitoring runs"; return; }
      const last = pts[pts.length - 1];
      document.getElementById("driftLatest").innerText = fmt(last.drift_share, 3);
      document.getElementById("accLatest").innerText = typeof last.current_accuracy === "number" ? `${(last.current_accuracy * 100).toFixed(1)}%` : "pending labels";
      document.getElementById("labelCoverage").innerText = typeof last.label_coverage === "number" ? `${(last.label_coverage * 100).toFixed(0)}%` : "—";
      new Chart(document.getElementById("driftTrendChart").getContext("2d"), {
        type: "line",
        data: {
          labels: pts.map((p) => when(p.timestamp)),
          datasets: [
            {label: "Drift share", data: pts.map((p) => p.drift_share), borderColor: "#ff4757", backgroundColor: "#ff4757", tension: 0.3, pointRadius: 2, yAxisID: "y"},
            {label: "Accuracy", data: pts.map((p) => p.current_accuracy ?? null), borderColor: "#4ecdc4", backgroundColor: "#4ecdc4", tension: 0.3, pointRadius: 2, spanGaps: true, yAxisID: "y"},
            {label: "Threshold", data: pts.map(() => thr.drift_share_threshold), borderColor: "#ced6e0", borderDash: [4, 4], pointRadius: 0, yAxisID: "y"}
          ]
        },
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: {legend: {display: true, labels: {boxWidth: 10, font: {size: 10}}}},
          scales: {x: {grid: {display: false}, ticks: {font: {size: 9}, color: "#64748b", maxTicksLimit: 6}},
                   y: {min: 0, max: 1, ticks: {font: {size: 9}, color: "#94a3b8"}, grid: {color: "#f1f5f9"}}}
        }
      });
    }

    function renderRetraining(data) {
      const items = (data && data.items) || [];
      if (!items.length) return;
      document.getElementById("retrainRows").innerHTML = items.map((r) => `
        <tr class="border-b border-slate-50"><td class="py-1 text-slate-500">${when(r.started_at)}</td>
        <td>${(r.reasons || []).filter(Boolean).map((x) => pill(x.replace("_", " "), "info")).join(" ")}</td>
        <td>${pill(r.status || "—", r.status === "SUCCESS" ? "ok" : r.status === "FAILURE" ? "bad" : "muted")}</td></tr>`).join("");
    }

    function renderLineage(data) {
      const l = data && data.lineage;
      if (!l) { document.getElementById("lineageList").innerHTML = '<div class="text-slate-400 font-sans">No champion yet.</div>'; return; }
      const aim = data.aim_run || {}, run = data.dagster_run || {};
      const rows = [
        ["Model", `${esc(l.model_version)} · ${short(l.model_commit)}`],
        ["Git SHA", short(l.git_sha)],
        ["Data commit", short(l.data_commit)],
        ["Aim run", `${short(l.aim_run_hash)}${aim.available ? " " + pill("found", "ok") : ""}`],
        ["Dagster run", `${short(l.dagster_run_id)}${run.status ? " " + pill(run.status, run.status === "SUCCESS" ? "ok" : "muted") : ""}`],
        ["Artifact", `<span class="break-all">${esc(l.model_uri)}</span>`]
      ];
      document.getElementById("lineageList").innerHTML = rows.map(([k, v]) =>
        `<div class="flex justify-between gap-3 border-b border-slate-50 pb-1"><dt class="font-sans text-slate-400">${k}</dt><dd class="text-right">${v}</dd></div>`).join("");
    }

    function renderGovernance(data) {
      const events = (data && data.audit_log) || [];
      if (!events.length) return;
      const tone = (a) => (a === "promote" || a === "manual_approval" ? "ok" : a === "rollback" || String(a).startsWith("blocked") ? "bad" : "muted");
      document.getElementById("auditRows").innerHTML = events.map((e) => `
        <tr class="border-b border-slate-50 align-top"><td class="py-1 text-slate-500 whitespace-nowrap">${when(e.timestamp)}</td>
        <td>${pill(e.action, tone(e.action))}</td><td class="font-mono">${esc(e.actor)}</td>
        <td class="text-slate-500">${esc(String(e.reason || "").slice(0, 60))}</td></tr>`).join("");
    }

    // ========================================================================
    // 9. REAL DATA: dataset KPIs + charts, live service status, text view
    // ========================================================================
    const PALETTE = ["#4ecdc4", "#2f3542", "#ced6e0", "#ff4757", "#0d9488", "#94a3b8"];
    const num = (v) => (typeof v === "number" ? v.toLocaleString("en-IN") : "—");
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.innerText = v; };

    function donut(canvasId, legendId, share) {
      new Chart(document.getElementById(canvasId).getContext("2d"), {
        type: "pie",
        data: {labels: share.labels, datasets: [{data: share.counts, backgroundColor: PALETTE, borderWidth: 2, borderColor: "#ffffff"}]},
        options: {responsive: true, maintainAspectRatio: false, plugins: {legend: {display: false}}}
      });
      document.getElementById(legendId).innerHTML = share.labels.map((l, i) =>
        `<span class="flex items-center gap-1"><span class="w-2.5 h-2.5 rounded-full" style="background:${PALETTE[i % PALETTE.length]}"></span> ${esc(l)} (${share.percent[i]}%)</span>`).join("");
    }

    async function loadDatasetSummary() {
      const d = await getJson("/api/dataset/summary");
      if (!d) return null;
      const k = d.kpis;
      const fmtDate = (iso) => new Date(iso + "T00:00:00").toLocaleDateString([], {day: "numeric", month: "short", year: "numeric"});
      setText("dataRange", `${fmtDate(d.date_range.start)} – ${fmtDate(d.date_range.end)} · ${num(d.rows)} bookings`);
      if (d.provenance.synthetic) {
        const pill = document.getElementById("provenancePill");
        pill.classList.remove("hidden"); pill.title = d.provenance.note;
      }
      setText("kpiBookings", num(k.bookings));             setText("kpiBookingsSub", `${k.unique_faculty} faculty · ${k.unique_events} events`);
      setText("kpiRegistrations", num(k.registrations));   setText("kpiRegistrationsSub", `avg ${k.avg_registrations} per event`);
      setText("kpiAccepted", num(k.accepted));             setText("kpiAcceptedSub", `${k.acceptance_rate}% of bookings`);
      setText("kpiRejected", num(k.rejected));             setText("kpiRejectedSub", k.top_reject_reason ? `top reason: ${k.top_reject_reason}` : "");
      setText("kpiOvercap", num(k.overcapacity_events));   setText("kpiOvercapSub", "registrations > room capacity");
      setText("activeDays", d.active_days);
      setText("regCopy", `${num(k.bookings)} bookings / ${num(k.registrations)} registrations over`);
      setText("peakDay", `${fmtDate(d.peak.day)} (${d.peak.venue}, ${d.peak.bookings} bookings)`);
      setText("medianFill", `${(k.median_fill_ratio * 100).toFixed(0)}% capacity`);
      setText("catCount", d.categories.labels.length);
      setText("facultyCount", k.unique_faculty);

      new Chart(document.getElementById("registrationsBarChart").getContext("2d"), {
        type: "bar",
        data: {labels: d.timeline.labels, datasets: [{data: d.timeline.registrations,
               backgroundColor: d.timeline.labels.map((_, i) => (i % 2 ? "#4ecdc4" : "#2f3542")), borderRadius: 2, barPercentage: 0.65}]},
        options: {
          responsive: true, maintainAspectRatio: false,
          plugins: {legend: {display: false}, tooltip: {callbacks: {label: (ctx) => ` Registrations: ${num(ctx.parsed.y)} (${d.timeline.bookings[ctx.dataIndex]} bookings)`}}},
          scales: {x: {grid: {display: false}, ticks: {font: {size: 9}, color: "#64748b"}}, y: {display: false, grid: {display: false}}}
        }
      });
      donut("categoryDonutChart", "catLegend", d.categories);
      donut("designationDonutChart", "desigLegend", d.designations);
      return d;
    }

    async function loadServiceStatus() {
      const stats = await getJson("/monitoring/stats");
      if (stats) setText("liveP95", stats.latency_ms.p95 > 0 ? `${stats.latency_ms.p95.toFixed(1)}ms` : "no traffic");
      const reg = await getJson("/api/mlops/registry-status");
      if (reg) {
        const live = reg.backend === "lakefs-server";
        document.getElementById("registryDot").className = `w-2.5 h-2.5 rounded-full ${live ? "bg-emerald-500 animate-pulse" : "bg-amber-400"}`;
        const st = document.getElementById("registryStatus");
        st.className = live ? "text-emerald-700" : "text-amber-700";
        st.innerText = live ? `Live (${reg.repository})` : "Offline store";
      }
      return stats;
    }

    function renderBanner(champ, cmp, risk) {
      const c = champ && champ.champion;
      setText("bannerChampion", c ? `Champion: ${c.model_name} ${c.version} · ${c.commit_id.slice(0, 12)}` : "Champion: none promoted yet");
      const parts = [];
      const gate = cmp && cmp.gate;
      if (gate) parts.push(`beats_champion ${gate.passed ? "PASSED" : "FAILED"} (${gate.challenger_version} vs ${gate.champion_version || "—"})`);
      if (risk && risk.summary) parts.push(`risk checklist ${risk.passed ? "PASSED" : "BLOCKED"} (${risk.summary.PASS} pass / ${risk.summary.WARN} warn / ${risk.summary.FAIL} fail)`);
      setText("bannerGates", parts.length ? parts.join(" · ") : "No champion/challenger evaluation has run yet.");
    }

    function renderTextView(d, stats, champ, cmp, trends, risk) {
      if (!d) return;
      const k = d.kpis, c = champ && champ.champion, line = "=".repeat(80), sub = "-".repeat(80);
      const pts = (trends && trends.points) || [], last = pts[pts.length - 1];
      const rows = [
        "DASHBOARD AUDIT SUMMARY (generated live from the API)", line,
        `Dataset:            ${d.provenance.file} — ${d.provenance.note}`,
        `Time window:        ${d.date_range.start} to ${d.date_range.end} (${d.active_days} active days)`, "",
        "BOOKING KPIs", sub,
        `• Bookings:          ${num(k.bookings)} (${k.unique_faculty} faculty, ${k.unique_events} events)`,
        `• Registrations:     ${num(k.registrations)} (avg ${k.avg_registrations} per event)`,
        `• Accepted:          ${num(k.accepted)} (${k.acceptance_rate}%)    Rejected: ${num(k.rejected)} (top: ${k.top_reject_reason})`,
        `• Over capacity:     ${num(k.overcapacity_events)} events    Rooms unavailable: ${num(k.rooms_unavailable)}`,
        `• Total budget:      ₹${num(k.total_budget_inr)}`, "",
        "CATEGORIES", sub, ...d.categories.labels.map((l, i) => `• ${l.padEnd(18)} ${d.categories.percent[i]}%`), "",
        "MODEL LIFECYCLE", sub,
        `• Champion:          ${c ? `${c.model_name} ${c.version} (lakeFS ${c.commit_id.slice(0, 12)})` : "none promoted yet"}`,
        ...(c ? [`• Champion metrics:  ROC-AUC ${fmt(c.metrics.roc_auc)} | F1 ${fmt(c.metrics.f1)} | Accuracy ${fmt(c.metrics.accuracy)}`] : []),
        `• Gate:              ${cmp && cmp.gate ? (cmp.gate.reasons || []).join("; ") : "not run"}`,
        `• Risk checklist:    ${risk && risk.items ? risk.items.map((i) => `${i.check}=${i.status}`).join(", ") : "not run"}`,
        `• Latest drift:      ${last ? `${fmt(last.drift_share, 3)} (threshold ${fmt(trends.thresholds.drift_share_threshold, 3)})` : "no monitoring runs"}`,
        `• Served P95:        ${stats && stats.latency_ms.p95 > 0 ? stats.latency_ms.p95.toFixed(2) + " ms" : "no traffic yet"} over ${stats ? stats.total_requests : 0} requests`,
        line
      ];
      document.getElementById("rawTextContent").textContent = rows.join(String.fromCharCode(10));
    }

    window.addEventListener("DOMContentLoaded", async () => {
      const [d, stats, champ, cmp, trends, risk] = await Promise.all([
        loadDatasetSummary(), loadServiceStatus(), getJson("/api/mlops/champion"), getJson("/api/mlops/comparison"),
        getJson("/api/mlops/trends"), getJson("/api/mlops/risk")
      ]);
      renderBanner(champ, cmp, risk);
      renderTextView(d, stats, champ, cmp, trends, risk);
      loadMlopsLifecycle();
    });
  </script>
</body>
</html>
"""
