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

    /* Tabs, forms and results */
    #tab-overview .dashboard-card.flex.items-center { gap: 10px; min-width: 0; }
    #tab-overview .dashboard-card.flex.items-center .text-right { min-width: 0; margin-left: auto; }
    #tab-overview .icon-badge { width: 46px; height: 46px; }
    [id^="kpi"]:not([id$="Sub"]) { font-size: clamp(20px, 2vw, 28px) !important; white-space: nowrap; }
    body { background: linear-gradient(180deg, #ecfdf9 0, #f1f5f9 260px); min-height: 100vh; }
    .dashboard-card { border-radius: 14px; }
    .tabs { display: flex; gap: 4px; overflow-x: auto; background: #f1f5f9; padding: 5px; border-radius: 12px; }
    .tabs button { display: flex; align-items: center; gap: 8px; white-space: nowrap; padding: 10px 18px; border-radius: 9px; font-size: 14px; font-weight: 600; color: #475569; }
    .tabs button:hover { color: #0f766e; }
    .tabs button[aria-selected="true"] { background: #fff; color: #0f766e; box-shadow: 0 1px 4px rgba(15, 23, 42, .12); }
    .tab-panel { display: none; }
    .tab-panel.active { display: block; }
    .section-title { font-size: 18px; font-weight: 700; color: #0f172a; }
    .section-sub { font-size: 13px; color: #64748b; margin-top: 2px; }
    #tab-duty form, #tab-duty #dutyResult, #tab-duty #confResult { font-size: 14px; }
    .field { display: flex; flex-direction: column; gap: 6px; font-size: 13px; font-weight: 600; color: #475569; }
    .field input, .field select, #tab-duty input, #tab-duty select, #tab-duty textarea { border: 1px solid #cbd5e1; border-radius: 9px; padding: 10px 12px; font-size: 14px; font-weight: 400; color: #0f172a; background: #fff; }
    input:focus, select:focus, textarea:focus { outline: 2px solid #5eead4; outline-offset: 1px; }
    .chip { font-size: 13px; font-weight: 600; padding: 6px 14px; border-radius: 999px; border: 1px solid #99f6e4; background: #f0fdfa; color: #0f766e; }
    .chip:hover { background: #ccfbf1; }
    .btn-primary { background: #0f766e; color: #fff; font-weight: 700; font-size: 15px; padding: 12px; border-radius: 10px; }
    .btn-primary:hover { background: #115e59; }
    .btn-primary:disabled { opacity: .6; cursor: wait; }
    .empty { display: flex; flex-direction: column; align-items: center; gap: 12px; text-align: center; padding: 48px 12px; color: #64748b; font-size: 14px; }
    .verdict { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; padding: 14px 16px; border-radius: 12px; }
    .verdict.yes { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
    .verdict.review { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
    .verdict.no { background: #fff1f2; color: #9f1239; border: 1px solid #fecdd3; }
    .meter { height: 9px; background: #e2e8f0; border-radius: 99px; overflow: hidden; }
    .meter div { height: 100%; width: 0; transition: width .5s ease; }
    .stat { border: 1px solid #e2e8f0; border-radius: 12px; padding: 12px; display: flex; flex-direction: column; gap: 2px; }
    .stat span { font-size: 12px; color: #64748b; }
    .stat strong { font-size: 20px; color: #0f172a; }
    .stat small { font-size: 11px; color: #94a3b8; }
    .rec { background: #f8fafc; border-left: 3px solid #0d9488; border-radius: 6px; padding: 8px 12px; color: #334155; }
    .sim { font-size: 10px; font-weight: 700; color: #92400e; background: #fffbeb; border: 1px solid #fde68a; border-radius: 99px; padding: 2px 8px; vertical-align: middle; }
    table.psi { width: 100%; border-collapse: separate; border-spacing: 2px; font-size: 12px; }
    table.psi th { font-weight: 600; color: #64748b; text-align: center; padding: 3px; }
    table.psi td { text-align: center; padding: 3px 6px; border-radius: 4px; font-variant-numeric: tabular-nums; }
    table.psi td:first-child, table.psi th:first-child { text-align: left; white-space: nowrap; }
    .psi-ok { background: #d1fae5; color: #065f46; }
    .psi-watch { background: #fef3c7; color: #92400e; }
    .psi-bad { background: #fecdd3; color: #9f1239; font-weight: 700; }
    .slot { display: flex; flex-direction: column; gap: 3px; border-radius: 12px; padding: 12px; border: 2px dashed; font-size: 13px; opacity: .75; }
    .slot small { font-size: 11px; color: #475569; }
    .slot-blue { border-color: #60a5fa; background: #eff6ff; color: #1d4ed8; }
    .slot-green { border-color: #4ade80; background: #f0fdf4; color: #15803d; }
    .slot-live { border-style: solid; opacity: 1; box-shadow: 0 2px 10px rgba(15, 23, 42, .12); }
    .btn-danger { background: #be123c; color: #fff; font-weight: 700; font-size: 14px; padding: 10px; border-radius: 10px; }
    .btn-danger:hover { background: #9f1239; }
    button:disabled { opacity: .45; cursor: not-allowed; }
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
        </h1>
        <div class="mt-2.5 flex flex-wrap items-center gap-2">
          <button onclick="toggleTextView()" id="toggleViewBtn" class="btn-olive">
            <i class="fa-solid fa-list-check text-xs"></i>
            <span>Switch to Text View</span>
          </button>
          
          <button onclick="showTab('book')" class="text-xs font-semibold px-3 py-1.5 bg-slate-100 hover:bg-slate-200 text-slate-700 rounded border border-slate-300 transition flex items-center gap-1.5">
            <i class="fa-solid fa-wand-magic-sparkles text-teal-600"></i>
            <span>Book an Event</span>
          </button>
          <a href="/demo" class="text-xs font-semibold px-3 py-1.5 bg-amber-50 hover:bg-amber-100 text-amber-900 rounded border border-amber-300 transition flex items-center gap-1.5"><i class="fa-solid fa-flask"></i><span>Simulator</span></a>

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

      <nav class="tabs" role="tablist">
        <button type="button" role="tab" data-tab="overview" onclick="showTab('overview')"><i class="fa-solid fa-chart-pie"></i><span>Overview</span></button>
        <button type="button" role="tab" data-tab="book" onclick="showTab('book')"><i class="fa-solid fa-calendar-plus"></i><span>Book an Event</span></button>
        <button type="button" role="tab" data-tab="duty" onclick="showTab('duty')"><i class="fa-solid fa-user-group"></i><span>Teacher Duty</span></button>
        <button type="button" role="tab" data-tab="models" onclick="showTab('models')"><i class="fa-solid fa-cubes"></i><span>Models</span></button>
        <button type="button" role="tab" data-tab="live" onclick="showTab('live'); loadLive()"><i class="fa-solid fa-satellite-dish"></i><span>Live</span></button>
        <button type="button" role="tab" data-tab="drift" onclick="showTab('drift')"><i class="fa-solid fa-wave-square"></i><span>Drift</span></button>
        <button type="button" role="tab" data-tab="deploy" onclick="showTab('deploy'); loadDeployments()"><i class="fa-solid fa-code-branch"></i><span>Deployments</span></button>
        <button type="button" role="tab" data-tab="mlops" onclick="showTab('mlops')"><i class="fa-solid fa-diagram-project"></i><span>MLOps</span></button>
      </nav>

      <button type="button" id="liveTicker" class="hidden w-full text-left dashboard-card px-4 py-2.5 mb-4 text-sm flex items-center gap-2 transition" onclick="showTab('live'); loadLive()">
        <i class="fa-solid fa-satellite-dish text-teal-600"></i><span id="tickerText" class="flex-1" aria-live="polite"></span><span class="text-teal-700 font-semibold shrink-0">Open Live →</span>
      </button>

      <section class="tab-panel space-y-5" id="tab-overview">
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
          <button onclick="showTab('book')" class="px-4 py-2 bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold text-xs rounded-lg shadow-sm transition">
            <i class="fa-solid fa-play mr-1.5"></i> Book an Event
          </button>
          <a href="/registry/kubeflow" target="_blank" class="px-3.5 py-2 bg-slate-800 hover:bg-slate-700 text-white text-xs font-semibold rounded-lg border border-slate-700 transition">
            View KFMR JSON
          </a>
        </div>
      </div>
      </section>

      <section class="tab-panel space-y-5" id="tab-book">
      <div class="grid grid-cols-1 lg:grid-cols-5 gap-5">
        <div class="dashboard-card p-6 lg:col-span-3">
          <h2 class="section-title">Book an Event</h2>
          <p class="section-sub">Checks a venue request with the approval, attendance and budget models. Nothing is reserved or saved.</p>
          <div class="flex flex-wrap gap-2 my-4">
            <span class="text-xs font-semibold text-slate-500 self-center">Try:</span>
            <button type="button" onclick="loadScenario('cultural')" class="chip">Cultural night</button>
            <button type="button" onclick="loadScenario('hackathon')" class="chip">Tech hackathon</button>
            <button type="button" onclick="loadScenario('clash')" class="chip">Double-booked room</button>
          </div>
          <form id="simForm" onsubmit="runLiveSimulation(event)" class="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label class="field sm:col-span-2">Event name<input id="inpName" value="RVCE Tech Symposium" required></label>
            <label class="field">Category<select id="inpCategory"><option value="cultural">Cultural</option><option value="technical" selected>Technical</option><option value="academic">Academic</option><option value="sports">Sports</option><option value="fun_club">Fun club</option></select></label>
            <label class="field">Priority<select id="inpType"><option>Normal</option><option selected>Important</option><option>Very important</option></select></label>
            <label class="field sm:col-span-2">Venue<select id="inpVenue"></select></label>
            <label class="field">Event date<input id="inpDate" type="date" required></label>
            <label class="field">Start time<input id="inpTime" type="time" value="14:00" required></label>
            <label class="field">Duration (minutes)<input type="number" id="inpDuration" value="120" min="15" max="720" required></label>
            <label class="field">Days of notice<input type="number" id="inpLeadDays" value="14" min="0" max="180" required></label>
            <label class="field">Organising faculty<select id="inpFaculty"><option>Professor</option><option selected>Associate Professor</option><option>Assistant Professor</option></select></label>
            <label class="field">Overlapping bookings for this room<input type="number" id="inpClashes" value="0" min="0" max="10" required></label>
            <button type="submit" id="simButton" class="btn-primary sm:col-span-2">Check this booking</button>
          </form>
        </div>

        <div class="dashboard-card p-6 lg:col-span-2 self-start">
          <h2 class="section-title">Result</h2>
          <div id="simEmpty" class="empty"><i class="fa-regular fa-calendar-check text-3xl text-teal-500"></i><p>Fill in the request and press <strong>Check this booking</strong>.</p></div>
          <div id="simResult" class="hidden space-y-4">
            <div id="resBadge" class="verdict"></div>
            <p id="resExplain" class="text-sm text-slate-600"></p>
            <div><div class="flex justify-between text-sm mb-1"><span class="text-slate-500">Approval probability</span><strong id="resProb"></strong></div><div class="meter"><div id="resProbBar"></div></div></div>
            <div class="grid grid-cols-2 gap-3">
              <div class="stat"><span>Expected turnout</span><strong id="resAttendance"></strong><small id="resBracket"></small></div>
              <div class="stat"><span>Suggested budget</span><strong id="resBudget"></strong><small id="resRange"></small></div>
            </div>
            <div><div class="flex justify-between text-sm mb-1"><span class="text-slate-500">Venue fill</span><strong id="resFill"></strong></div><div class="meter"><div id="resFillBar"></div></div></div>
            <ul id="resRecs" class="space-y-2 text-sm"></ul>
          </div>
        </div>
      </div>
      </section>

      <section class="tab-panel space-y-5" id="tab-duty">
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div class="dashboard-card p-5">
            <h2 class="text-base font-bold text-slate-800">Teacher Duty Assignment</h2>
            <p class="text-xs text-slate-500 mb-3">Ranks the department's own teachers. Allot saves a duty here; nothing is sent.</p>
            <p id="demoTeachers" class="hidden text-xs font-semibold text-amber-800 bg-amber-50 border border-amber-200 rounded px-2 py-1 mb-3">Demo: placeholder teacher names, not real people.</p>
            <p id="privateNames" class="hidden text-xs font-semibold text-rose-800 bg-rose-50 border border-rose-200 rounded px-2 py-1 mb-3">Private preview with real teacher names. Do not share or publish.</p>
            <form onsubmit="rankTeachers(event)" class="grid grid-cols-2 gap-2 text-xs">
              <input id="dutyEvent" value="Tech Symposium" placeholder="Event name" class="border border-slate-300 rounded p-1.5">
              <select id="dutyRole" class="border border-slate-300 rounded p-1.5 bg-white"><option>Event coordinator</option><option>Venue in-charge</option><option>Judge</option><option>Registration desk</option><option>Discipline duty</option></select>
              <input id="dutyBy" placeholder="Allotted by (optional: your name)" class="col-span-2 border border-slate-300 rounded p-1.5">
              <select id="dutyDept" required class="col-span-2 border border-slate-300 rounded p-1.5 bg-white"></select>
              <select id="dutyCategory" class="border border-slate-300 rounded p-1.5 bg-white"><option value="technical">Technical</option><option value="academic">Academic</option><option value="cultural">Cultural</option><option value="sports">Sports</option><option value="fun_club">Fun club</option></select>
              <select id="dutyType" class="border border-slate-300 rounded p-1.5 bg-white"><option>Normal</option><option selected>Important</option><option>Very important</option></select>
              <input id="dutyDate" type="date" required class="border border-slate-300 rounded p-1.5">
              <input id="dutyTime" value="2:00pm" required class="border border-slate-300 rounded p-1.5">
              <label>Minutes<input id="dutyDuration" type="number" value="120" min="15" max="720" class="w-full border border-slate-300 rounded p-1.5"></label>
              <label>Expected students<input id="dutyAttendance" type="number" value="150" min="1" class="w-full border border-slate-300 rounded p-1.5"></label>
              <label class="col-span-2">Show<select id="dutyTop" class="w-full border border-slate-300 rounded p-1.5 bg-white"><option value="100" selected>Every available teacher of the department</option><option value="10">Top 10</option><option value="5">Top 5</option></select></label>
              <button class="col-span-2 py-2 bg-teal-600 hover:bg-teal-700 text-white font-bold rounded">Suggest teachers</button>
            </form>
            <div id="dutyResult" class="mt-3 text-xs"></div>
          </div>

          <div class="dashboard-card p-5">
            <h2 class="text-base font-bold text-slate-800">Conference Team</h2>
            <p class="text-xs text-slate-500 mb-3">Picks the department from the title, then a team by role. Nothing is saved until you allot it.</p>
            <form onsubmit="planConference(event)" class="grid grid-cols-2 gap-2 text-xs">
              <input id="confTitle" required minlength="5" value="IEEE International Conference on VLSI Design and Embedded Systems" class="col-span-2 border border-slate-300 rounded p-1.5">
              <textarea id="confDesc" rows="2" class="col-span-2 border border-slate-300 rounded p-1.5">Paper presentations and keynotes on low-power VLSI, SoC design and embedded systems.</textarea>
              <select id="confFormat" class="border border-slate-300 rounded p-1.5 bg-white"><option value="international_conference">International conference</option><option value="national_conference">National conference</option><option value="workshop">Workshop</option><option value="faculty_development_programme">Faculty development programme</option><option value="symposium">Symposium</option><option value="hackathon">Hackathon</option><option value="guest_lecture">Guest lecture</option><option value="student_project_expo">Student project expo</option></select>
              <input id="confSponsor" value="IEEE" placeholder="Sponsor" class="border border-slate-300 rounded p-1.5">
              <input id="confDate" type="date" required class="border border-slate-300 rounded p-1.5">
              <input id="confTime" value="9:00am" required class="border border-slate-300 rounded p-1.5">
              <label>Minutes<input id="confDuration" type="number" value="480" min="15" max="1440" class="w-full border border-slate-300 rounded p-1.5"></label>
              <label>Expected attendees<input id="confAttendance" type="number" value="450" min="1" class="w-full border border-slate-300 rounded p-1.5"></label>
              <label class="col-span-2">Team size (teachers beyond the named roles join the organising committee)<input id="confSize" type="number" value="15" min="1" max="60" class="w-full border border-slate-300 rounded p-1.5"></label>
              <select id="confDept" class="col-span-2 border border-slate-300 rounded p-1.5 bg-white"></select>
              <button class="col-span-2 py-2 bg-teal-600 hover:bg-teal-700 text-white font-bold rounded">Assign team</button>
            </form>
            <div id="confResult" class="mt-3 text-xs"></div>
          </div>
        </div>
        <div class="dashboard-card p-5 overflow-x-auto">
          <h3 class="font-bold text-slate-800">Allotted duties</h3>
          <p class="section-sub mb-3">Saved on this machine. Later suggestions count these duties. E-mail goes out only when you press a mail button and confirm. The name under “Allotted by” is recorded; left empty, it shows “Dashboard user”.</p>
          <div id="mailStatus"></div>
          <div id="allotDetail"></div>
          <div id="allotRoster" class="text-sm"></div>
        </div>
      </section>

      <section class="tab-panel space-y-5" id="tab-models">
      <!-- 5. ALL MODELS: catalogue, event booking, teacher duty assignment -->
      <div id="allModels" class="space-y-4">
        <div class="flex items-center justify-between">
          <h2 class="text-base font-bold text-slate-800">All Models <span class="font-normal text-slate-500 text-sm">(holdout metrics · sample data)</span></h2>
        </div>
        <div id="modelCards" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4"></div>

        <div class="dashboard-card p-5 overflow-x-auto">
          <h2 class="text-base font-bold text-slate-800 mb-3">Booking Approval · Algorithm Comparison</h2>
          <table class="w-full text-[11px] font-mono"><thead><tr class="text-slate-400 text-left border-b border-slate-100"><th class="py-1 font-sans">Algorithm</th><th>ROC-AUC</th><th>F1</th><th>Accuracy</th><th>Significantly better</th></tr></thead><tbody id="zooRows"></tbody></table>
        </div>
      </div>
      </section>

      <section class="tab-panel space-y-5" id="tab-live">
        <div><h2 class="section-title">Live drift, retraining and blue-green release</h2>
          <p class="section-sub">Updates by itself whenever a request is made in this dashboard. Use <strong>Book an Event</strong> or <strong>Teacher Duty</strong>, or stream generated test bookings.</p></div>
        <div id="liveUnavailable" class="hidden dashboard-card p-5 text-sm text-slate-500">Live controls are available only on the machine running the app.</div>
        <div id="liveBody" class="space-y-5">
          <div class="dashboard-card p-5 space-y-3">
            <div><h3 class="font-bold text-slate-800">Your requests, as they happen</h3><p class="section-sub">Each one is compared with past data at once. Drift charts below need 100 bookings; teacher requests do not change the booking models' drift.</p></div>
            <div id="activityCounts" class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3"></div>
            <div id="activityFeed" class="space-y-2 max-h-80 overflow-auto"></div>
          </div>
          <div class="dashboard-card p-5 flex flex-wrap items-end gap-3">
            <label class="field">Test booking stream<select id="liveScenario"><option value="auto">Automatic: conditions change over time</option></select></label>
            <label class="field">Strength of change<select id="liveSeverity"><option value="0.3">30%</option><option value="0.5" selected>50%</option><option value="0.8">80%</option></select></label>
            <button type="button" id="liveStream" class="btn-primary px-5" onclick="toggleStream()">Start stream</button>
            <button type="button" class="chip" onclick="resetLive()">Clear live window</button>
            <span id="liveCounts" class="text-sm text-slate-500"></span>
          </div>
          <div id="liveAlert" class="hidden verdict review"></div>
          <div id="liveKpis" class="grid grid-cols-2 lg:grid-cols-4 gap-3"></div>
          <div class="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <div class="dashboard-card p-5"><h3 class="font-bold text-slate-800">Data drift over time</h3><p class="section-sub">Highest PSI of any input; above 0.25 is significant.</p><div class="relative h-[240px]"><canvas id="liveDriftChart"></canvas></div></div>
            <div class="dashboard-card p-5"><h3 class="font-bold text-slate-800">Model drift over time</h3><p class="section-sub">Error relative to the starting error (1.0 = unchanged).</p><div class="relative h-[240px]"><canvas id="liveModelChart"></canvas></div></div>
          </div>
          <div class="dashboard-card p-5"><h3 class="font-bold text-slate-800 mb-2">Drift by input</h3><div id="liveInputs" class="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-1"></div></div>
          <div class="dashboard-card p-5 space-y-3">
            <div><h3 class="font-bold text-slate-800">Booking models: blue-green</h3><p class="section-sub">Retrains on the dataset plus new bookings. Only models that beat the live one (and pass fairness) are released: 10% → 50% → 100%, rolled back on errors.</p></div>
            <div id="liveSlots" class="grid grid-cols-2 gap-3"></div>
            <div class="grid grid-cols-1 md:grid-cols-3 gap-3"><label class="field">Your name<input id="liveOperator"></label><label class="field md:col-span-2">Reason<input id="liveReason" placeholder="Why release or roll back?"></label></div>
            <div class="flex flex-wrap gap-2"><button type="button" id="liveRelease" class="btn-primary px-5 !text-sm" onclick="liveAction('release')">Retrain and release</button><button type="button" id="liveRollback" class="btn-danger px-5" onclick="liveAction('rollback')">Roll back</button></div>
            <pre id="liveLog" class="text-xs bg-slate-900 text-slate-100 rounded-lg p-3 max-h-64 overflow-auto whitespace-pre-wrap">No release has run since the dashboard started.</pre>
          </div>
        </div>
      </section>

      <section class="tab-panel space-y-5" id="tab-drift">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div><h2 class="section-title">Data drift and model drift</h2><p class="section-sub" id="driftGenerated">Loading…</p></div>
          <a href="http://127.0.0.1:8085" target="_blank" rel="noopener" class="btn-primary px-4 !text-sm"><i class="fa-solid fa-arrow-up-right-from-square mr-1"></i>Open Evidently (project rvce-drift-analysis)</a>
        </div>

        <div class="dashboard-card p-5">
          <h3 class="font-bold text-slate-800">Live requests</h3>
          <p class="section-sub mb-3">Latest Dagster monitoring run on predictions logged by this app.</p>
          <div id="driftLive" class="grid grid-cols-1 sm:grid-cols-2 gap-3"></div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-5 gap-5">
          <div class="dashboard-card p-5 lg:col-span-2 overflow-x-auto">
            <h3 class="font-bold text-slate-800">Data drift between editions</h3>
            <p class="section-sub mb-3">PSI against 2024. Under 0.10 stable, over 0.25 significant. Calendar columns excluded.</p>
            <div id="driftEditions"></div>
          </div>
          <div class="dashboard-card p-5 lg:col-span-3 overflow-x-auto">
            <h3 class="font-bold text-slate-800">Data drift scenarios <span class="sim">SIMULATED</span></h3>
            <p class="section-sub mb-3">Held-out rows deliberately changed by 50%. Cost inflation changes no input, so it stays invisible here.</p>
            <div id="driftSimulated"></div>
          </div>
        </div>

        <div class="dashboard-card p-5">
          <h3 class="font-bold text-slate-800">Model drift between editions</h3>
          <p class="section-sub mb-3">Trained on 2024 (the 2024 point is cross-validated). Axes are zoomed.</p>
          <div class="grid grid-cols-1 md:grid-cols-3 gap-4" id="driftModelCharts"></div>
        </div>

        <div class="dashboard-card p-5">
          <h3 class="font-bold text-slate-800">Teacher models</h3>
          <p class="section-sub mb-3">Fitted on 2023 events and tested on 2024 and 2025. Axes are zoomed.</p>
          <div class="grid grid-cols-1 md:grid-cols-2 gap-4" id="driftTeacherCharts"></div>
        </div>

        <div class="dashboard-card p-5">
          <h3 class="font-bold text-slate-800">Model drift as change grows <span class="sim">SIMULATED</span></h3>
          <p class="section-sub mb-3">The dashed line is the retraining limit: 1.2 times the starting error.</p>
          <div class="grid grid-cols-1 md:grid-cols-2 gap-4" id="driftCurveCharts"></div>
        </div>
      </section>

      <section class="tab-panel space-y-5" id="tab-deploy">
        <div>
          <h2 class="section-title">Blue-green deployments</h2>
          <p class="section-sub">Local containers. A new release takes the idle colour and receives 10% → 50% → 100% of traffic; the old colour is kept for rollback.</p>
        </div>
        <div class="dashboard-card p-5 grid grid-cols-1 md:grid-cols-3 gap-4">
          <label class="field">Your name<input id="depOperator" placeholder="Required for any action"></label>
          <label class="field md:col-span-2">Reason<input id="depReason" placeholder="Why are you doing this? (required)"></label>
        </div>
        <div id="depEnvs" class="grid grid-cols-1 lg:grid-cols-3 gap-4"></div>
        <div class="dashboard-card p-5">
          <div class="flex items-center justify-between mb-2"><h3 class="font-bold text-slate-800">Activity</h3><span id="depJobState" class="text-sm text-slate-500"></span></div>
          <pre id="depLog" class="text-xs bg-slate-900 text-slate-100 rounded-lg p-3 max-h-64 overflow-auto whitespace-pre-wrap">Nothing has run since the dashboard started.</pre>
        </div>
      </section>

      <section class="tab-panel space-y-5" id="tab-mlops">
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
              <h2 class="text-base font-bold text-slate-800" id="champHeading">Current Champion</h2>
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
              <button id="modelCardToggle" onclick="document.getElementById('modelCardBox').classList.toggle('hidden')" class="text-teal-700 font-semibold hover:underline">View Model Card</button>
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
              <tbody id="retrainRows"><tr><td colspan="3" class="py-2 text-slate-400">No training runs recorded in Dagster yet.</td></tr></tbody>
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
      </section>

      <p class="text-[11px] text-slate-400 text-center mt-4">Demo project: booking and event records are generated sample data.</p>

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
    function showTab(name) {
      if (!document.getElementById("tab-" + name)) name = "overview";
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
      document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
      history.replaceState(null, "", "#" + name);
    }

    // Venue name, room number, seats
    const VENUES = [["Main Stage", 100, 1500], ["IEM Auditorium", 101, 350], ["Civil Sem. Hall", 102, 160], ["ECE Sem.-Hall", 103, 180],
      ["ISE Sem. Hall", 104, 160], ["ET Sem. Hall", 105, 140], ["MCA & BT Sem. Hall", 106, 150], ["Chem Sem. Hall", 107, 120],
      ["ME Sem. Hall", 108, 130], ["BT Quadrangle", 109, 300], ["DTL Huddle", 111, 120], ["Video Room", 112, 60],
      ["CV-114 Classroom", 114, 60], ["Memorial Lane", 115, 250], ["Civil Dept Stretch", 116, 600], ["NCC Training Ground", 117, 500]];
    const isoInDays = (n) => new Date(Date.now() + n * 86400000).toISOString().slice(0, 10);

    function initBookingForm() {
      document.getElementById("inpVenue").innerHTML = VENUES.map(([n, r, c]) => `<option value="${r}">${n} (${c} seats)</option>`).join("");
      document.getElementById("inpVenue").value = "101";
      document.getElementById("inpDate").value = isoInDays(14);
    }

    function loadScenario(type) {
      const s = {
        cultural: ["Ashtrang Cultural Night", "cultural", "Very important", 100, "18:00", 180, 21, 0],
        hackathon: ["24-hour Tech Hackathon", "technical", "Very important", 111, "09:00", 720, 14, 0],
        clash: ["Gaming Meet-up", "fun_club", "Normal", 112, "15:00", 90, 1, 3]
      }[type];
      ["inpName", "inpCategory", "inpType", "inpVenue", "inpTime", "inpDuration", "inpLeadDays", "inpClashes"]
        .forEach((id, i) => { document.getElementById(id).value = s[i]; });
    }

    async function runLiveSimulation(e) {
      e.preventDefault();
      const get = (id) => document.getElementById(id).value;
      const venue = VENUES.find((v) => String(v[1]) === get("inpVenue"));
      const date = get("inpDate");
      const submitted = new Date(new Date(date + "T00:00:00Z") - Number(get("inpLeadDays")) * 86400000).toISOString().slice(0, 10);
      const button = document.getElementById("simButton");
      button.disabled = true; button.innerText = "Checking…";
      try {
        const d = await postJson("/predict/all", {event_name: get("inpName"), request_date: date, submitted_date: submitted,
          requested_time: get("inpTime"), duration_min: Number(get("inpDuration")), room_no: venue[1], room_capacity: venue[2],
          category: get("inpCategory"), event_type: get("inpType"), faculty_designation: get("inpFaculty"),
          earlier_clash_count: Number(get("inpClashes"))});
        renderDecision(d, venue);
      } catch (err) {
        showToast(err.message || "Could not check the booking");
      } finally {
        button.disabled = false; button.innerText = "Check this booking";
      }
    }

    function renderDecision(d, venue) {
      const a = d.approval_evaluation, att = d.attendance_forecast, b = d.budget_allocation, cap = d.capacity_analysis;
      const ok = a.decision === "ACCEPT";
      const rupees = (v) => "₹" + Math.round(v).toLocaleString("en-IN");
      const bar = (id, ratio, good) => { const el = document.getElementById(id); el.style.width = Math.min(100, ratio * 100) + "%"; el.style.background = good ? "#0d9488" : "#e11d48"; };
      document.getElementById("simEmpty").classList.add("hidden");
      document.getElementById("simResult").classList.remove("hidden");
      const badge = document.getElementById("resBadge");
      const clash = a.is_clash_detected;
      const [tone, icon, words] = clash ? ["review", "fa-triangle-exclamation", "Needs review: this room already has overlapping requests"]
        : ok ? ["yes", "fa-circle-check", "Likely to be approved"] : ["no", "fa-circle-xmark", "Likely to be rejected"];
      badge.className = "verdict " + tone;
      badge.innerHTML = `<i class="fa-solid ${icon}"></i> ${words} · ${esc(venue[0])}`;
      setText("resExplain", clash ? `The model alone would ${ok ? "approve" : "reject"} this. Confirm the room is free before approving.` : a.explanation);
      setText("resProb", (a.approval_probability * 100).toFixed(1) + "%");
      bar("resProbBar", a.approval_probability, ok);
      setText("resAttendance", Math.round(att.predicted_attendance) + " students");
      setText("resBracket", att.turnout_bracket);
      setText("resBudget", rupees(b.estimated_budget_inr));
      setText("resRange", `${rupees(b.budget_range_lower)} – ${rupees(b.budget_range_upper)}`);
      setText("resFill", `${Math.round(cap.fill_ratio * 100)}% · ${cap.capacity_status}`);
      bar("resFillBar", cap.fill_ratio, cap.fill_ratio <= 1);
      document.getElementById("resRecs").innerHTML = d.recommendations.map((r) => `<li class="rec">${esc(r)}</li>`).join("");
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
      const risk = await getJson("/api/mlops/risk");
      renderChampion(champ); renderComparison(cmp); renderTrends(trends);
      renderRetraining(retrain); renderLineage(lineage); renderGovernance(gov);
      if (!(champ && champ.champion)) renderUnpromoted(cmp, risk);
      document.getElementById("mlopsSource").innerText = trends ? `trends: ${trends.source}` : "";
    }

    function renderChampion(data) {
      const c = data && data.champion;
      if (!c) return;
      document.getElementById("champVersion").innerText = `${c.model_name} ${c.version}`;
      document.getElementById("champAuc").innerText = fmt(c.metrics.roc_auc, 3);
      document.getElementById("champF1").innerText = fmt(c.metrics.f1, 3);
      document.getElementById("champAcc").innerText = typeof c.metrics.accuracy === "number" ? `${(c.metrics.accuracy * 100).toFixed(1)}%` : "—";
      document.getElementById("champCommit").innerText = c.commit_id.slice(0, 12);
      document.getElementById("modelCardBox").textContent = data.model_card || "";
    }

    // No champion in the registry: show the real candidate and why it has not been promoted.
    function renderUnpromoted(cmp, risk) {
      const c = cmp && cmp.challenger;
      const failed = ((risk && risk.items) || []).filter((i) => i.status === "FAIL");
      const why = failed.map((i) => i.detail).join("; ");
      setText("champVersion", failed.length ? "none: promotion blocked" : "none promoted yet");
      document.getElementById("modelCardToggle").classList.add("hidden");
      if (!c) return;
      setText("champHeading", `Candidate ${c.version} (not promoted)`);
      setText("champAuc", fmt(c.metrics.roc_auc, 3));
      setText("champF1", fmt(c.metrics.f1, 3));
      setText("champAcc", `${(c.metrics.accuracy * 100).toFixed(1)}%`);
      setText("champCommit", c.commit_id.slice(0, 12));
      if (failed.length) {
        const badge = document.getElementById("gateBadge");
        badge.className = "px-2 py-0.5 rounded text-[11px] font-bold border bg-rose-100 text-rose-800 border-rose-300";
        badge.innerText = "BLOCKED BY RISK CHECKS";
        setText("gateReason", `${c.version} passed the metric gate (there is no champion to compare with), but is not promoted: ${why}.`);
      }
      const rows = [["Model", `${esc(c.version)} · ${short(c.commit_id)} ${pill("candidate", "info")}`], ["Git SHA", short(c.git_sha)],
        ["Data commit", short(c.data_commit)], ["Aim run", short(c.aim_run_hash)], ["Dagster run", short(c.dagster_run_id)],
        ["Artifact", `<span class="break-all">${esc(c.uri)}</span>`]];
      document.getElementById("lineageList").innerHTML = rows.map(([k, v]) =>
        `<div class="flex justify-between gap-3 border-b border-slate-50 pb-1"><dt class="font-sans text-slate-400">${k}</dt><dd class="text-right">${v}</dd></div>`).join("");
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
      document.getElementById("driftLatest").innerText = `${fmt(last.drift_share, 3)} on ${when(last.timestamp)}`;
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

    // ========================================================================
    // 10. ALL MODELS: catalogue, teacher duty ranking, conference team
    // ========================================================================
    const val = (id) => document.getElementById(id).value;
    const box = (id, html) => { document.getElementById(id).innerHTML = html; };
    async function postJson(path, body) {
      const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
      const data = await r.json();
      if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Please check the form values.");
      if (path !== "/api/live/batch") loadActivity();
      return data;
    }
    const peopleTable = (head, rows) => `<table class="w-full"><thead><tr class="text-slate-400 text-left border-b border-slate-100">${head.map((h) => `<th class="py-1">${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr class="border-b border-slate-50">${r.map((c) => `<td class="py-1">${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;

    const scroller = (html) => `<div class="max-h-96 overflow-auto">${html}</div>`;
    let rankedFor = null, teamShown = null;          // the event exactly as it was when the list was made

    async function rankTeachers(e) {
      e.preventDefault();
      box("dutyResult", "Ranking…");
      try {
        const asked = {...dutyRequest(), top_k: Number(val("dutyTop"))};
        const d = await postJson("/api/duty/rank", asked);
        rankedFor = asked;
        box("dutyResult", `<p class="mb-1 text-slate-500">${d.candidates_considered} teachers available, ${d.excluded_count} excluded (clash or monthly limit). Showing ${d.ranking.length}.</p>` +
          scroller(`<table class="w-full"><thead><tr class="text-slate-400 text-left border-b border-slate-100"><th><input type="checkbox" aria-label="Select all" onclick="document.querySelectorAll('.pick').forEach((c) => c.checked = this.checked)"></th><th>#</th><th>Teacher</th><th>Score</th><th>Duties (30 days)</th><th></th></tr></thead><tbody>${d.ranking.map((t) =>
            `<tr class="border-b border-slate-50"><td><input type="checkbox" class="pick" value="${Number(t.faculty_id)}" aria-label="Select ${esc(t.name)}"></td><td class="py-1">${t.rank}</td><td>${esc(t.name)}</td><td>${t.score.toFixed(3)}</td><td>${t.load_30d}</td><td><button type="button" class="chip" onclick="allotTeacher(${Number(t.faculty_id)})">Allot</button></td></tr>`).join("")}</tbody></table>`) +
          `<button type="button" class="btn-primary w-full mt-2 !text-xs" onclick="allotSelected()">Allot all selected</button>`);
      } catch (err) { box("dutyResult", `<span class="text-rose-700">${esc(err.message)}</span>`); }
    }

    async function planConference(e) {
      e.preventDefault();
      box("confResult", "Planning…");
      try {
        const asked = {title: val("confTitle"), description: val("confDesc"), format: val("confFormat"),
          sponsor: val("confSponsor"), department: val("confDept") || null, event_date: val("confDate"), start_time: val("confTime"),
          duration_min: Number(val("confDuration")), expected_attendance: Number(val("confAttendance")), team_size: Number(val("confSize")) || null};
        const d = await postJson("/api/duty/conference", asked);
        const guess = d.routing.map((r) => `${esc(r.department)} ${(r.probability * 100).toFixed(0)}%`).join(" · ");
        teamShown = null;
        if (!d.department) { box("confResult", `<p class="text-amber-800">The router is not confident enough. Choose a department.</p><p class="text-slate-500">${guess}</p>`); return; }
        teamShown = {...asked, ...d};
        const role = (r) => r.replaceAll("_", " ");
        box("confResult", `<p class="mb-1">Department: <strong>${esc(d.department)}</strong> · ${d.team.length} of ${d.available} available teachers</p><p class="mb-1 text-slate-500">Router: ${guess}</p>` +
          scroller(`<table class="w-full"><thead><tr class="text-slate-400 text-left border-b border-slate-100"><th></th><th class="py-1">Role</th><th>Teacher</th><th>Score</th><th>Experience</th><th>Duties (30 days)</th></tr></thead><tbody>${d.team.map((m) =>
            `<tr class="border-b border-slate-50"><td><input type="checkbox" class="member" value="${Number(m.faculty_id)}" checked aria-label="Include ${esc(m.name)}"></td><td class="py-1">${esc(role(m.role))}</td><td>${esc(m.name)}</td><td>${m.score.toFixed(3)}</td><td>${m.years_experience} yrs</td><td>${m.load_30d}</td></tr>`).join("")}</tbody></table>`) +
          (d.unfilled.length ? `<p class="text-amber-800 mt-1">Unfilled: ${esc(d.unfilled.join(", "))}</p>` : "") +
          (d.team.length ? `<button type="button" class="btn-primary w-full mt-2 !text-xs" onclick="allotConference()">Allot selected team</button>` : ""));
      } catch (err) { box("confResult", `<span class="text-rose-700">${esc(err.message)}</span>`); }
    }

    async function loadAllModels() {
      const today = new Date(Date.now() + 14 * 86400000).toISOString().slice(0, 10);
      document.getElementById("dutyDate").value = today;
      document.getElementById("confDate").value = today;
      const [cat, depts] = await Promise.all([getJson("/api/models/catalog"), getJson("/api/duty/departments")]);
      const options = (depts || []).map((d) => `<option>${esc(d)}</option>`).join("");
      box("dutyDept", options || '<option value="">Teacher data is available on the local machine only</option>');
      box("confDept", '<option value="">Department: let the router decide</option>' + options);
      const source = await getJson("/api/duty/source");
      if (source && source.placeholder_teachers) document.getElementById("demoTeachers").classList.remove("hidden");
      if (source && source.private_preview_names) document.getElementById("privateNames").classList.remove("hidden");
      if (!cat) return;
      box("modelCards", cat.models.map((m) => `<div class="dashboard-card p-4"><div class="font-bold text-sm text-slate-800">${esc(m.name)}</div>
        <div class="text-[11px] text-slate-500 mb-2">${esc(m.task)} · <span class="font-mono">${esc(m.algorithm)}</span></div>
        ${Object.entries(m.metrics).map(([k, v]) => `<div class="flex justify-between text-[11px] border-b border-slate-50 py-0.5"><span class="text-slate-500">${esc(k)}</span><strong class="font-mono">${esc(v.toLocaleString("en-IN", {maximumFractionDigits: 4}))}</strong></div>`).join("")}
        ${m.note ? `<div class="text-[10.5px] text-amber-800 mt-1">${esc(m.note)}</div>` : ""}</div>`).join(""));
      box("zooRows", cat.booking_comparison.map((r) => `<tr class="border-b border-slate-50"><td class="py-1 font-sans">${esc(r.model)}</td><td>${fmt(r.holdout_roc_auc)}</td><td>${fmt(r.holdout_f1)}</td><td>${fmt(r.holdout_accuracy)}</td><td>${r.significantly_better ? "yes" : "no"}</td></tr>`).join(""));
    }

    // ========================================================================
    // 11. DRIFT TAB (/api/drift/summary)
    // ========================================================================
    function psiTable(features, columns, labels, watch, alert) {
      const keys = Object.keys(columns);
      const tone = (v) => (v > alert ? "psi-bad" : v >= watch ? "psi-watch" : "psi-ok");
      return `<table class="psi"><thead><tr><th>Feature</th>${labels.map((l) => `<th>${esc(l)}</th>`).join("")}</tr></thead><tbody>${features.map((f, i) =>
        `<tr><td>${esc(f.replaceAll("_", " "))}</td>${keys.map((k) => `<td class="${tone(columns[k][i])}">${columns[k][i].toFixed(2)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    }

    function driftChart(host, title, note, labels, datasets) {
      const card = document.createElement("div");
      card.innerHTML = `<div class="text-sm font-bold text-slate-700">${esc(title)}</div><div class="text-xs text-slate-400 mb-1">${esc(note)}</div><div class="relative h-[220px]"><canvas></canvas></div>`;
      document.getElementById(host).appendChild(card);
      new Chart(card.querySelector("canvas"), {type: "line", data: {labels, datasets},
        options: {responsive: true, maintainAspectRatio: false, animation: false, plugins: {legend: {display: datasets.length > 1, labels: {boxWidth: 12}}}}});
    }
    const series = (label, data, color, extra) => ({label, data, borderColor: color, backgroundColor: color, borderWidth: 2.5, pointRadius: 3, ...extra});

    function renderLiveDrift(rows) {
      box("driftLive", rows.length ? rows.map((r) => {
        const small = r.n_current < 200;
        return `<div class="stat"><span>${esc(r.task)} · ${when(r.timestamp)}</span><strong>${typeof r.drift_share === "number" ? (r.drift_share * 100).toFixed(0) + "% of inputs drifted" : "no data"}</strong>
          <small>${r.n_current} requests, ${r.n_labelled} with outcomes</small>
          ${small ? `<small class="!text-amber-700 font-semibold">Too few requests to judge drift (use at least 200).</small>` : ""}</div>`;
      }).join("") : '<p class="text-sm text-slate-500">No monitoring run yet.</p>');
    }

    async function loadDrift() {
      const d = await getJson("/api/drift/summary");
      if (!d) { setText("driftGenerated", "Drift results are unavailable."); return; }
      renderLiveDrift(d.live);
      const a = d.analysis;
      if (!a) { setText("driftGenerated", "Run: python scripts/build_drift_analysis.py"); return; }
      setText("driftGenerated", `Calculated ${when(a.generated_at)} on ${a.rows} bookings`);
      box("driftEditions", psiTable(a.features, a.data_drift_editions, Object.keys(a.data_drift_editions).map((y) => `${y} vs 2024`), a.psi_watch, a.psi_alert));
      box("driftSimulated", psiTable(a.features, a.data_drift_simulated, Object.keys(a.data_drift_simulated), a.psi_watch, a.psi_alert));
      Object.entries(a.model_drift_editions).forEach(([task, m]) => driftChart("driftModelCharts", task, `${m.metric} (${task === "approval" ? "higher" : "lower"} is better) · ${m.model_source}`,
        a.years.map(String), [series(m.metric, m.values, "#0d9488")]));
      Object.entries(a.teacher_models || {}).forEach(([name, m]) => driftChart("driftTeacherCharts", name.replace("-", " "), `${m.metric} (higher is better)`,
        m.years.map(String), [series(m.metric, m.values, "#0d9488")]));
      a.model_drift_simulated.forEach((c) => driftChart("driftCurveCharts", `${c.scenario} → ${c.task} error`, "Mean absolute error",
        c.severity.map((s) => `${Math.round(s * 100)}%`), [series("Error", c.mae, "#e11d48"),
          series("Retraining limit", c.severity.map(() => c.retrain_limit), "#334155", {borderDash: [5, 4], pointRadius: 0})]));
    }

    // ========================================================================
    // 12. BLUE-GREEN DEPLOYMENTS (/api/deployments)
    // ========================================================================
    let depTimer = null;
    function slotBox(s) {
      const colour = s.slot === "blue" ? "slot-blue" : "slot-green";
      return `<div class="slot ${colour} ${s.role === "live" ? "slot-live" : ""}"><div class="flex justify-between"><strong>${s.slot.toUpperCase()}</strong><span>${s.role === "live" ? "LIVE" : s.role}</span></div>
        <small>${s.running ? "● healthy" : "○ not running"} · port ${s.port}</small><small>image ${esc(s.image || "—")}</small></div>`;
    }
    function envCard(e, busy) {
      const button = (kind, label, enabled, css) => `<button type="button" class="${css}" ${enabled && !busy ? "" : "disabled"} onclick="deploymentAction('${e.name}', '${kind}')">${label}</button>`;
      const note = e.name === "production" ? "Releases need approval in the pipeline; only rollback here." : e.name === "staging" ? "One slot: updated by the release pipeline." : "Safe place to practise.";
      return `<div class="dashboard-card p-5 space-y-3"><div><h3 class="font-bold text-slate-800 capitalize">${esc(e.name)}</h3><p class="text-xs text-slate-500">${note}</p></div>
        ${e.live ? "" : '<p class="text-sm text-amber-700">No live version yet.</p>'}
        <div class="grid grid-cols-${e.slots.length > 1 ? 2 : 1} gap-2">${e.slots.map(slotBox).join("")}</div>
        <div class="flex flex-col gap-2">${e.name === "rehearsal" ? button("deploy", "Deploy to idle colour (blue-green)", e.can_deploy, "btn-primary !text-sm") : ""}
        ${button("rollback", '<i class="fa-solid fa-rotate-left mr-1"></i>Roll back', e.can_rollback, "btn-danger")}</div>
        ${e.last_rollback ? `<p class="text-xs text-slate-400">Last rollback ${when(e.last_rollback.at)}: ${esc(String(e.last_rollback.reason).slice(0, 110))}</p>` : ""}</div>`;
    }
    async function loadDeployments() {
      clearTimeout(depTimer);
      const d = await getJson("/api/deployments");
      if (!d) { box("depEnvs", '<p class="text-sm text-slate-500">Deployment controls are only in the dashboard run directly on this Mac (port 8050).</p>'); return; }
      const job = d.job || {}, busy = job.status === "running";
      box("depEnvs", d.environments.map((e) => envCard(e, busy)).join(""));
      if (job.id) {
        setText("depJobState", `${job.kind} · ${job.environment} · ${job.status} · by ${job.operator}`);
        setText("depLog", job.log.join(String.fromCharCode(10)) || "starting…");
      }
      const visible = document.getElementById("tab-deploy").classList.contains("active");
      if (busy || visible) depTimer = setTimeout(loadDeployments, busy ? 2000 : 10000);
    }
    async function deploymentAction(env, kind) {
      const operator = val("depOperator").trim(), reason = val("depReason").trim();
      if (operator.length < 2 || reason.length < 5) { showToast("Enter your name and a reason first"); return; }
      const words = kind === "rollback" ? `Roll back ${env} to its previous version?` : `Start a blue-green release in ${env}?`;
      if (!window.confirm(words)) return;
      try { await postJson(`/api/deployments/${env}/${kind}`, {operator, reason}); }
      catch (err) { showToast(err.message); }
      loadDeployments();
    }

    // ========================================================================
    // 13. DUTY ALLOTMENT
    // ========================================================================
    const dutyRequest = () => ({department: val("dutyDept"), category: val("dutyCategory"), event_type: val("dutyType"), event_date: val("dutyDate"),
      start_time: val("dutyTime"), duration_min: Number(val("dutyDuration")), expected_attendance: Number(val("dutyAttendance"))});

    // the name is optional; once typed it is remembered in this browser
    function allotter() {
      const name = val("dutyBy").trim();
      try { localStorage.setItem("dutyBy", name); } catch (e) {}
      return name.length < 2 ? "Dashboard user" : name;
    }
    function showAllotted(records) {
      box("mailStatus", "");
      const card = (r) => `<details class="border border-slate-200 rounded-lg p-2" ${records.length === 1 ? "open" : ""}><summary class="cursor-pointer"><strong>✓ ${esc(r.name)}</strong> · ${esc(r.duty)} · ranked #${r.rank}, score ${r.score.toFixed(3)}</summary>
        <div class="grid grid-cols-2 sm:grid-cols-3 gap-2 mt-2">${Object.entries(r.features).map(([k, v]) => `<div class="stat"><span>${esc(k)}</span><strong>${esc(v)}</strong></div>`).join("")}</div></details>`;
      const ids = records.map((r) => r.id).join(",");
      box("allotDetail", `<div class="rec mb-3 space-y-2"><div><strong>${records.length} allotted</strong> for ${esc(records[0].event_name)}. Press a name to see its inputs.</div>${scroller(`<div class="space-y-2">${records.map(card).join("")}</div>`)}
        <button type="button" class="btn-primary px-4 !text-sm" onclick="mailTeachers('${esc(ids)}')"><i class="fa-solid fa-envelope mr-1"></i>E-mail ${records.length === 1 ? "this teacher" : "these " + records.length + " teachers"}</button></div>`);
      document.getElementById("allotDetail").scrollIntoView({behavior: "smooth", block: "nearest"});
    }
    async function allotTeacher(facultyId) {
      const by = allotter();
      try {
        const r = await postJson("/api/duty/allot", {...rankedFor, faculty_id: facultyId, event_name: val("dutyEvent"), duty: val("dutyRole"), allotted_by: by});
        showAllotted([r]);
        await loadAllotments();
        document.querySelector("#tab-duty form").requestSubmit();
      } catch (err) { showToast(err.message); }
    }
    async function allotMany(event, members) {
      const by = allotter();
      if (!members.length) { showToast("Select at least one teacher"); return false; }
      try {
        const records = await postJson("/api/duty/allot-team", {...event, members, allotted_by: by});
        showAllotted(records);
        await loadAllotments();
        return true;
      } catch (err) { showToast(err.message); return false; }
    }
    async function allotSelected() {
      const members = [...document.querySelectorAll(".pick:checked")].map((c) => ({faculty_id: Number(c.value), duty: val("dutyRole")}));
      if (await allotMany({...rankedFor, event_name: val("dutyEvent")}, members)) document.querySelector("#tab-duty form").requestSubmit();
    }
    async function allotConference() {
      const t = teamShown, chosen = new Set([...document.querySelectorAll(".member:checked")].map((c) => Number(c.value)));
      const members = t.team.filter((m) => chosen.has(m.faculty_id)).map((m) => {
        const words = m.role.replaceAll("_", " ");
        return {faculty_id: m.faculty_id, duty: words[0].toUpperCase() + words.slice(1)};
      });
      const done = await allotMany({department: t.department, category: t.category, event_type: t.event_type, event_date: t.event_date,
        start_time: t.start_time, duration_min: t.duration_min, expected_attendance: t.expected_attendance, event_name: t.title}, members);
      if (done) box("confResult", `<p class="text-teal-700 font-semibold">${members.length} teachers allotted. See “Allotted duties” below to e-mail them.</p>`);
    }
    async function mailTeachers(idList) {
      const by = allotter();
      const ids = idList.split(",");
      const note = (tone, html) => { box("mailStatus", `<div class="verdict ${tone} mb-3 !text-sm !font-normal block">${html}</div>`); document.getElementById("mailStatus").scrollIntoView({behavior: "smooth", block: "nearest"}); };
      try {
        const p = await postJson("/api/duty/mail/preview", {ids});
        if (p.mode === "not_configured") {
          const draft = p.draft ? `<p><a class="btn-primary inline-block px-4 py-2 !text-sm" href="${esc(p.draft)}" target="_blank" rel="noopener noreferrer"><i class="fa-solid fa-envelope-open-text mr-1"></i>Open in Gmail, ready to send</a></p>
            <p class="mt-1">Needs no password. Opens one message to <strong>${esc(p.test_inbox)}</strong> listing ${p.count === 1 ? "this duty" : "all " + p.count + " duties"}; press Send in Gmail.</p>` : "";
          const setup = p.can_set_password ? `<div class="mt-3 pt-3 border-t border-amber-200"><strong>Or send from this dashboard.</strong> Paste a Google <a class="underline" href="https://myaccount.google.com/apppasswords" target="_blank" rel="noopener noreferrer">app password</a> once. It is checked and saved on this Mac only.
            <div class="flex gap-2 mt-1"><input id="mailPassword" type="password" autocomplete="off" aria-label="Gmail app password" placeholder="16-letter app password" class="flex-1 border border-slate-300 rounded p-1.5"><button type="button" class="chip" onclick="saveMailPassword('${esc(idList)}')">Save and check</button></div><p id="mailPasswordError" class="text-rose-700 mt-1" aria-live="polite"></p></div>` : "";
          note("review", `<p class="mb-2"><strong>Nothing has been sent yet.</strong></p>${draft}${setup}
            <details class="mt-3"><summary class="cursor-pointer">Show the message</summary><strong>${esc(p.subject)}</strong><pre class="whitespace-pre-wrap font-sans mt-1">${esc(p.body)}</pre></details>`);
          return;
        }
        const nl = String.fromCharCode(10);
        const target = p.mode === "test" ? `TEST: ${p.count} message(s) go only to your test inbox ${p.test_inbox}. No teacher receives anything.`
          : `REAL E-MAIL: this goes to ${p.count} teacher(s) at their college address and cannot be undone.`;
        const again = p.already_sent.length ? `${nl}${nl}Already e-mailed before: ${p.already_sent.join(", ")}` : "";
        if (!window.confirm(`${target}${nl}${nl}To: ${p.names.join(", ")}${again}${nl}${nl}Subject: ${p.subject}${nl}${nl}${p.body}`)) return;
        note("review", "Sending…");
        const r = await postJson("/api/duty/mail", {ids, sent_by: by, mode: p.mode});
        note(r.failed ? "no" : "yes", `${r.sent} sent, ${r.failed} failed${r.mode === "test" ? " (to your test inbox only)" : ""}.`);
        loadAllotments();
      } catch (err) { note("no", esc(err.message)); }
    }
    async function saveMailPassword(idList) {
      const input = document.getElementById("mailPassword");
      setText("mailPasswordError", "Checking…");
      try {
        await postJson("/api/duty/mail/password", {password: input.value});
        input.value = "";
        mailTeachers(idList);                              // now configured: shows the confirmation before sending
      } catch (err) { setText("mailPasswordError", err.message); }
    }
    async function releaseDuty(id) {
      const r = await fetch(`/api/duty/assignments/${encodeURIComponent(id)}`, {method: "DELETE"});
      if (!r.ok) showToast("Could not release the duty");
      box("allotDetail", ""); box("mailStatus", ""); loadAllotments(); loadActivity();
    }
    async function loadAllotments() {
      const rows = await getJson("/api/duty/assignments");
      if (!rows) { box("allotRoster", '<p class="text-slate-500">Allotment is available only on the machine running the app.</p>'); return; }
      const unsent = rows.filter((r) => !(r.mail && r.mail.real)).map((r) => r.id).slice(0, 60);
      const mailed = (r) => r.mail && r.mail.real ? `sent ${when(r.mail.real)}` : r.mail && r.mail.test ? "test sent" : "not sent";
      box("allotRoster", rows.length ? (unsent.length ? `<button type="button" class="btn-primary px-4 mb-2 !text-sm" onclick="mailTeachers('${esc(unsent.join(","))}')"><i class="fa-solid fa-envelope mr-1"></i>E-mail all not yet e-mailed (${unsent.length})</button>` : "") +
        scroller(`<table class="w-full"><thead><tr class="text-slate-400 text-left border-b border-slate-100"><th>Teacher</th><th>Duty</th><th>Event</th><th>When</th><th>By</th><th>E-mail</th><th></th></tr></thead><tbody>${rows.map((r) =>
        `<tr class="border-b border-slate-50"><td class="py-1.5">${esc(r.name)}</td><td>${esc(r.duty)}</td><td>${esc(r.event_name)}</td><td>${esc(r.event_date)} ${esc(r.start_time)}</td><td>${esc(r.allotted_by)}</td><td>${esc(mailed(r))}</td><td class="whitespace-nowrap"><button type="button" class="chip" onclick="mailTeachers('${esc(r.id)}')">E-mail</button> <button type="button" class="chip" onclick="releaseDuty('${esc(r.id)}')">Release</button></td></tr>`).join("")}</tbody></table>`)
        : '<p class="text-slate-500">No duties allotted yet. Suggest teachers or assign a team, then press Allot.</p>');
    }

    // ========================================================================
    // 14. LIVE TAB (/api/live)
    // ========================================================================
    let liveTimer = null, streamOn = false, streamStep = 0;
    const AUTO = ["Normal", "Normal", "Normal", "Bigger turnout", "Bigger turnout", "Bigger turnout", "Normal", "Normal", "Last-minute booking", "Last-minute booking", "Cost inflation", "Cost inflation", "Cost inflation", "Normal"];
    const liveCharts = {};
    function liveChart(id, labels, datasets, scales) {
      if (!liveCharts[id]) liveCharts[id] = new Chart(document.getElementById(id), {type: "line", data: {labels, datasets},
        options: {responsive: true, maintainAspectRatio: false, animation: false, plugins: {legend: {labels: {boxWidth: 12}}}, scales}});
      liveCharts[id].data.labels = labels; liveCharts[id].data.datasets = datasets; liveCharts[id].update();
    }
    function toggleStream() {
      streamOn = !streamOn;
      document.getElementById("liveStream").innerText = streamOn ? "Stop stream" : "Start stream";
      loadLive();
    }
    async function resetLive() { try { await postJson("/api/live/reset", {}); } catch (err) { showToast(err.message); } loadLive(); }
    async function liveAction(kind) {
      const operator = val("liveOperator").trim(), reason = val("liveReason").trim();
      if (operator.length < 2 || reason.length < 5) { showToast("Enter your name and a reason first"); return; }
      try { await postJson(`/api/live/${kind}`, {operator, reason}); } catch (err) { showToast(err.message); }
      loadLive();
    }
    function renderLive(d) {
      const x = d.drift, q = x.quality, b = x.baseline, busy = d.job.status === "running";
      const ready = x.window >= x.needed, top = x.drift[0];
      setText("liveCounts", `${x.window} in window · ${x.bookings} from the booking form · ${x.generated} generated`);
      const alert = document.getElementById("liveAlert");
      alert.classList.toggle("hidden", !x.retrain_reasons.length);
      alert.innerText = x.retrain_reasons.length ? "Retraining recommended: " + x.retrain_reasons.slice(0, 4).join("; ") : "";
      const kpi = (label, value, note) => `<div class="stat"><span>${label}</span><strong>${value}</strong><small>${note}</small></div>`;
      const wait = `needs ${x.needed} bookings`;
      document.getElementById("liveKpis").innerHTML = kpi("Highest data drift", ready && top ? top.psi.toFixed(2) : "—", ready && top ? esc(top.feature.replaceAll("_", " ")) : wait)
        + kpi("Approval accuracy", q.approval !== undefined ? (q.approval * 100).toFixed(1) + "%" : "—", `start ${(b.approval * 100).toFixed(1)}%`)
        + kpi("Attendance error", q.attendance !== undefined ? q.attendance.toFixed(1) : "—", `start ${b.attendance.toFixed(1)} students`)
        + kpi("Budget error", q.budget !== undefined ? "₹" + Math.round(q.budget).toLocaleString("en-IN") : "—", `start ₹${Math.round(b.budget).toLocaleString("en-IN")}`);
      const labels = x.history.map((h) => new Date(h.time * 1000).toLocaleTimeString([], {minute: "2-digit", second: "2-digit"}));
      liveChart("liveDriftChart", labels, [series("Highest PSI", x.history.map((h) => h.max_psi), "#e11d48"), series("Limit 0.25", x.history.map(() => x.psi_alert), "#334155", {borderDash: [5, 4], pointRadius: 0})], {y: {min: 0, suggestedMax: 0.4}});
      const ratio = (k) => x.history.map((h) => h[`${k}_ratio`] ?? null);
      liveChart("liveModelChart", labels, [series("Attendance error ratio", ratio("attendance"), "#f59e0b"), series("Budget error ratio", ratio("budget"), "#2563eb"), series("Retrain above 1.2", x.history.map(() => 1.2), "#334155", {borderDash: [5, 4], pointRadius: 0})], {y: {min: 0, suggestedMax: 2}});
      box("liveInputs", ready ? x.drift.map((v) => `<div class="flex items-center gap-2 text-sm"><span class="w-40 shrink-0 text-slate-600">${esc(v.feature.replaceAll("_", " "))}</span><div class="meter flex-1"><div style="width:${Math.min(100, v.psi * 200)}%;background:${v.psi > 0.25 ? "#e11d48" : v.psi >= 0.1 ? "#f59e0b" : "#10b981"}"></div></div><span class="w-10 text-right font-mono text-xs">${v.psi.toFixed(2)}</span></div>`).join("")
        : `<p class="text-sm text-slate-500">Drift appears once ${x.needed} bookings are in the window (${x.window} so far).</p>`);
      const m = d.models;
      box("liveSlots", ["blue", "green"].map((s) => { const slot = m.slots[s], live = m.live === s;
        const scoreText = slot && Object.keys(slot.scores).length ? Object.entries(slot.scores).map(([t, v]) => `${t}: ${v.metric} ${v.value.toLocaleString("en-IN", {maximumFractionDigits: 3})}`).join(" · ") : slot ? "served model files" : "empty";
        return `<div class="slot slot-${s} ${live ? "slot-live" : ""}"><div class="flex justify-between"><strong>${s.toUpperCase()}</strong><span>${live ? "LIVE" : m.previous === s ? "previous" : slot ? "candidate" : "idle"} · ${m.traffic[s] || 0}% traffic</span></div><small>${slot ? "version " + slot.version : ""}</small><small>${esc(scoreText)}</small></div>`; }).join(""));
      document.getElementById("liveRelease").disabled = busy;
      document.getElementById("liveRollback").disabled = busy || !m.previous;
      if (d.job.log) setText("liveLog", d.job.log.join(String.fromCharCode(10)) || "starting…");
      const select = document.getElementById("liveScenario");
      if (select.options.length === 1) d.scenarios.forEach((s) => select.add(new Option(s === "Normal" ? "Normal conditions" : s, s)));
    }
    // every tab: what was just requested, refreshed without reloading the page
    let activityTimer = null, activitySeen = null;
    function renderActivity(a) {
      const last = a.recent[0], odd = (r) => r.inputs.filter((i) => i.unusual);
      const ticker = document.getElementById("liveTicker");
      ticker.classList.remove("hidden");
      setText("tickerText", last ? `${a.total} request${a.total === 1 ? "" : "s"} · latest ${last.kind}: ${last.result}${odd(last).length ? " · unusual " + odd(last).map((i) => i.input).join(", ") : ""} · drift window ${a.window}/${a.needed}`
        : "Live: waiting for your first request");
      if (activitySeen !== null && a.latest_id !== activitySeen) { ticker.style.background = "#ccfbf1"; setTimeout(() => { ticker.style.background = ""; }, 1200); }
      activitySeen = a.latest_id;
      box("activityCounts", Object.entries(a.counts).map(([k, v]) => `<div class="stat"><span>${esc(k)}</span><strong>${v}</strong></div>`).join(""));
      const chip = (i) => `<span class="px-2 py-0.5 rounded-full text-xs ${i.unusual ? "bg-amber-100 text-amber-900 font-semibold" : "bg-slate-100 text-slate-600"}">${esc(i.input)} ${i.value.toLocaleString("en-IN")} · above ${Math.round(i.higher_than_pct)}% of past${i.unusual ? " · unusual" : ""}</span>`;
      box("activityFeed", a.recent.length ? a.recent.map((r) => `<div class="border border-slate-200 rounded-lg p-3"><div class="flex justify-between gap-2 text-xs text-slate-400"><span class="uppercase font-semibold">${esc(r.kind)}</span><span>${new Date(r.time * 1000).toLocaleTimeString()}</span></div>
        <div class="text-sm font-semibold text-slate-800">${esc(r.title)}</div><div class="text-sm text-slate-600">${esc(r.result)}</div><div class="flex flex-wrap gap-1.5 mt-1.5">${r.inputs.map(chip).join("")}</div></div>`).join("")
        : '<p class="text-sm text-slate-500">Nothing yet. Check a booking or ask for teacher suggestions.</p>');
    }
    async function loadActivity() {
      clearTimeout(activityTimer);
      const a = await getJson("/api/live/activity");
      if (!a) { document.getElementById("liveTicker").classList.add("hidden"); activityTimer = setTimeout(loadActivity, 15000); return; }
      const changedSince = activitySeen !== null && a.latest_id !== activitySeen;
      renderActivity(a);
      if (changedSince) loadLive();                       // a request from this or another window: refresh the charts too
      activityTimer = setTimeout(loadActivity, 2000);
    }

    async function loadLive() {
      clearTimeout(liveTimer);
      if (!document.getElementById("tab-live").classList.contains("active")) return;
      if (streamOn) {
        const chosen = val("liveScenario"), scenario = chosen === "auto" ? AUTO[Math.floor(streamStep++ / 3) % AUTO.length] : chosen;
        try { await postJson("/api/live/batch", {scenario, size: 60, severity: Number(val("liveSeverity"))}); } catch (err) { showToast(err.message); streamOn = false; }
        document.getElementById("liveStream").innerText = streamOn ? `Stop stream (${scenario})` : "Start stream";
      }
      const d = await getJson("/api/live");
      document.getElementById("liveUnavailable").classList.toggle("hidden", !!d);
      document.getElementById("liveBody").classList.toggle("hidden", !d);
      if (!d) return;
      renderLive(d);
      liveTimer = setTimeout(loadLive, d.job.status === "running" || streamOn ? 2500 : 6000);
    }

    window.addEventListener("DOMContentLoaded", async () => {
      try { document.getElementById("dutyBy").value = localStorage.getItem("dutyBy") || ""; } catch (e) {}
      setTimeout(() => { loadAllotments(); loadLive(); loadActivity(); }, 0);
      setTimeout(loadDeployments, 0);
      loadDrift();
      initBookingForm();
      showTab(location.hash.slice(1) || "overview");
      loadAllModels();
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
