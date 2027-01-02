(() => {
  'use strict';

  const clientId = 'web-' + Math.random().toString(36).slice(2, 10);
  let lastSnap = null;
  let es = null;
  let sseConnected = false;
  let lastFreshFrame = -Infinity;
  const streamLive = () => sseConnected && !document.hidden && performance.now() - lastFreshFrame <= 350;
  const isPilot = () => !localEstopUnconfirmed && !estopPending && streamLive() && lastSnap?.arm_requested && lastSnap.active_client_id === clientId;
  const inControl = (mode) => isPilot() && lastSnap.mode === mode && !lastSnap.killed &&
    !lastSnap.safety.fc_handoff && lastSnap.fc?.phase === 'ACTIVE';
  let localEstopUnconfirmed = false;
  let localEstopError = '';

  // Held pilot controls (flight)
  const flightHold = { up: 0, down: 0, vx: 0, strafe: 0, wz: 0 };
  let flightHoldTimer = null;
  let flightHoldInFlight = false;
  let heartbeatInFlight = false;

  // Coalesced single-in-flight bench tilt pump (matches wonderduck_studio live-target.js: zero artificial timer lag)
  let benchTiltInFlight = false;
  let benchTiltPending = null;
  let draggingTilt = false;
  let lastPrearmHtml = '';
  let lastLogHtml = '';

  const $ = (id) => document.getElementById(id);
  let controlSeq = 0;
  let estopPending = false;
  let estopFrame = -Infinity;
  const controlStamp = () => ({seq: ++controlSeq, rx_time_s: lastSnap?.fc?.rx_time_s});

  // ---------- Toast ----------
  let toastTimer = null;
  function showToast(msg, kind = 'info') {
    const el = $('toast');
    el.textContent = msg;
    el.className = 'toast ' + kind;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add('hidden'), 3200);
  }

  // ---------- API Helper ----------
  async function apiPost(path, payload = {}) {
    try {
      const resp = await fetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ client_id: clientId, ...payload }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || data.ok === false) {
        const errMsg = data.error || data.message || `请求失败 (${resp.status})`;
        showToast(errMsg, 'err');
      }
      return { ok: resp.ok && data.ok !== false, status: resp.status, data };
    } catch (err) {
      showToast('网络通信中断: ' + err.message, 'err');
      return { ok: false, status: 0, data: {} };
    }
  }

  // ---------- SSE Live Telemetry ----------
  function connectStream() {
    if (es) {
      try { es.close(); } catch (_) {}
    }
    es = new EventSource('/api/stream');
    es.onmessage = (ev) => {
      const snap = JSON.parse(ev.data);
      if (snap.fc && snap.fc.age_ms <= 100 && snap.fc.rx_time_s !== lastSnap?.fc?.rx_time_s) {
        lastFreshFrame = performance.now();
        sseConnected = true;
        $('connDot').className = 'brand-dot ok';
        $('pillLink').textContent = '已连接';
      }
      lastSnap = snap;
      if (snap.arm_requested && !isPilot()) releaseAllHolds();
      renderSnapshot(snap);
    };
    es.onerror = () => streamLost('重连中...');
  }

  function streamLost(message) {
    sseConnected = false;
    releaseAllHolds();
    $('connDot').className = 'brand-dot err';
    $('pillLink').textContent = message;
    if (lastSnap) renderSnapshot(lastSnap);
  }

  setInterval(() => {
    if (sseConnected && !streamLive()) streamLost('遥测中断');
    if (isPilot() && !heartbeatInFlight) {
      heartbeatInFlight = true;
      fetch('/api/heartbeat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ client_id: clientId, rx_time_s: lastSnap.fc.rx_time_s }),
      }).catch(() => {}).finally(() => {
        heartbeatInFlight = false;
      });
    }
  }, 150);

  // ---------- Deadman release on blur / hide ----------
  function clearBenchTiltQueue() {
    benchTiltPending = null;
  }
  function releaseAllHolds() {
    clearBenchTiltQueue();
    draggingTilt = false;
    stopFlightHold();
  }
  window.addEventListener('blur', releaseAllHolds);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) releaseAllHolds();
  });

  // ---------- Render Telemetry ----------
  function setDot(el, state) {
    el.className = el.className.includes('dot-inline') ? 'dot-inline ' + state : 'dot ' + state;
  }

  function renderSnapshot(s) {
    $('pillHz').textContent = `${(s.loop_hz || 0).toFixed(1)} Hz`;
    $('pillBus').textContent = s.sim ? 'SIM 仿真' : (s.link_label || (s.transport === 'i2c' ? `/dev/i2c-${s.i2c_bus}` : 'USB-C'));
    if ($('lblFcLink')) $('lblFcLink').textContent = s.transport === 'i2c' ? 'I²C 飞控链路' : 'USB-C 飞控链路';

    // Mode toggle & panels
    const isBench = s.mode === 'BENCH_SAFE';
    $('btnModeBench').classList.toggle('active', isBench);
    $('btnModeFlight').classList.toggle('active', !isBench);
    const lockMode = Boolean(s.killed || s.arm_requested || (s.fc && s.fc.phase !== 'LOCKED' && s.fc.phase !== 'IDLE'));
    $('btnModeBench').disabled = lockMode;
    $('btnModeFlight').disabled = lockMode || !s.fc || s.fc.bench_only || !s.fc.interlock_closed;
    $('linkNotice').textContent = s.inherited_flight ? '飞控仍在执行上一次飞行。本页只读监测，急停可用。'
      : s.sim ? '模拟遥测 · 不连接实机'
      : !s.fc ? '等待飞控连接'
      : s.fc.bench_only ? '无遥控台架固件 · 仅支持零推进联调，Flight 不可用'
      : !s.fc.interlock_closed ? '飞行固件 · 未获得独立遥控授权，禁止解锁'
      : '遥控联锁闭合 · QS8-S 一拖三的两路 XT60 尚未通过载流验收，禁止带载';
    $('panelBench').classList.toggle('hidden', !isBench);
    $('panelFlight').classList.toggle('hidden', isBench);

    // robotd status
    $('robotdState').textContent = s.robotd || '--';
    $('btnRobotd').disabled = Boolean(s.arm_requested || s.inherited_flight || s.leg_servos === 'attached');

    // E-STOP banners (unconfirmed critical alert vs confirmed software lock)
    const fcConfirmedStopped = Boolean(
      s.fc && (s.fc.phase === 'IDLE' || s.fc.phase === 'LOCKED') && !s.estop_unconfirmed
    );
    if (!estopPending && streamLive() && fcConfirmedStopped && !s.arm_requested && s.fc.age_ms <= 100 && s.fc.rx_time_s > estopFrame) {
      localEstopUnconfirmed = false;
      localEstopError = '';
    }
    const showFail = Boolean(s.estop_unconfirmed || localEstopUnconfirmed);
    $('estopFailBanner').classList.toggle('hidden', !showFail);
    if (showFail) {
      $('estopFailDetail').textContent =
        s.estop_error || localEstopError || '飞控尚未回报 IDLE/LOCKED，请立即使用独立停机装置并远离涵道！';
    }
    $('estopBanner').classList.toggle('hidden', !s.killed || showFail);

    const fc = s.fc;
    const st = s.state || {};

    // State machine banner
    const phase = s.killed ? 'E-STOP' : (streamLive() && fc ? fc.phase : 'OFFLINE');
    const armRem = s.arming_remaining_s > 0 ? ` (${s.arming_remaining_s.toFixed(1)}s)` : '';
    $('valPhase').textContent = phase + armRem;
    $('valCtrlSub').textContent = s.safety.fc_handoff && !s.killed ? '暂停下发' : `${st.ctrl_phase || '--'} / ${st.ctrl_submode || '--'}`;
    $('valFault').textContent = fc ? fc.fault : 'NO_LINK';

    const banner = $('stateBanner');
    banner.className = 'state-banner';
    if (s.killed || phase === 'LOCKED' || phase === 'OFFLINE') banner.classList.add('locked');
    else if (phase === 'ACTIVE') banner.classList.add('active');
    else if (phase === 'ARMING' || phase === 'FAILSAFE') banner.classList.add('arming');
    else banner.classList.add('idle');

    // Attitude & horizon
    const roll = Number(st.roll_deg || 0);
    const pitch = Number(st.pitch_deg || 0);
    const yaw = Number(st.yaw_deg || 0);
    $('valRoll').textContent = `${roll >= 0 ? '+' : ''}${roll.toFixed(1)}°`;
    $('valPitch').textContent = `${pitch >= 0 ? '+' : ''}${pitch.toFixed(1)}°`;
    $('valYaw').textContent = `${yaw >= 0 ? '+' : ''}${yaw.toFixed(1)}°`;
    const pitchPx = Math.max(-55, Math.min(55, pitch * 2.2));
    $('horizonPitchRoll').setAttribute('transform', `translate(120,${80 + pitchPx}) rotate(${-roll})`);

    // Body 2S battery pill (always updated even if flight kit is off)
    const bv = (s.body_vbat_v !== null && s.body_vbat_v !== undefined) ? Number(s.body_vbat_v) : null;
    const bodyTxt = bv !== null ? `${bv.toFixed(1)} V` : '-- V';
    const bodyStatus = bv === null ? '' : (bv < 6.8 ? ' (低压!)' : (bv < 7.2 ? ' (偏低)' : ''));
    if ($('pillBodyVbat')) $('pillBodyVbat').textContent = `本体 ${bodyTxt}${bodyStatus}`;
    if ($('pillFlightVbat')) $('pillFlightVbat').textContent = fc && Number(fc.vbat_v || 0) >= 6 ? `飞行 ${Number(fc.vbat_v).toFixed(2)} V` : '飞行 -- V';

    if (fc) {
      $('fcSeqBadge').textContent = `SEQ ${fc.seq}`;
      const [ax, ay, az] = fc.accel || [0, 0, 0];
      $('valAccel').textContent = `Accel: (${ax >= 0 ? '+' : ''}${ax.toFixed(2)}, ${ay >= 0 ? '+' : ''}${ay.toFixed(2)}, ${az >= 0 ? '+' : ''}${az.toFixed(2)}) m/s²`;

      // VBAT (6S Flight Kit + 2S Robot Body)
      const vb = Number(fc.vbat_v || 0);
      $('valVbat').textContent = `${vb.toFixed(2)} V / ${bodyTxt}`;
      const vbPct = Math.max(0, Math.min(100, ((vb - 19.2) / (25.2 - 19.2)) * 100));
      const barV = $('barVbat');
      barV.style.width = `${vbPct.toFixed(0)}%`;
      const bodySub = bv !== null ? ` · 本体 2S ${bv.toFixed(1)}V (${(bv / 2).toFixed(2)}V/片${bodyStatus})` : ' · 本体 2S --';
      if (vb < 12.0) {
        setDot($('dotVbat'), '');
        barV.className = 'bar-fill';
        $('subVbat').textContent = `仅 USB 供电${bodySub}`;
      } else if (fc.vbat_crit) {
        setDot($('dotVbat'), 'err');
        barV.className = 'bar-fill bar-err';
        $('subVbat').textContent = `6S 严重低压！禁止起飞${bodySub}`;
      } else if (fc.vbat_low) {
        setDot($('dotVbat'), 'warn');
        barV.className = 'bar-fill bar-orange';
        $('subVbat').textContent = `6S 偏低，建议尽快降落${bodySub}`;
      } else {
        setDot($('dotVbat'), bv !== null && bv < 7.2 ? 'warn' : 'ok');
        barV.className = 'bar-fill bar-green';
        $('subVbat').textContent = `6S ${(vb / 6).toFixed(2)}V/片${bodySub}`;
      }

      // ToF + absolute altitude vs surface-relative AGL clearance + SPL06 baro
      const tofMm = Number(fc.tof_mm || 0);
      $('valTof').textContent = fc.tof_valid ? `${tofMm.toFixed(0)} mm` : '无效';
      setDot($('dotTof'), fc.tof_valid ? 'ok' : 'err');
      $('barTof').style.width = `${Math.max(0, Math.min(100, (tofMm / 1000) * 100)).toFixed(0)}%`;
      const zAbs = Number(st.z_est_m || 0).toFixed(2);
      const zAgl = Number(st.z_agl_m !== undefined ? st.z_agl_m : st.z_est_m || 0).toFixed(2);
      const baroTxt = fc.baro_ok ? ` · 气压 ${Number(fc.baro_alt_m || 0) >= 0 ? '+' : ''}${Number(fc.baro_alt_m || 0).toFixed(2)}m` : '';
      $('subTof').textContent = `绝对 ${zAbs}m · 离地 ${zAgl}m${baroTxt}`;

      // Optical Flow
      $('valFlow').textContent = `Q ${fc.flow_q}`;
      setDot($('dotFlow'), fc.flow_valid ? 'ok' : 'warn');
      $('barFlow').style.width = `${Math.max(0, Math.min(100, (fc.flow_q / 255) * 100)).toFixed(0)}%`;
      $('subFlow').textContent = `vx=${fc.flow_vx.toFixed(0)}, vy=${fc.flow_vy.toFixed(0)} cm/s`;

      // I2C link
      $('valAge').textContent = `${fc.age_ms.toFixed(0)} ms`;
      setDot($('dotI2c'), fc.age_ms < 80 ? 'ok' : 'err');
      $('subI2c').textContent = `错包 ${s.i2c_errors} · 腿部:${s.leg_servos === 'attached' ? '已接管' : '独立背包'}`;

      // Servos L / R
      const renderServo = (ok, deg, dotId, valId, needleId) => {
        setDot($(dotId), ok ? 'ok' : 'err');
        if (deg === null || deg === undefined) {
          $(valId).textContent = '离线';
          $(needleId).style.left = '50%';
        } else {
          $(valId).textContent = `${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°`;
          const pct = 50 + Math.max(-46, Math.min(46, (deg / 90) * 46));
          $(needleId).style.left = `${pct.toFixed(1)}%`;
        }
      };
      renderServo(fc.servo_l_ok, fc.tilt_l_deg, 'dotSrvL', 'valSrvL', 'needleSrvL');
      renderServo(fc.servo_r_ok, fc.tilt_r_deg, 'dotSrvR', 'valSrvR', 'needleSrvR');
    }

    // EDF throttle & force bars
    const tlPct = Number(st.thr_l_pct || 0);
    const trPct = Number(st.thr_r_pct || 0);
    $('barThrL').style.width = `${Math.min(100, tlPct).toFixed(1)}%`;
    $('barThrR').style.width = `${Math.min(100, trPct).toFixed(1)}%`;
    $('valThrL').textContent = `${tlPct.toFixed(1)}% / ${(st.force_l_n || 0).toFixed(1)}N`;
    $('valThrR').textContent = `${trPct.toFixed(1)}% / ${(st.force_r_n || 0).toFixed(1)}N`;

    // Pre-arm checklist
    const pre = s.prearm || { items: [], can_arm_flight: false, can_arm_bench: false };
    const grid = $('prearmGrid');
    const preHtml = (pre.items || []).map((it) => `
      <div class="gate-item ${it.ok == null ? '' : it.ok ? 'ok' : 'fail'}">
        <span class="gate-name"><span class="dot-inline ${it.ok == null ? '' : it.ok ? 'ok' : 'err'}"></span>${it.label}</span>
        <span class="gate-detail hw-tabular-nums">${it.detail}</span>
      </div>
    `).join('');
    if (preHtml !== lastPrearmHtml) {
      grid.innerHTML = preHtml;
      lastPrearmHtml = preHtml;
    }

    const badge = $('prearmBadge');
    if (pre.can_arm_flight) {
      badge.textContent = pre.can_launch ? '预检通过' : '待给油前检查';
      badge.className = 'badge ok';
    } else {
      badge.textContent = `未就绪 (${(pre.reasons_flight || []).length} 项)`;
      badge.className = 'badge warn';
    }

    // Arm / Disarm / Active button states (spectator tabs cannot send flight/bench commands while armed)
    const isBenchPilot = inControl('BENCH_SAFE');
    const isFlightPilot = inControl('FLIGHT');
    const onGround = st.ctrl_phase === 'ground';
    const tossReady = onGround && s.safety.toss_to_hover;
    const manual = isFlightPilot && !tossReady;
    $('btnBenchArm').disabled = localEstopUnconfirmed || estopPending || !streamLive() || lockMode || !pre.can_arm_bench;
    $('btnBenchDisarm').disabled = !isPilot();
    for (const id of ['btnBenchSweep', 'sldTiltL', 'sldTiltR']) {
      $(id).disabled = !isBenchPilot;
    }
    document.querySelectorAll('[data-tilt]').forEach((btn) => { btn.disabled = !isBenchPilot; });

    // Bench tilt sliders & hardware neutral calibration status (supports relaxed IDLE per-side calibration)
    const b = s.bench || {};
    const neuL = Number(b.neutral_l_deg || 0);
    const neuR = Number(b.neutral_r_deg || 0);
    const hasLegacySw = Math.abs(neuL) > 1e-6 || Math.abs(neuR) > 1e-6;
    const curL = fc && fc.servo_l_ok && fc.tilt_l_deg !== null && fc.tilt_l_deg !== undefined ? Number(fc.tilt_l_deg) : null;
    const curR = fc && fc.servo_r_ok && fc.tilt_r_deg !== null && fc.tilt_r_deg !== undefined ? Number(fc.tilt_r_deg) : null;
    const offCenterBig = (curL !== null && Math.abs(curL) > 30) || (curR !== null && Math.abs(curR) > 30);
    const relaxedIdle = streamLive() && !s.arm_requested && fc && (fc.phase === 'IDLE' || fc.phase === 'LOCKED');
    const canZero = relaxedIdle || isBenchPilot;

    const renderNeuCur = (elId, deg) => {
      const el = $(elId);
      if (!el) return;
      if (deg === null) {
        el.textContent = '离线';
        el.className = 'hw-tabular-nums';
      } else {
        el.textContent = `${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°`;
        el.className = 'hw-tabular-nums ' + (Math.abs(deg) > 30 ? 'warn' : (Math.abs(deg) <= 3 ? 'ok' : ''));
      }
    };
    renderNeuCur('valNeuCurL', curL);
    renderNeuCur('valNeuCurR', curR);

    if ($('badgeNeutral')) {
      if (hasLegacySw) {
        $('badgeNeutral').textContent = `旧软件偏置 L ${neuL >= 0 ? '+' : ''}${neuL.toFixed(1)}° / R ${neuR >= 0 ? '+' : ''}${neuR.toFixed(1)}°`;
        $('badgeNeutral').className = 'badge warn hw-tabular-nums';
      } else if (relaxedIdle && offCenterBig) {
        $('badgeNeutral').textContent = '⚠ 偏离过大 · 请先卸力标定再解锁';
        $('badgeNeutral').className = 'badge warn hw-tabular-nums';
      } else if (relaxedIdle) {
        $('badgeNeutral').textContent = '已卸力 · 可直接手扶标定';
        $('badgeNeutral').className = 'badge ok hw-tabular-nums';
      } else if (isBenchPilot) {
        $('badgeNeutral').textContent = '已解锁 · 可微调后标定';
        $('badgeNeutral').className = 'badge ok hw-tabular-nums';
      } else {
        $('badgeNeutral').textContent = '硬件中位 (2048) · 双向 ±90°';
        $('badgeNeutral').className = 'badge hw-tabular-nums';
      }
    }
    const hintEl = document.querySelector('.neutral-hint');
    if (hintEl) {
      hintEl.textContent = offCenterBig && relaxedIdle
        ? '⚠ 当前舵机偏离 0° 超过 ±30°，请先保持卸力态，单手分别把左/右电机架扶正竖直向上并点「设左/右舵机中位」，归零后再解锁台架防撞支架！'
        : '推荐流程：保持上锁卸力（IDLE）→ 一只手扶正左侧电机架竖直向上 → 点「设左舵机中位」；再扶正右侧 → 点「设右舵机中位」。写入 NVS 永久生效并保留 ±90° 全行程。';
    }
    if ($('btnSetNeutralL')) {
      $('btnSetNeutralL').disabled = !(canZero && fc && fc.servo_l_ok);
    }
    if ($('btnSetNeutralR')) {
      $('btnSetNeutralR').disabled = !(canZero && fc && fc.servo_r_ok);
    }
    if ($('btnSetNeutral')) {
      $('btnSetNeutral').disabled = !(canZero && fc && fc.servo_l_ok && fc.servo_r_ok);
    }
    if ($('btnResetNeutral')) {
      $('btnResetNeutral').disabled = !(relaxedIdle && fc && fc.servo_l_ok && fc.servo_r_ok);
    }
    const propsConfirmed = Boolean($('chkPropsRemoved')?.checked);
    const motorStateReady = isBench && (relaxedIdle || isBenchPilot) && !s.killed;
    const canMotorBump = motorStateReady && propsConfirmed;
    if ($('btnMotorTestL')) $('btnMotorTestL').disabled = !canMotorBump;
    if ($('btnMotorTestR')) $('btnMotorTestR').disabled = !canMotorBump;
    if ($('btnMotorStop')) $('btnMotorStop').disabled = !(isBench && streamLive());
    if ($('badgeMotorTest')) {
      $('badgeMotorTest').textContent = !motorStateReady
        ? '等待台架就绪'
        : (propsConfirmed ? (isBenchPilot ? '舵机已锁死 · 可点动' : '卸力态 · 可点动') : '先确认拆桨');
      $('badgeMotorTest').className = canMotorBump ? 'badge ok' : 'badge warn';
    }
    if (!draggingTilt && !benchTiltInFlight && !benchTiltPending && b.tilt_l_deg !== undefined && b.tilt_r_deg !== undefined) {
      const bl = Number(b.tilt_l_deg);
      const br = Number(b.tilt_r_deg);
      if (document.activeElement !== $('sldTiltL')) {
        $('sldTiltL').value = bl;
        $('lblTiltL').textContent = `${bl >= 0 ? '+' : ''}${bl.toFixed(1)}°`;
      }
      if (document.activeElement !== $('sldTiltR')) {
        $('sldTiltR').value = br;
        $('lblTiltR').textContent = `${br >= 0 ? '+' : ''}${br.toFixed(1)}°`;
      }
    }
    $('btnFlightArm').disabled = localEstopUnconfirmed || estopPending || !streamLive() || lockMode || !pre.can_arm_flight;
    $('btnFlightDisarm').disabled = !isPilot() || !onGround || s.safety.fc_handoff;
    const needIdle = Boolean(s.require_idle_spin) && !Boolean(s.idle_spin);
    const btnIdle = $('btnIdleSpin');
    if (btnIdle) {
      btnIdle.textContent = s.idle_spin ? '退出怠速 (停桨 ✕)' : '进入怠速 18% (✕)';
      btnIdle.disabled = !manual || !onGround || (!s.idle_spin && !pre.can_launch);
    }
    $('btnHoldUp').disabled = !manual || (onGround && (!pre.can_launch || needIdle));
    $('btnHoldDown').disabled = !manual || onGround;
    $('btnQuickTakeoff').disabled = !manual || !onGround || !pre.can_launch || needIdle;
    $('btnAutoLand').disabled = !isFlightPilot || onGround;
    $('sldMaxZ').disabled = !streamLive() || (s.arm_requested && !isPilot());
    document.querySelectorAll('[data-xy]').forEach((btn) => { btn.disabled = !manual || onGround; });
    $('batteryLock').classList.toggle('hidden', !s.safety.vbat_landed_lock);
    $('btnBatterySwap').disabled = !(streamLive() && onGround && fcConfirmedStopped && !s.arm_requested);
    $('fcHandoff').classList.toggle('hidden', !s.safety.fc_handoff || s.killed);
    if (!isFlightPilot && flightHoldTimer) stopFlightHold();

    // Ground standing / sit-to-stand bar (works even when 6S FC USB is disconnected!)
    const legsCard = $('groundLegsCard');
    if (legsCard) {
      const legsAttached = typeof s.leg_servos === 'string' && !s.leg_servos.startsWith('disabled') && !s.leg_servos.startsWith('detached');
      legsCard.classList.toggle('hidden', !legsAttached);
      if (legsAttached) {
        const lm = s.leg_mode || 'limp';
        const lmMap = {
          limp: ['卸力坐姿', ''],
          sit_to_stand: ['坐姿自主起立中...', 'warn'],
          homing: ['柔和回站姿中...', 'warn'],
          policy: ['站立 / 行走就绪', 'ok'],
        };
        const [lmTxt, lmCls] = lmMap[lm] || [lm, ''];
        const imuTag = s.trunk_imu_ok ? ' · 本体IMU在线' : (fc && fc.imu_ok ? ' · 飞控IMU' : ' · 无IMU');
        const tempTag = Number(s.leg_max_temp_c || 0) > 0 ? ` · ${Number(s.leg_max_temp_c).toFixed(0)}°C` : '';
        $('badgeLegMode').textContent = `${lmTxt}${imuTag}${tempTag}`;
        $('badgeLegMode').className = `badge ${lmCls}`.trim();
        const canLegCtrl = streamLive() && onGround && !s.arm_requested && !s.killed;
        $('btnLegStand').disabled = !(canLegCtrl && lm === 'limp');
        $('btnLegHoming').disabled = !(canLegCtrl && lm === 'limp');
        $('btnLegLimp').disabled = !(canLegCtrl && lm !== 'limp');
      }
    }

    // Config sliders sync (don't fight while user drags)
    if (document.activeElement !== $('sldMaxZ')) {
      $('sldMaxZ').value = s.tethered_max_z_m;
      $('lblMaxZ').textContent = `${Number(s.tethered_max_z_m).toFixed(2)} m`;
    }
    if (document.activeElement !== $('sldMaxThr')) {
      const pct = Math.round(Number(s.max_throttle) * 100);
      $('sldMaxThr').value = pct;
      $('lblMaxThr').textContent = `${pct}%`;
    }
    $('sldMaxThr').disabled = !streamLive() || Boolean(s.arm_requested);
    $('valZTarget').textContent = Number(st.z_target_m || 0).toFixed(2);
    $('valZEst').textContent = Number(st.z_est_m || 0).toFixed(2);

    // Overrides checkboxes
    const ov = s.overrides || {};
    $('chkAllowNoVbat').checked = Boolean(ov.allow_no_vbat);
    $('chkAllowPartialSrv').checked = Boolean(ov.allow_partial_servos);
    $('chkAllowNoTof').checked = Boolean(ov.allow_no_tof);
    $('chkAllowNoVbat').disabled = Boolean(s.arm_requested);
    $('chkAllowPartialSrv').disabled = Boolean(s.arm_requested);
    $('chkAllowNoTof').disabled = Boolean(s.arm_requested);

    // Indoor Safe Mode & Outdoor Toss-to-Hover safety controls
    const sf = s.safety || {};
    const indoorOn = sf.indoor_safe_mode !== false;
    const tossOn = Boolean(sf.toss_to_hover) && !indoorOn;
    const tossMs = Number(sf.toss_delay_ms || 240);
    const dropCm = Number(sf.toss_drop_cm || (0.5 * 9.81 * (tossMs / 1000) ** 2 * 100));
    $('chkIndoorSafe').checked = indoorOn;
    $('chkIndoorSafe').disabled = Boolean(s.arm_requested);
    $('badgeIndoorSafe').textContent = indoorOn ? '已保护' : '室外全姿态';
    $('badgeIndoorSafe').className = indoorOn ? 'badge ok' : 'badge warn';

    $('chkTossHover').checked = tossOn;
    $('chkTossHover').disabled = Boolean(!streamLive() || s.arm_requested || indoorOn);
    $('badgeTossHover').textContent = tossOn ? '已启用' : (indoorOn ? '室内禁用' : '已关闭');
    $('tossClearance').classList.toggle('hidden', indoorOn);
    $('tossClearance').textContent = sf.toss_required_clearance_m === null
      ? '当前电压或推力余量不足，禁止抛飞。'
      : `脚底净空 ${sf.foot_clearance_m.toFixed(2)} m，离手前预计至少需要 ${sf.toss_required_clearance_m.toFixed(2)} m。抛飞禁用物理系留，先制动，再降至躯干限高目标。`;
    $('badgeTossHover').className = tossOn ? 'badge warn' : 'badge';

    if (document.activeElement !== $('sldTossDelay')) {
      $('sldTossDelay').value = tossMs;
      $('lblTossDelay').textContent = `${tossMs}ms (~${Math.round(dropCm)}cm)`;
    }
    $('sldTossDelay').disabled = Boolean(s.arm_requested || indoorOn);
    $('rowTossDelay').classList.toggle('muted', indoorOn);

    // IMU check results
    const imuC = s.imu_checks || {};
    for (const step of ['flat', 'nose_up', 'left_up']) {
      if (imuC[step]) {
        const r = imuC[step];
        const el = $('imuRes_' + step);
        el.textContent = `${r.ok ? 'PASS' : 'FAIL'} · ${r.detail}`;
        el.className = 'imu-res ' + (r.ok ? 'ok' : 'fail');
      }
    }

    // Auto-trim
    const trm = s.auto_trim || {};
    $('trimTicks').textContent = `${trm.learned_ticks || 0} ticks`;
    $('trimCol').textContent = `${(trm.col_n || 0) >= 0 ? '+' : ''}${(trm.col_n || 0).toFixed(2)} N`;
    $('trimDiff').textContent = `${(trm.diff_n || 0) >= 0 ? '+' : ''}${(trm.diff_n || 0).toFixed(2)} N`;
    $('trimPitch').textContent = `${(trm.pitch_deg || 0) >= 0 ? '+' : ''}${(trm.pitch_deg || 0).toFixed(2)}°`;
    $('trimYaw').textContent = `${(trm.yaw_deg || 0) >= 0 ? '+' : ''}${(trm.yaw_deg || 0).toFixed(2)}°`;
    $('btnTrimReset').disabled = !streamLive() || Boolean(s.arm_requested || (st.ctrl_phase && st.ctrl_phase !== 'ground'));

    // Event log
    const logEl = $('eventLog');
    const evs = s.events || [];
    const logHtml = evs.slice().reverse().map((e) => (
      `<div class="log-line ${e.level || 'info'}"><span class="log-ts">${e.ts}</span>${escapeHtml(e.msg)}</div>`
    )).join('');
    if (logHtml !== lastLogHtml) {
      logEl.innerHTML = logHtml;
      lastLogHtml = logHtml;
    }
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (ch) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[ch]));
  }

  // ---------- Bind Top Controls ----------
  $('btnModeBench').addEventListener('click', () => apiPost('/api/mode', { mode: 'BENCH_SAFE' }));
  $('btnModeFlight').addEventListener('click', () => apiPost('/api/mode', { mode: 'FLIGHT' }));

  async function triggerEstop() {
    if (estopPending) return;
    estopPending = true;
    localEstopUnconfirmed = true;
    estopFrame = lastSnap?.fc?.rx_time_s ?? -Infinity;
    localEstopError = '急停已请求，尚未确认。请立即使用独立停机装置并远离涵道。';
    releaseAllHolds();
    if (lastSnap) renderSnapshot(lastSnap);
    let confirmed = false;
    for (let attempt = 0; attempt < 3 && !confirmed; ++attempt) {
      const abort = new AbortController();
      const timer = setTimeout(() => abort.abort(), 250);
      try {
        const reply = await fetch('/api/estop', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({client_id: clientId}), signal: abort.signal,
        });
        const ack = await reply.json();
        confirmed = reply.ok && ack.fc_confirmed === true && ['IDLE','LOCKED'].includes(ack.phase);
        if (ack.error) localEstopError = ack.error;
      } catch {
        localEstopError = '急停通信失败，请立即使用独立停机装置并远离涵道。';
      } finally {
        clearTimeout(timer);
      }
    }
    estopPending = false;
    if (confirmed) showToast('飞控已确认停机，等待新遥测', 'ok');
    if (lastSnap) renderSnapshot(lastSnap);
  }
  $('btnEstop').addEventListener('click', triggerEstop);
  $('btnRetryEstop').addEventListener('click', triggerEstop);
  $('btnResetEstop').addEventListener('click', async () => {
    if (estopPending || localEstopUnconfirmed) return;
    const r = await apiPost('/api/reset-estop');
    if (r.ok) {
      localEstopUnconfirmed = false;
      localEstopError = '';
      $('estopFailBanner').classList.add('hidden');
    }
  });

  $('btnRobotd').addEventListener('click', async () => {
    const active = lastSnap && lastSnap.robotd === 'active';
    const action = active ? 'stop' : 'start';
    const r = await apiPost('/api/system/robotd', { action });
    if (r.ok) showToast(`robotd 已${active ? '停止' : '启动'}`, 'ok');
  });

  if ($('btnLegStand')) {
    $('btnLegStand').addEventListener('click', async () => {
      const r = await apiPost('/api/legs/stand');
      if (r.ok) showToast('已启动坐姿自主起立', 'ok');
    });
  }
  if ($('btnLegHoming')) {
    $('btnLegHoming').addEventListener('click', async () => {
      const r = await apiPost('/api/legs/homing');
      if (r.ok) showToast('已启动 1.5s 柔和回负重站姿（请轻扶机身）', 'ok');
    });
  }
  if ($('btnLegLimp')) {
    $('btnLegLimp').addEventListener('click', async () => {
      const r = await apiPost('/api/legs/limp');
      if (r.ok) showToast('腿部已卸力休息', 'info');
    });
  }

  // ---------- BenchSafe Controls ----------
  $('btnBenchArm').addEventListener('click', () => {
    const fc = lastSnap?.fc;
    const tl = fc && fc.servo_l_ok && fc.tilt_l_deg !== null && fc.tilt_l_deg !== undefined ? Number(fc.tilt_l_deg) : 0;
    const tr = fc && fc.servo_r_ok && fc.tilt_r_deg !== null && fc.tilt_r_deg !== undefined ? Number(fc.tilt_r_deg) : 0;
    if (Math.abs(tl) > 30 || Math.abs(tr) > 30) {
      const ok = window.confirm(
        `当前舵机偏离中位较大（左 ${tl >= 0 ? '+' : ''}${tl.toFixed(1)}° / 右 ${tr >= 0 ? '+' : ''}${tr.toFixed(1)}°），` +
        '直接解锁台架会立刻快速回中 0° 可能撞击支架！\n\n建议先点「取消」，在卸力态手扶竖直并点击「设左/右舵机中位」归零后再解锁。\n\n确定仍要强制解锁吗？'
      );
      if (!ok) return;
    }
    apiPost('/api/arm');
  });
  async function disarm() {
    releaseAllHolds();
    const r = await apiPost('/api/disarm');
    if (r.ok && r.data.fc_confirmed) {
      showToast(`飞控确认上锁 (${r.data.phase})，请目视确认叶轮停转`, 'ok');
    } else if (!r.status || r.status === 503) {
      localEstopUnconfirmed = true;
      localEstopError = r.data.error || '上锁请求未获确认，请使用独立停机装置。';
      $('estopFailDetail').textContent = localEstopError;
      $('estopFailBanner').classList.remove('hidden');
    }
  }
  $('btnBenchDisarm').addEventListener('click', disarm);
  $('btnBatterySwap').addEventListener('click', async () => {
    if (!window.confirm('确认已在地面更换 6S 电池？')) return;
    const r = await apiPost('/api/battery-swap');
    if (r.ok) showToast('换电已确认，保持上锁', 'ok');
  });

  async function flushBenchTilt() {
    if (benchTiltInFlight || !benchTiltPending) return;
    if (!inControl('BENCH_SAFE')) {
      clearBenchTiltQueue();
      return;
    }
    const payload = benchTiltPending;
    benchTiltPending = null;
    benchTiltInFlight = true;
    try {
      const resp = await fetch('/api/bench', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ client_id: clientId, ...payload }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || data.ok === false) {
        const errMsg = data.error || data.message || `请求失败 (${resp.status})`;
        if (!benchTiltPending) showToast(errMsg, 'err');
      }
    } catch (err) {
      if (!benchTiltPending) showToast('网络通信中断: ' + err.message, 'err');
    } finally {
      benchTiltInFlight = false;
      if (benchTiltPending) flushBenchTilt();
    }
  }

  function sendBenchTilt(lDeg, rDeg) {
    const l = Number(lDeg);
    const r = Number(rDeg);
    $('sldTiltL').value = l;
    $('sldTiltR').value = r;
    $('lblTiltL').textContent = `${l >= 0 ? '+' : ''}${l.toFixed(1)}°`;
    $('lblTiltR').textContent = `${r >= 0 ? '+' : ''}${r.toFixed(1)}°`;
    benchTiltPending = { tilt_l_deg: l, tilt_r_deg: r };
    flushBenchTilt();
  }

  for (const id of ['sldTiltL', 'sldTiltR']) {
    $(id).addEventListener('pointerdown', () => { draggingTilt = true; });
    $(id).addEventListener('pointerup', () => { draggingTilt = false; });
    $(id).addEventListener('pointercancel', () => { draggingTilt = false; });
    $(id).addEventListener('change', () => { draggingTilt = false; });
  }

  $('sldTiltL').addEventListener('input', (e) => {
    const v = Number(e.target.value);
    const r = $('chkSyncTilt').checked ? v : Number($('sldTiltR').value);
    sendBenchTilt(v, r);
  });
  $('sldTiltR').addEventListener('input', (e) => {
    const v = Number(e.target.value);
    const l = $('chkSyncTilt').checked ? v : Number($('sldTiltL').value);
    sendBenchTilt(l, v);
  });

  document.querySelectorAll('[data-tilt]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const [l, r] = btn.dataset.tilt.split(',').map(Number);
      sendBenchTilt(l, r);
    });
  });

  $('btnBenchSweep').addEventListener('click', () => {
    clearBenchTiltQueue();
    apiPost('/api/bench', { start_sweep: true });
  });

  async function calibrateNeutral(side) {
    if (benchTiltPending) {
      await flushBenchTilt();
    }
    const r = await apiPost('/api/servo/neutral', { action: 'set', side });
    if (r.ok) {
      clearBenchTiltQueue();
      draggingTilt = false;
      if (side === 'both' || side === 'L') {
        $('sldTiltL').value = 0;
        $('lblTiltL').textContent = '+0.0°';
      }
      if (side === 'both' || side === 'R') {
        $('sldTiltR').value = 0;
        $('lblTiltR').textContent = '+0.0°';
      }
      const label = side === 'L' ? `左舵机 ID21=${r.data.present_l}` : (side === 'R' ? `右舵机 ID22=${r.data.present_r}` : `ID21=${r.data.present_l}, ID22=${r.data.present_r}`);
      showToast(`硬件中位校准完成 (${label})，当前位置已永久设为 0.0°`, 'ok');
    }
  }

  if ($('btnSetNeutralL')) $('btnSetNeutralL').addEventListener('click', () => calibrateNeutral('L'));
  if ($('btnSetNeutralR')) $('btnSetNeutralR').addEventListener('click', () => calibrateNeutral('R'));
  if ($('btnSetNeutral')) $('btnSetNeutral').addEventListener('click', () => calibrateNeutral('both'));

  if ($('btnResetNeutral')) {
    $('btnResetNeutral').addEventListener('click', async () => {
      if (!window.confirm('确认清除左右舵机的 NVS 硬件中位偏置 (Reg 31 = 0)？')) return;
      clearBenchTiltQueue();
      const r = await apiPost('/api/servo/neutral', { action: 'reset', side: 'both' });
      if (r.ok) {
        $('sldTiltL').value = 0;
        $('sldTiltR').value = 0;
        $('lblTiltL').textContent = '+0.0°';
        $('lblTiltR').textContent = '+0.0°';
        showToast('已清除舵机 NVS 硬件中位偏置', 'ok');
      }
    });
  }

  if ($('sldMotorPct')) {
    $('sldMotorPct').addEventListener('input', (e) => {
      $('lblMotorPct').textContent = `${e.target.value}%`;
    });
  }
  if ($('chkPropsRemoved')) {
    $('chkPropsRemoved').addEventListener('change', () => {
      if (lastSnap) renderSnapshot(lastSnap);
    });
  }
  async function runMotorBump(side) {
    const pct = Number($('sldMotorPct')?.value || 8);
    const r = await apiPost('/api/bench/motor-test', {
      action: 'bump',
      side,
      pct,
      duration_ms: 1000,
      props_removed: Boolean($('chkPropsRemoved')?.checked),
    });
    if (r.ok) {
      const exp = side === 'L' ? '左电机 L (应俯视逆时针 CCW)' : '右电机 R (应俯视顺时针 CW)';
      showToast(`已点动 ${exp}：${pct}% × 1.0 秒`, 'ok');
    }
  }
  if ($('btnMotorTestL')) $('btnMotorTestL').addEventListener('click', () => runMotorBump('L'));
  if ($('btnMotorTestR')) $('btnMotorTestR').addEventListener('click', () => runMotorBump('R'));
  if ($('btnMotorStop')) {
    $('btnMotorStop').addEventListener('click', async () => {
      const r = await apiPost('/api/bench/motor-test', { action: 'stop' });
      if (r.ok) showToast('已发送电机立即停转指令', 'info');
    });
  }

  // ---------- Flight Controls ----------
  $('btnFlightArm').addEventListener('click', () => apiPost('/api/arm'));
  $('btnFlightDisarm').addEventListener('click', disarm);
  if ($('btnIdleSpin')) $('btnIdleSpin').addEventListener('click', () => apiPost('/api/idle-spin'));
  $('btnQuickTakeoff').addEventListener('click', () => apiPost('/api/takeoff', controlStamp()));
  $('btnAutoLand').addEventListener('click', () => {
    stopFlightHold();
    apiPost('/api/autoland');
  });

  $('sldMaxZ').addEventListener('input', (e) => {
    $('lblMaxZ').textContent = `${Number(e.target.value).toFixed(2)} m`;
  });
  $('sldMaxZ').addEventListener('change', (e) => {
    apiPost('/api/config', { tethered_max_z_m: Number(e.target.value) });
  });

  $('sldMaxThr').addEventListener('input', (e) => {
    $('lblMaxThr').textContent = `${e.target.value}%`;
  });
  $('sldMaxThr').addEventListener('change', (e) => {
    apiPost('/api/config', { max_throttle: Number(e.target.value) / 100 });
  });

  $('chkAllowNoVbat').addEventListener('change', (e) => apiPost('/api/config', { allow_no_vbat: e.target.checked }));
  $('chkAllowPartialSrv').addEventListener('change', (e) => apiPost('/api/config', { allow_partial_servos: e.target.checked }));
  $('chkAllowNoTof').addEventListener('change', (e) => apiPost('/api/config', { allow_no_tof: e.target.checked }));

  $('chkIndoorSafe').addEventListener('change', (e) => apiPost('/api/config', { indoor_safe_mode: e.target.checked }));
  $('chkTossHover').addEventListener('change', (e) => apiPost('/api/config', { toss_to_hover: e.target.checked }));
  $('sldTossDelay').addEventListener('input', (e) => {
    const ms = Number(e.target.value);
    const cm = Math.round(0.5 * 9.81 * (ms / 1000) ** 2 * 100);
    $('lblTossDelay').textContent = `${ms}ms (~${cm}cm)`;
  });
  $('sldTossDelay').addEventListener('change', (e) => {
    apiPost('/api/config', { toss_delay_ms: Number(e.target.value) });
  });

  function pushFlightHold() {
    if (localEstopUnconfirmed || estopPending || flightHoldInFlight) return;
    if (!inControl('FLIGHT') && Object.values(flightHold).some(Boolean)) return stopFlightHold();
    flightHoldInFlight = true;
    fetch('/api/control', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ client_id: clientId, ...controlStamp(), ...flightHold }),
    }).catch(() => {}).finally(() => {
      flightHoldInFlight = false;
    });
  }

  function ensureFlightHoldLoop() {
    const anyHeld = flightHold.up || flightHold.down || flightHold.vx || flightHold.strafe || flightHold.wz;
    if (anyHeld && !inControl('FLIGHT')) return stopFlightHold();
    pushFlightHold();
    if (anyHeld && !flightHoldTimer) {
      flightHoldTimer = setInterval(pushFlightHold, 100);
    } else if (!anyHeld && flightHoldTimer) {
      clearInterval(flightHoldTimer);
      flightHoldTimer = null;
    }
  }

  function stopFlightHold() {
    if (!flightHoldTimer && !Object.values(flightHold).some(Boolean)) return;
    flightHold.up = 0;
    flightHold.down = 0;
    flightHold.vx = 0;
    flightHold.strafe = 0;
    flightHold.wz = 0;
    $('btnHoldUp').classList.remove('holding');
    $('btnHoldDown').classList.remove('holding');
    document.querySelectorAll('[data-xy]').forEach((b) => b.classList.remove('holding'));
    if (flightHoldTimer) {
      clearInterval(flightHoldTimer);
      flightHoldTimer = null;
    }
    pushFlightHold();
  }

  function bindHoldButton(btn, onDown, onUp) {
    btn.addEventListener('pointerdown', (e) => {
      if (btn.disabled) return;
      e.preventDefault();
      try { btn.setPointerCapture(e.pointerId); } catch (_) {}
      btn.classList.add('holding');
      onDown();
      ensureFlightHoldLoop();
    });
    const end = () => {
      btn.classList.remove('holding');
      onUp();
      ensureFlightHoldLoop();
    };
    btn.addEventListener('pointerup', end);
    btn.addEventListener('pointercancel', end);
    btn.addEventListener('lostpointercapture', end);
  }

  bindHoldButton($('btnHoldUp'), () => { flightHold.up = 1.0; }, () => { flightHold.up = 0.0; });
  bindHoldButton($('btnHoldDown'), () => { flightHold.down = 1.0; }, () => { flightHold.down = 0.0; });

  const xyMap = {
    fwd: ['vx', 0.12],
    back: ['vx', -0.12],
    left: ['strafe', 0.25],
    right: ['strafe', -0.25],
    yawL: ['wz', 0.35],
    yawR: ['wz', -0.35],
  };
  document.querySelectorAll('[data-xy]').forEach((btn) => {
    const [key, val] = xyMap[btn.dataset.xy];
    bindHoldButton(btn, () => { flightHold[key] = val; }, () => { flightHold[key] = 0.0; });
  });

  // ---------- IMU Checks & Auto-Trim ----------
  document.querySelectorAll('[data-imu]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const step = btn.dataset.imu;
      const r = await apiPost('/api/check/imu', { step });
      if (r.ok && r.data.result) {
        const res = r.data.result;
        showToast(`IMU [${step}]: ${res.ok ? 'PASS' : 'FAIL'}`, res.ok ? 'ok' : 'err');
      }
    });
  });

  $('btnTrimSave').addEventListener('click', async () => {
    const r = await apiPost('/api/autotrim', { action: 'save' });
    if (r.ok) showToast('自配平参数已保存', 'ok');
  });
  $('btnTrimReset').addEventListener('click', async () => {
    const r = await apiPost('/api/autotrim', { action: 'reset' });
    if (r.ok) showToast('自配平参数已清零', 'ok');
  });

  // ---------- Keyboard Shortcuts ----------
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space') {
      e.preventDefault();
      triggerEstop();
      return;
    }
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (!inControl('FLIGHT')) return;

    if (e.code === 'KeyL' && !e.repeat && !$('btnAutoLand').disabled) {
      e.preventDefault();
      stopFlightHold();
      apiPost('/api/autoland');
    } else if (e.code === 'ArrowUp' && !e.repeat && !$('btnHoldUp').disabled) {
      e.preventDefault();
      flightHold.up = 1.0;
      $('btnHoldUp').classList.add('holding');
      ensureFlightHoldLoop();
    } else if (e.code === 'ArrowDown' && !e.repeat && !$('btnHoldDown').disabled) {
      e.preventDefault();
      flightHold.down = 1.0;
      $('btnHoldDown').classList.add('holding');
      ensureFlightHoldLoop();
    }
  });

  window.addEventListener('keyup', (e) => {
    if (e.code === 'ArrowUp' && flightHold.up) {
      flightHold.up = 0.0;
      $('btnHoldUp').classList.remove('holding');
      ensureFlightHoldLoop();
    } else if (e.code === 'ArrowDown' && flightHold.down) {
      flightHold.down = 0.0;
      $('btnHoldDown').classList.remove('holding');
      ensureFlightHoldLoop();
    }
  });

  connectStream();
})();
