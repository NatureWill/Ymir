import type { Recording, RemotePolicyTrace } from '../sim/recording';
import { lanes } from './activity';
import { operatorBlocked } from './control-lock';
import { el, save, type Bind } from './dom';
import type { Key } from './locale';
import type { Frame, Session, WorkspaceMode } from './protocol';
import type { RequestWorker } from './worker-client';

interface PlaybackHost {
  readonly session: Session;
  readonly current: Frame;
  readonly trace?: RemotePolicyTrace;
  readonly hasTimeline: boolean;
  readonly physicsHz: number;
  request: RequestWorker;
  bind: Bind;
  report: (error: unknown) => void;
  t: (key: Key) => string;
  seconds: (ticks: number) => string;
  emptyReplay: () => boolean;
  importFiles: (files: File[], expected?: WorkspaceMode) => Promise<void>;
  play: () => Promise<void>;
  step: () => Promise<void>;
  reset: () => Promise<void>;
}

export function createReplayUI(host: PlaybackHost) {
  const { t, seconds, request, bind, report, importFiles, emptyReplay } = host;
  let replayName = '';

  function showRecording(session: Session, policyName: string) {
    const { task } = session;
    el('record-name').textContent = replayName || task.id;
    el('record-task').textContent = task.id;
    el('record-model').textContent = session.model ?? '';
    el('replay-meta').textContent = [
      policyName,
      t('seed') + ' ' + session.seed,
      seconds(session.horizonTicks) + ' s',
    ].join(' · ');
  }

  // Full-scale gap of an arm and of a hand lane, in radians. The square root keeps small gaps visible.
  const laneScale = [0.15, 0.5, 0.15, 0.5];
  const activityRows = document.createElement('canvas');
  function drawActivity(frame: Frame) {
    const { session } = host;
    const canvas = el<HTMLCanvasElement>('activity-canvas');
    if (!canvas.clientWidth) return;
    const rows = frame.activity.length / lanes,
      ratio = Math.min(devicePixelRatio, 2),
      width = Math.round(canvas.clientWidth * ratio),
      height = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    activityRows.width = rows;
    activityRows.height = lanes;
    const source = activityRows.getContext('2d')!,
      image = source.createImageData(rows, lanes);
    for (let row = 0; row < rows; row++)
      for (let lane = 0; lane < lanes; lane++) {
        const gap = frame.activity[row * lanes + lane],
          at = (lane * rows + row) * 4;
        image.data.set([224, 86, 47, 255 * Math.sqrt(Math.min(1, gap / laneScale[lane])) || 0], at);
      }
    source.putImageData(image, 0, 0);
    const ctx = canvas.getContext('2d')!,
      pitch = height / lanes,
      band = pitch - 2 * ratio,
      spanTicks = session.unlimited ? 18000 : session.horizonTicks,
      x = (tick: number) => (Math.min(tick, spanTicks) / spanTicks) * width;
    ctx.clearRect(0, 0, width, height);
    ctx.imageSmoothingEnabled = false;
    for (let lane = 0; lane < lanes; lane++) {
      ctx.fillStyle = '#ededed';
      ctx.fillRect(0, lane * pitch, width, band);
      ctx.drawImage(activityRows, 0, lane, rows, 1, 0, lane * pitch, width, band);
    }
    // Entry and action block starts of a model policy run cut the lanes.
    const trace = session.replay ? undefined : host.trace;
    const marks =
      session.marks ??
      (trace && [...(trace.entry ? [trace.entry.startTick] : []), ...trace.blocks.map((b) => b.startTick)]);
    ctx.fillStyle = '#fff';
    for (const tick of marks ?? [])
      if (tick > 0 && tick < session.horizonTicks) ctx.fillRect(Math.round(x(tick)), 0, ratio, height);
    ctx.fillStyle = '#171717';
    ctx.fillRect(Math.min(width - ratio, Math.round(x(frame.sample.tick))), 0, ratio, height);
  }

  function showTimeline(frame: Frame, running: boolean, finished: boolean) {
    const { session, physicsHz } = host;
    const { sample } = frame;
    el('seconds').textContent = (sample.tick / physicsHz).toFixed(2);
    el('limit').textContent = session.unlimited ? '∞' : `${seconds(session.horizonTicks)} s`;
    el('tick').textContent = session.unlimited
      ? `${sample.tick} ${t('tick')}`
      : `${sample.tick} / ${session.horizonTicks} ${t('tick')}`;
    el('play-label').textContent = t(
      running
        ? 'pause'
        : finished
          ? session.replay
            ? 'playAgain'
            : 'again'
          : sample.tick
            ? 'resume'
            : session.replay
              ? 'playback'
              : 'run'
    );
    el('play-icon').setAttribute('href', running ? '#i-pause' : '#i-play');
    const progress = el<HTMLProgressElement>('progress');
    progress.hidden = !!session.unlimited;
    progress.max = session.horizonTicks;
    progress.value = sample.tick;
  }

  async function recording(trace?: RemotePolicyTrace, options?: { partial?: boolean; asActions?: boolean }): Promise<Recording> {
    const reply = await request({
      type: 'record',
      trace: host.session.replay || options?.asActions ? undefined : (trace ?? host.trace),
      ...(options?.partial && { partial: true }),
      ...(options?.asActions && { asActions: true }),
    });
    if (reply.type !== 'record') throw new Error('Missing recording');
    return reply.recording;
  }

  function bindEvents() {
    bind('play', 'click', host.play);
    bind('step', 'click', host.step);
    bind('reset', 'click', host.reset);
    bind('open-task', 'click', () => el('task-file').click());
    bind('open-record', 'click', () => el('record-file').click());
    bind('choose-record', 'click', () => el('record-file').click());
    for (const [id, expected] of [
      ['task-file', 'evaluation'],
      ['record-file', 'replay'],
    ] as const) {
      // A file chosen while an agent holds control is not opened. It can be chosen again.
      el(id).addEventListener('click', () => (el<HTMLInputElement>(id).value = ''));
      bind(id, 'change', async () => {
        const field = el<HTMLInputElement>(id),
          files = field.files ? Array.from(field.files) : [];
        field.value = '';
        if (files.length) await importFiles(files, expected);
      });
    }
    window.addEventListener('dragover', (e) => {
      e.preventDefault();
      if (operatorBlocked()) return;
      document.body.classList.add('drag');
    });
    window.addEventListener('dragleave', (e) => {
      if (!e.relatedTarget) document.body.classList.remove('drag');
    });
    window.addEventListener('drop', (e) => {
      e.preventDefault();
      document.body.classList.remove('drag');
      if (operatorBlocked()) return;
      const files = e.dataTransfer?.files ? Array.from(e.dataTransfer.files) : [];
      if (files.length) importFiles(files).catch(report);
    });
    const exportRecording = async () => {
      const orchestrated = !host.session.replay && host.hasTimeline;
      const r = await recording(undefined, orchestrated ? { partial: !host.current.done, asActions: true } : undefined);
      const url = URL.createObjectURL(new Blob([JSON.stringify(r) + '\n'], { type: 'application/json' }));
      save(url, `${r.spec.task}-${r.spec.seed}.ymir.json`);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    bind('export', 'click', exportRecording);
    bind('teleop-export', 'click', exportRecording);
    bind('agent-export', 'click', exportRecording);
    new ResizeObserver(() => {
      if (host.current && !emptyReplay()) drawActivity(host.current);
    }).observe(el('activity-canvas'));
  }

  return {
    bindEvents, recording, drawActivity, showRecording, showTimeline,
    set name(value: string) { replayName = value; },
    get name() { return replayName; },
  };
}
