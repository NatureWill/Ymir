import { canonical, isObject } from '../sim/contract';
import { teaches } from '../task/teachers/source';
import { el, type Bind } from './dom';
import { workbenchFeatures } from './features';
import { goalText, type Words } from './goals';
import { locales, type Key } from './locale';
import type { Session } from './protocol';
import { listed } from './tasks';
import type { RequestWorker } from './worker-client';

export const teachable = (input: unknown) => isObject(input) && isObject(input.success) && teaches(String(input.id));

interface TaskPickerHost {
  words: Words;
  bind: Bind;
  request: RequestWorker;
  report: (error: unknown) => void;
  readonly presetId: string;
  readonly evaluation?: Session;
  setupLocked: () => boolean;
  canBrowse: () => boolean;
  chooseTask: (key: string) => Promise<void> | undefined;
  removeTask: (key: string) => Promise<void>;
}

export function createTaskPicker(host: TaskPickerHost) {
  const { words, bind, request, report, setupLocked, chooseTask, removeTask } = host;
  const { t } = words;
  // The built-in tasks of the loaded station's workcell by id, with the one the workbench opens with first: the
  // two-block stack where the workcell has it.
  let opening = 'stack-blocks';
  const presets: Record<string, unknown> = {},
    presetNames: Record<string, Key> = {};
  function listPresets(robot: string) {
    // The listed tasks of this robot, or those of them the workbench is configured to show.
    const shown = workbenchFeatures().builtinTaskIds;
    const tasks = listed.filter((e) => e.task.robot === robot && (!shown || shown.includes(e.task.id)));
    if (!tasks.length) throw new Error(`The workbench lists no task for ${robot}`);
    if (!tasks.some((e) => e.task.id === opening)) opening = tasks[0].task.id;
    tasks.sort((a, b) => Number(b.task.id === opening) - Number(a.task.id === opening));
    for (const e of tasks) {
      presets[e.task.id] = e.task;
      presetNames[e.task.id] = e.title;
    }
    return opening;
  }
  // Tasks opened from files stay in this browser's list until the evaluator removes them.
  const storedTasks = 'ymir-tasks';
  const recentTasksStorage = 'ymir-recent-tasks';
  const compactTaskThreshold = 6;
  let imported: { key: string; input: unknown }[] = [];
  const tasksForOtherWorkcells: unknown[] = [];
  type TaskFilter = 'all' | 'recent' | 'imported' | 'teacher';
  let recentTasks: string[] = (() => {
    try {
      const parsed: unknown = JSON.parse(localStorage.getItem(recentTasksStorage) ?? '[]');
      return Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === 'string').slice(0, 12) : [];
    } catch {
      return [];
    }
  })();
  let pickerFilter: TaskFilter = 'all';
  let pickerQuery = '';
  let pickerActiveKey = '';
  let pickerRows: { key: string; input: unknown }[] = [];

  function taskId(input: unknown) {
    return isObject(input) && typeof input.id === 'string' ? input.id : 'task';
  }
  function taskKey(input: unknown) {
    const text = canonical(input);
    return Object.keys(presets).find((key) => canonical(presets[key]) === text) ?? 'file:' + taskId(input);
  }
  function taskInput(key: string) {
    return key === 'custom' ? host.evaluation?.task : (presets[key] ?? imported.find((e) => e.key === key)?.input);
  }
  function storeTasks() {
    try {
      localStorage.setItem(
        storedTasks,
        JSON.stringify([...tasksForOtherWorkcells, ...imported.map((e) => e.input)])
      );
    } catch {
      /* The list still works for this visit. */
    }
  }
  function remember(key: string, input: unknown) {
    if (!key.startsWith('file:')) return;
    imported = [...imported.filter((e) => e.key !== key), { key, input }];
    storeTasks();
  }
  async function restoreTasks(robot: string, isRecording: (input: unknown) => boolean) {
    let saved: unknown;
    try {
      saved = JSON.parse(localStorage.getItem(storedTasks) ?? '[]');
    } catch {
      return;
    }
    if (!Array.isArray(saved)) return;
    for (const input of saved) {
      if (isRecording(input)) continue;
      if (isObject(input) && typeof input.robot === 'string' && input.robot !== robot) {
        tasksForOtherWorkcells.push(input);
        continue;
      }
      try {
        await request({ type: 'validateLoad', input });
        const key = taskKey(input);
        if (key.startsWith('file:')) imported = [...imported.filter((e) => e.key !== key), { key, input }];
      } catch {
        /* A task this build no longer accepts leaves the list. */
      }
    }
    storeTasks();
  }
  function taskTitle(key: string, input: unknown) {
    return key in presetNames ? t(presetNames[key]) : taskId(input);
  }
  function noteRecentTask(key: string) {
    if (!key || key === 'custom') return;
    recentTasks = [key, ...recentTasks.filter((k) => k !== key)].slice(0, 12);
    try {
      localStorage.setItem(recentTasksStorage, JSON.stringify(recentTasks));
    } catch {
      /* ignore */
    }
  }
  function allTasks() {
    const rows = [...Object.keys(presets).map((key) => ({ key, input: presets[key] })), ...imported];
    if (host.presetId === 'custom' && host.evaluation) rows.push({ key: 'custom', input: host.evaluation.task });
    return rows;
  }
  function taskSearchText(key: string, input: unknown) {
    const names =
      key in presetNames
        ? [locales.en[presetNames[key]], locales.zh[presetNames[key]]]
        : [taskId(input)];
    return [
      ...names,
      taskId(input),
      key,
      goalText(words, input, true),
      goalText(words, input, false),
    ]
      .join(' ')
      .toLowerCase();
  }
  function pickerOpen() {
    return !el('task-picker').hidden;
  }
  function closeTaskPicker(restoreFocus = false) {
    if (!pickerOpen()) return;
    el('task-picker').hidden = true;
    el('task-picker-backdrop').hidden = true;
    el('task-card').setAttribute('aria-expanded', 'false');
    el('task-browse').setAttribute('aria-expanded', 'false');
    if (restoreFocus) {
      const target = el('task-card').hidden ? el('task-browse') : el('task-card');
      target.focus();
    }
  }
  function renderTaskPicker(scrollCurrent = false) {
    const all = allTasks();
    const byKey = new Map(all.map((r) => [r.key, r]));
    const recentRows = recentTasks.map((k) => byKey.get(k)).filter((r): r is { key: string; input: unknown } => !!r);
    const importedRows = all.filter((r) => r.key.startsWith('file:'));
    // The tasks a teacher performs, where the workbench offers teachers.
    const teacherRows = workbenchFeatures().teacher ? all.filter((r) => teachable(r.input)) : [];
    const filters: { id: TaskFilter; label: string; count: number }[] = [
      { id: 'all', label: t('filterAll'), count: all.length },
      ...(recentRows.length ? [{ id: 'recent' as const, label: t('filterRecent'), count: recentRows.length }] : []),
      ...(importedRows.length ? [{ id: 'imported' as const, label: t('filterImported'), count: importedRows.length }] : []),
      ...(teacherRows.length ? [{ id: 'teacher' as const, label: t('filterTeacher'), count: teacherRows.length }] : []),
    ];
    if (!filters.some((f) => f.id === pickerFilter)) pickerFilter = 'all';
    el('task-filters').replaceChildren(
      ...filters.map(({ id, label, count }) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'tpk-filter';
        btn.dataset.filter = id;
        btn.setAttribute('aria-pressed', String(id === pickerFilter));
        btn.textContent = `${label} (${count})`;
        return btn;
      }),
    );
    const base =
      pickerFilter === 'recent'
        ? recentRows
        : pickerFilter === 'imported'
          ? importedRows
          : pickerFilter === 'teacher'
            ? teacherRows
            : all;
    const tokens = pickerQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
    pickerRows = tokens.length
      ? base.filter(({ key, input }) => {
          const hay = taskSearchText(key, input);
          return tokens.every((tok) => hay.includes(tok));
        })
      : base;
    if (!pickerRows.some((r) => r.key === pickerActiveKey)) {
      pickerActiveKey = pickerRows.some((r) => r.key === host.presetId) ? host.presetId : (pickerRows[0]?.key ?? '');
    }
    const list = el('task-picker-list');
    const locked = setupLocked();
    list.replaceChildren(
      ...pickerRows.map(({ key, input }) => {
        const item = document.createElement('li');
        item.className = 'tpk-item';
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'tpk-row';
        btn.role = 'option';
        btn.dataset.task = key;
        btn.disabled = locked;
        btn.setAttribute('aria-selected', String(key === host.presetId));
        btn.dataset.active = String(key === pickerActiveKey);
        const main = document.createElement('span');
        main.className = 'tpk-main';
        const titleLine = document.createElement('span');
        titleLine.className = 'tpk-title-line';
        const title = document.createElement('span');
        title.className = 'tpk-title';
        const label = taskTitle(key, input);
        title.textContent = label;
        titleLine.append(title);
        const idText = taskId(input);
        if (idText && idText !== label) {
          const idEl = document.createElement('span');
          idEl.className = 'tpk-id';
          idEl.textContent = idText;
          titleLine.append(idEl);
        }
        main.append(titleLine);
        const goal = goalText(words, input, false);
        if (goal) {
          const goalEl = document.createElement('span');
          goalEl.className = 'tpk-goal';
          goalEl.textContent = goal;
          main.append(goalEl);
        }
        const badges = document.createElement('span');
        badges.className = 'tpk-badges';
        if (key.startsWith('file:')) {
          const b = document.createElement('span');
          b.className = 'tpk-badge imported';
          b.textContent = t('importedBadge');
          badges.append(b);
        }
        if (teacherRows.some((r) => r.key === key)) {
          const b = document.createElement('span');
          b.className = 'tpk-badge teacher';
          b.textContent = t('teacherBadge');
          badges.append(b);
        }
        if (key === host.presetId) {
          badges.insertAdjacentHTML('beforeend', '<svg class="tpk-check" aria-hidden="true"><use href="#i-check" /></svg>');
        }
        btn.append(main, badges);
        item.append(btn);
        if (key.startsWith('file:')) {
          const remove = document.createElement('button');
          remove.type = 'button';
          remove.className = 'tpk-remove';
          remove.dataset.remove = key;
          remove.disabled = locked;
          remove.title = t('removeTask').replace('{task}', label);
          remove.setAttribute('aria-label', remove.title);
          remove.innerHTML = '<svg aria-hidden="true"><use href="#i-close" /></svg>';
          item.append(remove);
        }
        return item;
      }),
    );
    el('task-picker-empty').hidden = pickerRows.length > 0;
    list.hidden = pickerRows.length === 0;
    el<HTMLButtonElement>('picker-open-task').disabled = locked;
    el('task-picker-meta').textContent =
      pickerRows.length === all.length
        ? t('taskTotal').replace('{total}', String(all.length))
        : t('taskMatches').replace('{shown}', String(pickerRows.length)).replace('{total}', String(all.length));
    if (scrollCurrent) {
      const active = list.querySelector<HTMLElement>('[data-active="true"]');
      active?.scrollIntoView({ block: 'nearest' });
    }
  }
  function openTaskPicker() {
    if (!host.canBrowse()) return;
    pickerQuery = '';
    pickerFilter = 'all';
    pickerActiveKey = host.presetId;
    const input = el<HTMLInputElement>('task-search');
    input.value = '';
    el('task-picker-backdrop').hidden = false;
    el('task-picker').hidden = false;
    el('task-card').setAttribute('aria-expanded', 'true');
    el('task-browse').setAttribute('aria-expanded', 'true');
    renderTaskPicker(true);
    input.focus();
  }
  function stepTask(delta: -1 | 1) {
    if (!host.canBrowse()) return;
    const rows = allTasks();
    if (rows.length <= 1) return;
    const idx = rows.findIndex((r) => r.key === host.presetId);
    const next = rows[(idx < 0 ? 0 : idx + delta + rows.length) % rows.length];
    if (next) void chooseTask(next.key)?.catch(report);
  }
  function revealSelectedTask() {
    const list = el('tasks'),
      row = list.querySelector('[aria-current="true"]')?.parentElement;
    if (!row || !list.clientHeight) return;
    const bottom = row.offsetTop + row.offsetHeight;
    if (row.offsetTop < list.scrollTop) list.scrollTop = row.offsetTop;
    else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
  }
  function renderTasks() {
    const rows = allTasks();
    const compact = rows.length > compactTaskThreshold;
    const locked = setupLocked(),
      list = el('tasks'),
      previous = list.querySelector<HTMLButtonElement>('[aria-current="true"]')?.dataset.task,
      scroll = list.scrollTop,
      hadFocus = list.contains(document.activeElement);
    const activeIdx = rows.findIndex((r) => r.key === host.presetId);
    const currentRow = activeIdx >= 0 ? rows[activeIdx] : rows[0];
    el('task-count').textContent = rows.length ? `${activeIdx >= 0 ? activeIdx + 1 : 1} / ${rows.length}` : '';
    const card = el<HTMLButtonElement>('task-card');
    card.hidden = !compact;
    card.disabled = locked;
    if (currentRow) {
      const title = taskTitle(currentRow.key, currentRow.input);
      const goal = goalText(words, currentRow.input, true) || goalText(words, currentRow.input, false);
      el('task-card-title').textContent = title;
      el('task-card-goal').textContent = goal;
      el('task-card-goal').hidden = !goal;
      card.title = title + (goal ? '\n' + goalText(words, currentRow.input, false) : '');
    }
    el<HTMLButtonElement>('task-prev').disabled = locked || rows.length <= 1;
    el<HTMLButtonElement>('task-next').disabled = locked || rows.length <= 1;
    el<HTMLButtonElement>('task-browse').disabled = locked;
    el<HTMLButtonElement>('scene-builder-open').disabled = locked;
    list.hidden = compact;
    el('open-task').hidden = compact;
    list.replaceChildren(
      ...rows.map(({ key, input }) => {
        const item = document.createElement('li'),
          choose = document.createElement('button'),
          name = document.createElement('span'),
          goal = document.createElement('span'),
          title = taskTitle(key, input);
        item.className = 'task-item';
        choose.type = 'button';
        choose.className = 'task';
        choose.dataset.task = key;
        choose.disabled = locked;
        choose.title = title + '\n' + goalText(words, input, false);
        choose.setAttribute('aria-current', String(key === host.presetId));
        name.className = 'task-title';
        name.textContent = title;
        if (key === 'custom') {
          const note = document.createElement('span');
          note.className = 'task-note';
          note.textContent = t('unsaved');
          name.append(note);
        }
        goal.className = 'task-goal';
        goal.textContent = goalText(words, input, true);
        choose.append(name, goal);
        item.append(choose);
        if (key.startsWith('file:')) {
          const remove = document.createElement('button');
          remove.type = 'button';
          remove.className = 'task-remove';
          remove.dataset.remove = key;
          remove.disabled = locked;
          remove.title = t('removeTask').replace('{task}', title);
          remove.setAttribute('aria-label', remove.title);
          remove.innerHTML = '<svg aria-hidden="true"><use href="#i-close" /></svg>';
          item.append(remove);
        }
        return item;
      })
    );
    if (!compact) {
      list.scrollTop = scroll;
      if (previous !== host.presetId) revealSelectedTask();
      if (hadFocus)
        list.querySelector<HTMLButtonElement>('[aria-current="true"]')?.focus({ preventScroll: true });
    }
    if (pickerOpen()) renderTaskPicker();
  }

  function bindEvents() {
    el('tasks').addEventListener('click', (event) => {
      const { task, remove } = (event.target as Element).closest('button')?.dataset ?? {};
      Promise.resolve()
        .then(() => (remove ? removeTask(remove) : task ? chooseTask(task) : undefined))
        .catch(report);
    });
    bind('task-card', 'click', () => (pickerOpen() ? closeTaskPicker(true) : openTaskPicker()));
    bind('task-browse', 'click', () => (pickerOpen() ? closeTaskPicker(true) : openTaskPicker()));
    bind('task-prev', 'click', () => stepTask(-1));
    bind('task-next', 'click', () => stepTask(1));
    bind('task-picker-close', 'click', () => closeTaskPicker(true));
    bind('task-picker-backdrop', 'click', () => closeTaskPicker(false));
    bind('picker-open-task', 'click', () => el('task-file').click());
    el('task-search').addEventListener('input', () => {
      pickerQuery = el<HTMLInputElement>('task-search').value;
      renderTaskPicker(true);
    });
    el('task-filters').addEventListener('click', (event) => {
      const filter = (event.target as Element).closest('button')?.dataset.filter as TaskFilter | undefined;
      if (!filter || filter === pickerFilter) return;
      pickerFilter = filter;
      renderTaskPicker(true);
      el('task-search').focus();
    });
    el('task-picker-list').addEventListener('click', (event) => {
      const btn = (event.target as Element).closest('button');
      if (!btn) return;
      const { task, remove } = btn.dataset;
      if (remove) {
        Promise.resolve().then(() => removeTask(remove)).catch(report);
        return;
      }
      if (task) {
        closeTaskPicker(false);
        Promise.resolve().then(() => chooseTask(task)).catch(report);
      }
    });
    el('task-picker').addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        if (!pickerRows.length) return;
        e.preventDefault();
        const idx = pickerRows.findIndex((r) => r.key === pickerActiveKey);
        const next = pickerRows[(idx < 0 ? 0 : idx + (e.key === 'ArrowDown' ? 1 : -1) + pickerRows.length) % pickerRows.length];
        pickerActiveKey = next.key;
        renderTaskPicker(true);
        return;
      }
      if (e.key === 'Enter' && pickerActiveKey && pickerRows.some((r) => r.key === pickerActiveKey)) {
        e.preventDefault();
        const chosen = pickerActiveKey;
        closeTaskPicker(false);
        Promise.resolve().then(() => chooseTask(chosen)).catch(report);
      }
    });
  }

  function forget(key: string) {
    imported = imported.filter((e) => e.key !== key);
    storeTasks();
  }

  return {
    listPresets, restoreTasks, remember, forget, noteRecentTask, taskKey, taskInput, taskTitle,
    bindEvents, renderTasks, revealSelectedTask, pickerOpen, openTaskPicker, closeTaskPicker,
    refreshPicker() { if (pickerOpen()) renderTaskPicker(true); },
    get count() { return allTasks().length; },
  };
}
