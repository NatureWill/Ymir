import { el, type Bind } from './dom';
import { workbenchFeatures } from './features';
import type { Key } from './locale';
import type { WorkcellView } from './view';
import { isViewportRenderer, type Presentation } from './viewport';

// The widths the floating left task panel and right control dock cover. A fit keeps the scene centered between them.
export function viewportInsets() {
  const sidebar = el('sidebar');
  const dock = el('control-dock');
  const narrow = matchMedia('(max-width: 820px)').matches;
  return {
    left: sidebar.hidden ? 0 : sidebar.offsetWidth + 20,
    right: dock.hidden || narrow ? 0 : dock.offsetWidth + 20,
  };
}

export function createViewportUI(getView: () => WorkcellView, t: (key: Key) => string) {
  // The decorative housing shows until the operator hides it in this browser, where the workbench lets them.
  let housingShown = localStorage.getItem('ymir-housing') !== 'off';
  // The command ghost stays on until the evaluator turns it off in this browser.
  let ghost = localStorage.getItem('ymir-ghost') !== 'off';
  const rendererChoice = () => el<HTMLSelectElement>('viewport-renderer');

  // The control that shows or hides the decorative housing, which exists only where the workbench lets the operator
  // choose: beside the command ghost's, among the view tools.
  function mountHousingToggle() {
    if (workbenchFeatures().housingMode !== 'toggle' || document.getElementById('housing')) return;
    const toggle = document.createElement('button');
    toggle.id = 'housing';
    toggle.className = 'icon';
    toggle.dataset.tip = 'housing';
    toggle.title = t('housing');
    toggle.setAttribute('aria-label', toggle.title);
    toggle.innerHTML = '<svg><use href="#i-housing" /></svg>';
    toggle.addEventListener('click', () => setHousing(!housingShown));
    el('ghost').after(toggle);
  }
  // Shows or hides the decorative housing of the Orbit view. Where the workbench always shows it, it stays shown.
  function setHousing(on: boolean, store = true) {
    const { housingMode } = workbenchFeatures();
    housingShown = on;
    if (store) localStorage.setItem('ymir-housing', on ? 'on' : 'off');
    const toggle = document.getElementById('housing');
    if (toggle) {
      toggle.hidden = !getView()?.hasHousing;
      toggle.setAttribute('aria-pressed', String(on));
    }
    getView()?.setHousing(housingMode !== 'toggle' || on);
  }
  function setGhost(on: boolean) {
    ghost = on;
    localStorage.setItem('ymir-ghost', on ? 'on' : 'off');
    el('ghost').setAttribute('aria-pressed', String(on));
    getView().setGhost(on);
  }
  let fps = 0;
  let fpsTimer = 0;
  const recent: number[] = [];
  window.addEventListener('ymir-present', (event) => {
    const f = (event as CustomEvent<Presentation>).detail;
    while (recent.length && recent[0] < f.time - 1000) recent.shift();
    recent.push(f.time);
    fps = recent.length > 2 ? Math.round(1000 * (recent.length - 1) / (f.time - recent[0])) : 0;
    clearTimeout(fpsTimer);
    fpsTimer = window.setTimeout(() => {
      fps = 0;
      recent.length = 0;
      rendererStatus();
    }, 500);
    rendererStatus();
  });
  function rendererStatus() {
    const view = getView();
    if (!view) return;
    const choice = rendererChoice().value;
    el('render-status').textContent = view.status === choice ? '' : t(view.status);
    el('render-fps').textContent = fps ? `${fps} FPS` : '-- FPS';
    el('render-choice').dataset.active = view.status;
    const f = view.lastFrame;
    if (f) el('render-metrics').textContent = [
      f.width + ' × ' + f.height,
      t('prepareTime') + ' ' + f.prepareMs.toFixed(1) + ' ms',
      f.queueMs === undefined ? '' : t('queueTime') + ' ' + f.queueMs.toFixed(1) + ' ms',
    ].filter(Boolean).join(' · ');
  }
  function configureRenderer() {
    const view = getView();
    const value = new URL(location.href).searchParams.get('renderer');
    const choice = isViewportRenderer(value) ? value : 'webgpu';
    rendererChoice().value = choice;
    view.onRendererChange = rendererStatus;
    view.setRenderer(choice);
    rendererStatus();
  }
  function bindEvents(bind: Bind) {
    bind('viewport-renderer', 'change', () => {
      const url = new URL(location.href);
      url.searchParams.set('renderer', rendererChoice().value);
      history.replaceState(null, '', url);
      configureRenderer();
    });
    bind('fit', 'click', () => getView().fit('workcell', viewportInsets()));
    bind('ghost', 'click', () => setGhost(!ghost));
  }

  return {
    bindEvents, configureRenderer, rendererStatus, mountHousingToggle,
    applyPreferences(initial = false) {
      if (initial) setGhost(ghost);
      else getView().setGhost(ghost);
      setHousing(housingShown, false);
    },
  };
}
